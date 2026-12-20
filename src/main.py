"""FastAPI application: Slack install and OAuth callback endpoints, handles events"""
from __future__ import annotations
import logging
import json
from fastapi import Depends, FastAPI, Query, Request, Header, HTTPException, Path
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, PlainTextResponse
from sqlalchemy.orm import Session
from pydantic import BaseModel, Field
from datetime import datetime
from agentic_suite.config import get_settings
from agentic_suite.db import get_session
from agentic_suite.integrations.slack.oauth import InvalidOAuthStateError, TokenExchangeError, build_authorize_url, exchange_code_for_token, generate_state, persist_installation, verify_state
from agentic_suite.integrations.slack.signature import check_slack_signature, SIGNATURE_HEADER, TIMESTAMP_HEADER
from agentic_suite.integrations.slack.events import dispatcher, deduplicator
from agentic_suite.logging_config import configure_logging
from agentic_suite.agents.context import resolve_team_id
from agentic_suite.agents.keys import secrets_equal
from agentic_suite.agents.executor import ToolExecutor
from agentic_suite.agents.loop import run_agent
from agentic_suite.agents.registry import build_live_registry
from agentic_suite.agents.policy import WritePolicy
from agentic_suite.agents import run_store
from agentic_suite.agents.loop import RunTrace
from agentic_suite.clients.base import ChatClient
from agentic_suite.clients.groq_client import GroqClient
from agentic_suite.clients.factory import make_chat_client

logger = logging.getLogger(__name__)
configure_logging()

app = FastAPI(title='Agentic Integration Suite', description='Tool-calling SDK, resilience middleware, and evaluation harness.')

@app.get('/health', tags=['ops'])
async def health() -> dict[str, str]:
    return {'status': 'ok'}

@app.get('/slack/install', tags=['slack'])
async def slack_install() -> RedirectResponse:
    return RedirectResponse(url=build_authorize_url(generate_state()), status_code=302)

@app.get('/slack/oauth/callback', tags=['slack'])
async def slack_oauth_callback(code: str | None = Query(default=None), state: str | None = Query(default=None), error: str | None = Query(default=None), session: Session = Depends(get_session)):
    """Handles Slack's redirect back after the user approves or denies."""
    if error:
        logger.info(f'Slack OAuth declined by user: {error}')
        return HTMLResponse(
            '<h1>Installation cancelled</h1>'
            '<p>The app was not installed. You can close this window '
            "or <a href='/slack/install'>try again</a>.</p>",
            status_code=200,
        )

    try:
        verify_state(state)
    except InvalidOAuthStateError as e:
        logger.warning(f'Rejected Slack OAuth callback: {e}')
        return JSONResponse({'error': 'invalid_state', 'detail': str(e)}, status_code=400)

    if not code:
        return JSONResponse({'error': 'missing_code'}, status_code=400)

    try:
        payload = await exchange_code_for_token(code)
    except TokenExchangeError as e:
        logger.warning(f'Slack token exchange failed: {e.slack_error}')
        return JSONResponse({'error': 'token_exchange_failed', 'detail': e.slack_error}, status_code=400)

    installation = persist_installation(session, payload)
    logger.info(f'Slack app installed for team_id={installation.team_id}')

    return HTMLResponse(
        f"<h1>Installed</h1><p>Connected to <b>{installation.team_name or ''}</b> "
        f'(<code>{installation.team_id}</code>).</p>',
        status_code=200
    )

@app.post('/slack/events', tags=['slack'])
async def slack_events(request: Request):
    raw_body = await request.body()

    failure_reason = check_slack_signature(
        body=raw_body,
        timestamp=request.headers.get(TIMESTAMP_HEADER),
        signature=request.headers.get(SIGNATURE_HEADER),
        signing_secret=get_settings().slack_signing_secret
    )
    if failure_reason is not None:
        logger.warning(f'Rejected Slack event delivery: {failure_reason}')
        return PlainTextResponse('invalid signature', status_code=401)

    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError:
        logger.warning('Signed Slack delivery had a malformed JSON body')
        return PlainTextResponse('bad request', status_code=400)

    payload_type = payload.get('type')

    if payload_type == 'url_verification':
        return JSONResponse({'challenge': payload.get('challenge')})

    if payload_type == 'event_callback':
        retry_num = request.headers.get('X-Slack-Retry-Num')
        if retry_num:
            logger.info(f"Slack retry #{retry_num} (reason: {request.headers.get('X-Slack-Retry-Reason')})")

        if deduplicator.is_duplicate(payload.get('event_id')):
            logger.info(f'Dropped duplicate delivery of event_id={payload.get("event_id")}')
            return JSONResponse({'ok': True, 'status': 'duplicate'})

        status = dispatcher.dispatch(payload)
        return JSONResponse({'ok': True, 'status': status})

    logger.info(f'Ignoring unrecognized Slack payload type: {payload_type}')
    return JSONResponse({'ok': True, 'status': 'ignored'})

live_executor = ToolExecutor(build_live_registry())

def get_executor() -> ToolExecutor:
    return live_executor

def get_chat_client() -> ChatClient:
    settings = get_settings()
    return make_chat_client(settings.agent_model or settings.groq_model_full)

def require_agent_key(x_agent_key: str | None = Header(default=None)) -> None:
    expected = get_settings().agent_api_key

    if not expected:
        raise HTTPException(status_code=503, detail='Agent endpoint disabled: AGENT_API_KEY is not set.')

    if not x_agent_key or not secrets_equal(x_agent_key, expected):
        raise HTTPException(status_code=401, detail='Invalid or missing X-Agent-Key header.')

class AgentRunRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    team_id: str | None = None
    allow_writes: bool = False
    write_tools: list[str] | None = Field(default=None, max_length=20)


@app.post('/agent/run', tags=['agent'], dependencies=[Depends(require_agent_key)])
async def agent_run(body: AgentRunRequest, session: Session = Depends(get_session), client: ChatClient = Depends(get_chat_client), executor: ToolExecutor = Depends(get_executor)):
    """Run one request through the model and the live tools, and record the run."""

    team_id = resolve_team_id(session, body.team_id)
    runtime_context = {'session': session, 'team_id': team_id}
    policy = WritePolicy(allow_writes=body.allow_writes, allowed_tools=frozenset(body.write_tools) if body.write_tools is not None else None)
    trace = RunTrace()
    result = None
    status, final_text, error_type = 'failed', None, None

    try:
        result = await run_agent(body.prompt, client=client, executor=executor, runtime_context=runtime_context, policy=policy, trace=trace)
        status, final_text = result.stop_reason, result.final_text
    except Exception as exc:
        error_type = type(exc).__name__
        logger.exception('Agent run failed')

    run_id = run_store.persist_run(
        session, run_id=run_store.new_run_id(), prompt=body.prompt, trace=trace, status=status, model=client.model, provider=getattr(client, 'provider', None),
        final_text=final_text, error_type=error_type, team_id=team_id, allow_writes=body.allow_writes, write_tools=body.write_tools, 
        store_content=get_settings().agent_run_store_content
    )

    if result is None:
        raise HTTPException(status_code=502, detail='The model provider failed. Try again shortly.')

    return {**result.to_dict(), 'run_id': run_id}

RUN_ID_PATTERN = r'^[0-9a-f]{32}$'

@app.get('/agent/runs/{run_id}', tags=['agent'], dependencies=[Depends(require_agent_key)])
async def get_agent_run(run_id: str = Path(pattern=RUN_ID_PATTERN), session: Session = Depends(get_session)):
    run = run_store.get_run(session, run_id)

    if run is None:
        raise HTTPException(status_code=404, detail='No such run.')

    return run_store.run_to_dict(run)

@app.get('/agent/runs', tags=['agent'], dependencies=[Depends(require_agent_key)])
async def list_agent_runs(limit: int = Query(default=20, ge=1, le=100), status: str | None = Query(default=None, pattern='^(completed|max_steps|failed)$'),
    before: datetime | None = Query(default=None, description='Only runs created before this time.'), session: Session = Depends(get_session)
):
    runs = run_store.list_runs(session, limit=limit, status=status, before=before)
    next_before = run_store._iso(runs[-1].created_at) if len(runs) == limit else None

    return {'runs': [run_store.run_summary(run) for run in runs], 'next_before': next_before}

@app.get('/agent/stats', tags=['agent'], dependencies=[Depends(require_agent_key)])
async def agent_stats(hours: int = Query(default=24, ge=1, le=720), session: Session = Depends(get_session)):
    return run_store.stats(session, hours=hours)