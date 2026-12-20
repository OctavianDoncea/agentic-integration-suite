"""add agent_api_keys and run key columns

Revision ID: 67b3d9e3f533
Revises: 132826ed6a8b
Create Date: 2026-12-20 12:03:00.261249

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '67b3d9e3f533'
down_revision: Union[str, Sequence[str], None] = '132826ed6a8b'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table('agent_api_keys',
    sa.Column('id', sa.String(length=16), nullable=False),
    sa.Column('label', sa.String(length=64), nullable=False),
    sa.Column('key_hash', sa.String(length=64), nullable=False),
    sa.Column('allow_writes', sa.Boolean(), nullable=False),
    sa.Column('is_admin', sa.Boolean(), nullable=False),
    sa.Column('team_id', sa.String(length=32), nullable=True),
    sa.Column('rate_limit_per_minute', sa.Integer(), nullable=True),
    sa.Column('daily_run_limit', sa.Integer(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('last_used_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('revoked_at', sa.DateTime(timezone=True), nullable=True),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('label')
    )
    op.add_column('agent_runs', sa.Column('api_key_id', sa.String(length=16), nullable=True))
    op.add_column('agent_runs', sa.Column('api_key_label', sa.String(length=64), nullable=True))
    op.create_index('ix_agent_runs_key_created', 'agent_runs', ['api_key_id', 'created_at'], unique=False)
    # ### end Alembic commands ###


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index('ix_agent_runs_key_created', table_name='agent_runs')
    op.drop_column('agent_runs', 'api_key_label')
    op.drop_column('agent_runs', 'api_key_id')
    op.drop_table('agent_api_keys')
    # ### end Alembic commands ###
