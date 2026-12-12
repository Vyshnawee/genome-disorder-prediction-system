"""Add cached shap_explanations JSON column to predictions table.

Revision ID: 0003_shap_explanations_column
Revises: 0002_hierarchical_disease_columns
Create Date: 2026-12-12
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0003_shap_explanations_column"
down_revision: Union[str, None] = "0002_hierarchical_disease_columns"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


JSONVariant = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.add_column("predictions", sa.Column("shap_explanations", JSONVariant, nullable=True))


def downgrade() -> None:
    op.drop_column("predictions", "shap_explanations")
