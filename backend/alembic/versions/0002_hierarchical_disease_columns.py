"""Add Stage 2 hierarchical disease prediction columns to predictions table.

Revision ID: 0002_hierarchical_disease_columns
Revises: 0001_initial_schema
Create Date: 2026-12-05
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0002_hierarchical_disease_columns"
down_revision: Union[str, None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


JSONVariant = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.add_column("predictions", sa.Column("predicted_disease", sa.String(length=120), nullable=True))
    op.add_column("predictions", sa.Column("disease_confidence", sa.Float(), nullable=True))
    op.add_column("predictions", sa.Column("disease_probabilities", JSONVariant, nullable=True))
    op.add_column("predictions", sa.Column("disease_model_version", sa.String(length=50), nullable=True))
    op.add_column("predictions", sa.Column("disease_prediction_basis", sa.String(length=64), nullable=True))
    op.create_index("ix_predictions_predicted_disease", "predictions", ["predicted_disease"])


def downgrade() -> None:
    op.drop_index("ix_predictions_predicted_disease", table_name="predictions")
    op.drop_column("predictions", "disease_prediction_basis")
    op.drop_column("predictions", "disease_model_version")
    op.drop_column("predictions", "disease_probabilities")
    op.drop_column("predictions", "disease_confidence")
    op.drop_column("predictions", "predicted_disease")
