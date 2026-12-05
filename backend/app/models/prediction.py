"""Prediction ORM model."""

from datetime import datetime, timezone
from typing import Any, Dict
from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ..database.base import Base


JSONType = JSON().with_variant(JSONB(), "postgresql")


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    patient_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("patients.id", ondelete="CASCADE"), nullable=False, index=True
    )
    input_features: Mapped[Dict[str, Any]] = mapped_column(JSONType, nullable=False)
    predicted_disorder: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False)
    class_probabilities: Mapped[Dict[str, float]] = mapped_column(JSONType, nullable=False)
    model_version: Mapped[str] = mapped_column(String(50), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )

    user = relationship("User", back_populates="predictions")
    patient = relationship("Patient", back_populates="predictions")

    __table_args__ = (
        Index("ix_predictions_user_created", "user_id", "created_at"),
    )
