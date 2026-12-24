"""SQLAlchemy ORM models for EcoSage AI.

Tables:
- observations: Core audio/image biodiversity observations and AI analysis outputs.
- investigations: Scientific review tracking for unusual or flagged observations.
- ecological_metadata: Optional habitat/location/environmental context (never fabricated).
"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from backend.app.database.db import Base


def _utcnow():
    return datetime.now(timezone.utc)


class Observation(Base):
    __tablename__ = "observations"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    observation_type = Column(String(20), nullable=False, index=True)  # 'audio' | 'image'
    file_path = Column(String(500), nullable=False)
    original_filename = Column(String(255), nullable=True)
    predicted_species = Column(String(255), nullable=False)
    predicted_category = Column(String(64), nullable=True)  # biological, bird, wildlife, environmental_noise, etc.
    confidence = Column(Float, nullable=False, default=0.0)
    classification_status = Column(String(64), nullable=False, index=True)
    novelty_score = Column(Float, nullable=True, default=0.0)
    anomaly_score = Column(Float, nullable=True, default=0.0)
    timestamp = Column(DateTime(timezone=True), default=_utcnow, nullable=False, index=True)
    cluster_id = Column(String(64), nullable=True, index=True)
    model_used = Column(String(255), nullable=True)
    model_status = Column(String(64), nullable=True)
    is_sample_data = Column(Boolean, default=False, nullable=False)
    file_hash = Column(String(64), nullable=True, index=True)
    explanation = Column(Text, nullable=True)

    # JSON-encoded rich payloads for explainability, charts, and novelty baseline vectors
    feature_vector_json = Column(Text, nullable=True)
    analysis_details_json = Column(Text, nullable=True)

    investigation = relationship(
        "Investigation",
        back_populates="observation",
        uselist=False,
        cascade="all, delete-orphan",
    )
    ecological_metadata = relationship(
        "EcologicalMetadata",
        back_populates="observation",
        uselist=False,
        cascade="all, delete-orphan",
    )


class Investigation(Base):
    __tablename__ = "investigations"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    observation_id = Column(
        Integer,
        ForeignKey("observations.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    priority = Column(String(32), nullable=False, default="Medium")  # Low | Medium | High | Critical
    review_status = Column(String(64), nullable=False, default="Pending Review")  # Pending Review | Under Investigation | Verified Known | Escalated | Dismissed Noise
    detection_method = Column(String(255), nullable=True)
    scientific_notes = Column(Text, nullable=True, default="")
    updated_at = Column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False)

    observation = relationship("Observation", back_populates="investigation")


class EcologicalMetadata(Base):
    __tablename__ = "ecological_metadata"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    observation_id = Column(
        Integer,
        ForeignKey("observations.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    habitat = Column(String(128), nullable=True)
    location = Column(String(255), nullable=True)
    temperature = Column(Float, nullable=True)  # Celsius, optional (never fabricated)
    environmental_conditions = Column(String(255), nullable=True)

    observation = relationship("Observation", back_populates="ecological_metadata")

