"""Pydantic schemas for EcoSage AI REST API."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class EcologicalMetadataSchema(BaseModel):
    habitat: Optional[str] = None
    location: Optional[str] = None
    temperature: Optional[float] = None
    environmental_conditions: Optional[str] = None

    class Config:
        from_attributes = True


class InvestigationSchema(BaseModel):
    id: int
    observation_id: int
    priority: str
    review_status: str
    detection_method: Optional[str] = None
    scientific_notes: Optional[str] = ""
    updated_at: datetime

    class Config:
        from_attributes = True


class InvestigationUpdateRequest(BaseModel):
    priority: Optional[str] = Field(None, pattern="^(Low|Medium|High|Critical)$")
    review_status: Optional[str] = None
    scientific_notes: Optional[str] = None


class ObservationResponse(BaseModel):
    id: int
    observation_type: str
    file_path: str
    media_url: Optional[str] = None
    original_filename: Optional[str] = None
    predicted_species: str
    predicted_category: Optional[str] = None
    confidence: float
    classification_status: str
    novelty_score: Optional[float] = 0.0
    anomaly_score: Optional[float] = 0.0
    timestamp: datetime
    cluster_id: Optional[str] = None
    model_used: Optional[str] = None
    model_status: Optional[str] = None
    is_sample_data: bool = False
    file_hash: Optional[str] = None
    explanation: Optional[str] = None
    analysis_details: Optional[Dict[str, Any]] = None
    investigation: Optional[InvestigationSchema] = None
    ecological_metadata: Optional[EcologicalMetadataSchema] = None

    class Config:
        from_attributes = True


class MultimodalFusionRequest(BaseModel):
    audio_observation_id: Optional[int] = None
    image_observation_id: Optional[int] = None
    explicitly_paired: bool = False


class HealthResponse(BaseModel):
    status: str
    app_name: str
    database: str
    total_observations: int
    models: Dict[str, Any]
    capabilities: Dict[str, bool]

