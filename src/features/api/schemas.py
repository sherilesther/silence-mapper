"""Pydantic schemas for API request/response validation."""
from pydantic import BaseModel, Field, field_validator
from typing import List, Dict, Optional
from datetime import datetime


class AudioAnalysisRequest(BaseModel):
    """Request for audio analysis (with pre-extracted features)."""
    features: List[float] = Field(..., min_length=47, max_length=47)
    context: Optional[Dict] = Field(default=None)
    location: Optional[Dict[str, float]] = Field(default=None)  # {"lat": x, "lon": y}
    timestamp: Optional[datetime] = Field(default=None)


class AudioAnalysisResponse(BaseModel):
    """Response from audio analysis."""
    cognitive_load_score: float = Field(..., ge=0, le=10)
    confidence_interval: float
    is_anomaly: bool
    anomaly_severity: Optional[str] = None
    top_factors: List[Dict[str, float]]
    model_version: str


class HeatmapRequest(BaseModel):
    """Request for heatmap data."""
    bbox: List[float] = Field(..., min_length=4, max_length=4)  # [min_lng, min_lat, max_lng, max_lat]
    time_range: Optional[List[datetime]] = Field(default=None, min_length=2, max_length=2)
    day_type: Optional[str] = Field(default=None)
    
    @field_validator('day_type')
    @classmethod
    def validate_day_type(cls, v):
        if v is not None and v not in ['weekday', 'weekend', 'all']:
            raise ValueError('day_type must be weekday, weekend, or all')
        return v


class HeatmapFeature(BaseModel):
    """GeoJSON feature for heatmap."""
    type: str = "Feature"
    geometry: Dict
    properties: Dict


class HeatmapResponse(BaseModel):
    """GeoJSON response for heatmap."""
    type: str = "FeatureCollection"
    features: List[HeatmapFeature]


class RouteComparisonRequest(BaseModel):
    """Request to compare routes."""
    routes: List[List[Dict[str, float]]]  # List of routes, each is list of {lat, lon}
    context: Optional[Dict] = Field(default=None)


class RouteScore(BaseModel):
    """Cognitive load score for a route."""
    route_index: int
    avg_cognitive_load: float
    distance_km: Optional[float] = None
    acoustic_breakdown: Dict[str, float]


class RouteComparisonResponse(BaseModel):
    """Response with route comparisons."""
    routes: List[RouteScore]


class CheckInRequest(BaseModel):
    """User check-in with self-reported stress."""
    user_id: Optional[str] = Field(default=None)
    features: List[float] = Field(..., min_length=47, max_length=47)
    self_reported_stress: float = Field(..., ge=0, le=10)
    location: Optional[Dict[str, float]] = Field(default=None)
    tags: Optional[List[str]] = Field(default=None)


class CheckInResponse(BaseModel):
    """Response from check-in."""
    id: str
    message: str
    prediction: Optional[AudioAnalysisResponse] = None


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    timestamp: datetime
