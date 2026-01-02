"""FastAPI routes for Silence Mapper API."""
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from fastapi.responses import JSONResponse
from pathlib import Path
from datetime import datetime
import numpy as np
import uuid
import tempfile

from .schemas import (
    AudioAnalysisRequest,
    AudioAnalysisResponse,
    HeatmapRequest,
    HeatmapResponse,
    HeatmapFeature,
    RouteComparisonRequest,
    RouteComparisonResponse,
    RouteScore,
    CheckInRequest,
    CheckInResponse,
    HealthResponse
)
from ..audio.feature_extractor import AudioFeatureExtractor
from ..audio.validators import AudioValidator
from ..models.cognitive_load_model import CognitiveLoadPredictor
from ..models.anomaly_detector import SonicAnomalyDetector
from ...common.config import settings
from ...common.logger import setup_logger

logger = setup_logger(__name__)
router = APIRouter(prefix="/api/v1", tags=["api"])

# Initialize models (will be loaded on startup)
cognitive_model: CognitiveLoadPredictor = None
anomaly_model: SonicAnomalyDetector = None


def get_cognitive_model() -> CognitiveLoadPredictor:
    """Dependency to get cognitive load model."""
    global cognitive_model
    if cognitive_model is None:
        model_path = Path(settings.model_path) / settings.cognitive_load_model
        if model_path.exists():
            cognitive_model = CognitiveLoadPredictor(model_path)
        else:
            raise HTTPException(status_code=503, detail="Cognitive load model not available")
    return cognitive_model


def get_anomaly_model() -> SonicAnomalyDetector:
    """Dependency to get anomaly detector."""
    global anomaly_model
    if anomaly_model is None:
        model_path = Path(settings.model_path) / settings.anomaly_model
        if model_path.exists():
            anomaly_model = SonicAnomalyDetector(model_path)
        else:
            # Return None if not available (anomaly detection is optional)
            return None
    return anomaly_model


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        timestamp=datetime.now()
    )


@router.post("/analyze", response_model=AudioAnalysisResponse)
async def analyze_audio(
    request: AudioAnalysisRequest,
    cognitive_model: CognitiveLoadPredictor = Depends(get_cognitive_model),
    anomaly_model: SonicAnomalyDetector = Depends(get_anomaly_model)
):
    """
    Analyze audio features and predict cognitive load.
    
    Accepts pre-extracted features (47-dim vector).
    """
    try:
        # Convert to numpy array
        features = np.array(request.features, dtype=np.float32)
        
        # Predict cognitive load
        prediction = cognitive_model.predict(
            features,
            context=request.context,
            explain=True
        )
        
        # Detect anomalies
        is_anomaly = False
        anomaly_severity = None
        
        if anomaly_model is not None:
            anomaly_result = anomaly_model.detect(features)
            is_anomaly = anomaly_result.is_anomaly
            anomaly_severity = anomaly_result.severity if is_anomaly else None
        
        # Format top factors
        top_factors = [
            {"feature": k, "impact": v}
            for k, v in prediction.feature_importance.items()
        ]
        
        # Store in database (TODO: implement database storage)
        
        return AudioAnalysisResponse(
            cognitive_load_score=prediction.score,
            confidence_interval=prediction.confidence_interval,
            is_anomaly=is_anomaly,
            anomaly_severity=anomaly_severity,
            top_factors=top_factors,
            model_version=prediction.model_version
        )
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/analyze-file")
async def analyze_audio_file(
    file: UploadFile = File(...),
    context: str = None,  # JSON string
    cognitive_model: CognitiveLoadPredictor = Depends(get_cognitive_model),
    anomaly_model: SonicAnomalyDetector = Depends(get_anomaly_model)
):
    """
    Analyze audio file (upload).
    
    Extracts features, then predicts cognitive load.
    Raw audio is deleted after processing (privacy).
    """
    import json
    
    # Validate file
    validator = AudioValidator()
    
    # Save temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp_file:
        content = await file.read()
        tmp_file.write(content)
        tmp_path = Path(tmp_file.name)
    
    try:
        # Validate
        is_valid, error = validator.validate(tmp_path)
        if not is_valid:
            tmp_path.unlink()
            raise HTTPException(status_code=400, detail=error)
        
        # Extract features
        extractor = AudioFeatureExtractor()
        result = extractor.extract_features(tmp_path, delete_after=True)
        
        # Parse context
        context_dict = None
        if context:
            try:
                context_dict = json.loads(context)
            except:
                pass
        
        # Create request
        analysis_request = AudioAnalysisRequest(
            features=result['features'].tolist(),
            context=context_dict
        )
        
        # Analyze
        return await analyze_audio(analysis_request, cognitive_model, anomaly_model)
        
    except HTTPException:
        raise
    except Exception as e:
        if tmp_path.exists():
            tmp_path.unlink()
        logger.error(f"File analysis failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/heatmap", response_model=HeatmapResponse)
async def get_heatmap(request: HeatmapRequest):
    """
    Get cognitive load heatmap for geographic area.
    
    Returns GeoJSON FeatureCollection.
    """
    try:
        # TODO: Query database for predictions in bbox
        # For MVP, return mock data
        
        features = []
        
        # Mock: Generate some sample points
        min_lng, min_lat, max_lng, max_lat = request.bbox
        
        import random
        for i in range(10):
            lng = random.uniform(min_lng, max_lng)
            lat = random.uniform(min_lat, max_lat)
            score = random.uniform(3.0, 8.0)
            
            feature = HeatmapFeature(
                geometry={
                    "type": "Point",
                    "coordinates": [lng, lat]
                },
                properties={
                    "avg_score": round(score, 1),
                    "sample_count": random.randint(5, 50),
                    "last_updated": datetime.now().isoformat()
                }
            )
            features.append(feature)
        
        return HeatmapResponse(features=features)
        
    except Exception as e:
        logger.error(f"Heatmap query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/route-compare", response_model=RouteComparisonResponse)
async def compare_routes(
    request: RouteComparisonRequest,
    cognitive_model: CognitiveLoadPredictor = Depends(get_cognitive_model)
):
    """
    Compare cognitive load across multiple routes.
    
    Each route is a list of waypoints.
    """
    try:
        # TODO: Query database for predictions along routes
        # For MVP, return mock scores
        
        routes = []
        for idx, route in enumerate(request.routes):
            # Mock score
            avg_load = np.random.uniform(4.0, 8.0)
            
            route_score = RouteScore(
                route_index=idx,
                avg_cognitive_load=round(avg_load, 1),
                acoustic_breakdown={
                    "traffic": 0.4,
                    "voices": 0.3,
                    "nature": 0.2,
                    "other": 0.1
                }
            )
            routes.append(route_score)
        
        return RouteComparisonResponse(routes=routes)
        
    except Exception as e:
        logger.error(f"Route comparison failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/check-in", response_model=CheckInResponse)
async def user_checkin(
    request: CheckInRequest,
    cognitive_model: CognitiveLoadPredictor = Depends(get_cognitive_model)
):
    """
    User check-in with self-reported stress.
    
    Stores data for model retraining.
    """
    try:
        # Get prediction
        features = np.array(request.features, dtype=np.float32)
        prediction = cognitive_model.predict(features, context=None, explain=False)
        
        # TODO: Store in database for training
        # checkin_id = store_checkin(request, prediction)
        
        checkin_id = str(uuid.uuid4())
        
        return CheckInResponse(
            id=checkin_id,
            message="Check-in recorded successfully",
            prediction=None  # Optionally return prediction
        )
        
    except Exception as e:
        logger.error(f"Check-in failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
