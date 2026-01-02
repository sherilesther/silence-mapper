# Silence Mapper 🗺️🔇
**Audio Anomaly Detection for Urban Mental Health**

Transform urban soundscapes into predictive mental health data. Silence Mapper creates cognitive load maps of cities by analyzing the psychological impact of ambient noise.

---

## 🎯 Features

- **Audio Feature Extraction**: 47-dimensional acoustic analysis (MFCCs, spectral, temporal, rhythmic, semantic)
- **Cognitive Load Prediction**: XGBoost regression model (target MAE ≤ 1.5)
- **Anomaly Detection**: LSTM autoencoder for sonic disruptions
- **REST API**: FastAPI with OpenAPI documentation
- **Geographic Analysis**: PostGIS-enabled spatial queries
- **Privacy-First**: No raw audio stored, only mathematical features

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- PostgreSQL 14+ with PostGIS extension (optional for MVP)
- 2GB RAM minimum

### Installation

1. **Clone the repository**
```bash
cd silence-mapper
```

2. **Create virtual environment**
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure environment**
```bash
cp .env.example .env
# Edit .env with your settings
```

5. **Generate training data**
```bash
python scripts/generate_synthetic_data.py
```

6. **Train models**
```bash
python scripts/train_models.py
```

7. **Run the API**
```bash
python -m src.main
```

The API will be available at: `http://localhost:8000`  
Interactive docs: `http://localhost:8000/docs`

---

## 📖 Usage

### Analyze Audio File

```bash
curl -X POST "http://localhost:8000/api/v1/analyze-file" \
  -F "file=@ambient_sound.wav" \
  -F 'context={"hour": 14, "location_type": "outdoor"}'
```

Response:
```json
{
  "cognitive_load_score": 6.8,
  "confidence_interval": 1.2,
  "is_anomaly": false,
  "anomaly_severity": null,
  "top_factors": [
    {"feature": "category_traffic", "impact": 0.35},
    {"feature": "spectral_centroid", "impact": 0.28}
  ],
  "model_version": "1.0.0"
}
```

### Analyze Pre-Extracted Features

```bash
curl -X POST "http://localhost:8000/api/v1/analyze" \
  -H "Content-Type: application/json" \
  -d '{
    "features": [/* 47 floats */],
    "context": {"hour": 12, "day_type": "weekday"}
  }'
```

### Get Heatmap Data

```bash
curl -X POST "http://localhost:8000/api/v1/heatmap" \
  -H "Content-Type: application/json" \
  -d '{
    "bbox": [-74.0, 40.7, -73.9, 40.8]
  }'
```

---

## 🏗️ Project Structure

```
silence-mapper/
├── src/
│   ├── features/
│   │   ├── audio/              # Audio processing
│   │   │   ├── feature_extractor.py
│   │   │   └── validators.py
│   │   ├── models/             # ML models
│   │   │   ├── cognitive_load_model.py
│   │   │   └── anomaly_detector.py
│   │   └── api/                # REST API
│   │       ├── routes.py
│   │       └── schemas.py
│   ├── common/                 # Shared utilities
│   │   ├── config.py
│   │   ├── logger.py
│   │   └── database.py
│   ├── database/               # Schema & migrations
│   │   └── schema.sql
│   ├── app.py                  # FastAPI app
│   └── main.py                 # Entry point
├── scripts/
│   ├── generate_synthetic_data.py
│   └── train_models.py
├── tests/                      # Test suite
├── models/                     # Trained model artifacts
├── data/                       # Datasets & features
└── docs/                       # Documentation
```

---

## 🧪 Testing

### Run Unit Tests
```bash
pytest tests/unit -v
```

### Run Integration Tests
```bash
pytest tests/integration -v
```

### Test API Endpoints
```bash
# Health check
curl http://localhost:8000/api/v1/health

# Analyze sample audio
curl -X POST http://localhost:8000/api/v1/analyze-file \
  -F "file=@tests/fixtures/traffic_noise.wav"
```

---

## 🔧 Configuration

Edit `.env` file:

| Variable | Description | Default |
|----------|-------------|---------|
| `DATABASE_URL` | PostgreSQL connection string | `postgresql://localhost/silence_mapper` |
| `API_PORT` | API server port | `8000` |
| `MODEL_PATH` | Directory for trained models | `./models` |
| `MAX_AUDIO_DURATION_SECONDS` | Max audio file length | `60` |
| `SAMPLE_RATE` | Audio processing sample rate | `22050` |

---

## 📊 Model Performance

### Cognitive Load Predictor (XGBoost)
- **Architecture**: 200 trees, max depth 6
- **Input**: 51 features (47 audio + 4 context)
- **Target**: MAE ≤ 1.5 (MVP), ≤ 1.2 (production)
- **Explainability**: SHAP values for feature importance

### Anomaly Detector (LSTM Autoencoder)
- **Architecture**: Encoder [128→64→32], Decoder [32→64→128]
- **Threshold**: 95th percentile reconstruction error
- **Use Cases**: Sirens, construction starts, acoustic disruptions

---

## 🗺️ API Reference

### Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/health` | GET | Health check |
| `/api/v1/analyze` | POST | Analyze pre-extracted features |
| `/api/v1/analyze-file` | POST | Upload & analyze audio file |
| `/api/v1/heatmap` | POST | Get cognitive load heatmap |
| `/api/v1/route-compare` | POST | Compare route options |
| `/api/v1/check-in` | POST | User self-report submission |

Full API documentation: `http://localhost:8000/docs`

---

## 🔒 Privacy & Security

1. **No Raw Audio Storage**: Audio files are deleted immediately after feature extraction
2. **Feature-Only Database**: Only mathematical features (47-dim vectors) are persisted
3. **Differential Privacy**: Location data blurred to 100m radius (future)
4. **Anonymized Users**: No PII in check-ins

---

## 🛠️ Development

### Adding New Features

1. Audio features: Edit `src/features/audio/feature_extractor.py`
2. ML models: Create new file in `src/features/models/`
3. API endpoints: Add routes to `src/features/api/routes.py`
4. Database schema: Update `src/database/schema.sql`

### Code Quality

```bash
# Format code
black src/ scripts/

# Lint
flake8 src/

# Type check
mypy src/
```

---

## 📝 License

This is a demonstration project based on the Silence Mapper PRD.

---

## 🤝 Contributing

This MVP is designed for proof-of-concept. Future enhancements:

- Mobile app (React Native) for data collection
- Real-time streaming audio analysis
- Cloud deployment (AWS Lambda + RDS)
- Web dashboard (React + Mapbox GL)
- Pre-trained YAMNet for semantic classification

---

## 📞 Support

For questions or issues, please refer to the documentation in `/docs`.

---

## 🎓 Technical Stack

- **Backend**: FastAPI, Python 3.10+
- **ML**: XGBoost, TensorFlow/Keras, librosa
- **Database**: PostgreSQL + PostGIS
- **Testing**: pytest
- **Deployment**: Docker, Uvicorn

---

**Built with ❤️ for urban mental health**
