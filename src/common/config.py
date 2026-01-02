"""Configuration management using Pydantic settings."""
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False
    )
    
    # Application
    app_name: str = "SilenceMapper"
    app_version: str = "1.0.0"
    environment: str = "development"
    debug: bool = True
    
    # Database
    database_url: str = "postgresql://silence_user:silence_pass@localhost:5432/silence_mapper"
    db_pool_size: int = 10
    db_max_overflow: int = 20
    
    # Redis
    redis_url: str = "redis://localhost:6379/0"
    
    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_reload: bool = True
    cors_origins: List[str] = ["http://localhost:5173", "http://localhost:3000"]
    
    # Security
    secret_key: str = "your-secret-key-change-in-production"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    
    # ML Models
    model_path: str = "./models"
    cognitive_load_model: str = "cognitive_load_v1.pkl"
    anomaly_model: str = "anomaly_lstm_v1.h5"
    
    # Audio Processing
    max_audio_duration_seconds: int = 60
    sample_rate: int = 22050
    supported_formats: List[str] = ["wav", "mp3", "flac", "ogg"]
    
    # Storage
    data_path: str = "./data"
    raw_audio_path: str = "./data/raw"
    features_path: str = "./data/features"
    
    # Mapbox
    mapbox_api_key: str = ""
    
    # Logging
    log_level: str = "INFO"
    log_format: str = "json"


# Global settings instance
settings = Settings()
