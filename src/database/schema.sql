-- Silence Mapper Database Schema
-- PostgreSQL with PostGIS extension

-- Enable PostGIS for geographic queries
CREATE EXTENSION IF NOT EXISTS postgis;

-- Audio features table (no raw audio stored)
CREATE TABLE IF NOT EXISTS audio_features (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    timestamp TIMESTAMPTZ NOT NULL,
    location GEOGRAPHY(POINT, 4326),  -- lat/lon using WGS84
    features JSONB NOT NULL,           -- 47-dim vector as JSON array
    feature_names TEXT[],              -- Feature names for reference
    context JSONB,                     -- Context: hour, day_type, location_type, etc.
    duration_seconds NUMERIC(5,2),
    sample_rate INTEGER,
    source_file_name TEXT,             -- Original filename (for audit)
    created_at TIMESTAMPTZ DEFAULT NOW(),
    
    CONSTRAINT valid_features CHECK (jsonb_array_length(features) = 47),
    CONSTRAINT valid_duration CHECK (duration_seconds > 0 AND duration_seconds <= 60)
);

-- Cognitive load predictions
CREATE TABLE IF NOT EXISTS predictions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    audio_feature_id UUID REFERENCES audio_features(id) ON DELETE CASCADE,
    predicted_score NUMERIC(3,1) NOT NULL,
    confidence_interval NUMERIC(3,1),
    feature_importance JSONB,         -- SHAP values
    model_version VARCHAR(50),
    created_at TIMESTAMPTZ DEFAULT NOW(),
    
    CONSTRAINT valid_score CHECK (predicted_score >= 0 AND predicted_score <= 10),
    CONSTRAINT valid_confidence CHECK (confidence_interval >= 0)
);

-- Anomaly events
CREATE TABLE IF NOT EXISTS anomalies (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    audio_feature_id UUID REFERENCES audio_features(id) ON DELETE CASCADE,
    reconstruction_error NUMERIC,
    threshold_value NUMERIC,
    anomaly_type VARCHAR(100),
    severity VARCHAR(20) CHECK (severity IN ('low', 'medium', 'high')),
    created_at TIMESTAMPTZ DEFAULT NOW(),
    
    CONSTRAINT valid_error CHECK (reconstruction_error >= 0)
);

-- User check-ins (for training data)
CREATE TABLE IF NOT EXISTS check_ins (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID,                      -- Anonymized user identifier
    audio_feature_id UUID REFERENCES audio_features(id) ON DELETE CASCADE,
    self_reported_stress NUMERIC(3,1),
    self_reported_focus NUMERIC(3,1),
    self_reported_mood NUMERIC(3,1),
    tags TEXT[],                       -- ["work", "commute", "park", etc.]
    notes TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    
    CONSTRAINT valid_stress CHECK (self_reported_stress >= 0 AND self_reported_stress <= 10),
    CONSTRAINT valid_focus CHECK (self_reported_focus IS NULL OR (self_reported_focus >= 0 AND self_reported_focus <= 10)),
    CONSTRAINT valid_mood CHECK (self_reported_mood IS NULL OR (self_reported_mood >= 0 AND self_reported_mood <= 10))
);

-- Aggregated heatmap data (for performance)
CREATE TABLE IF NOT EXISTS heatmap_bins (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    h3_index VARCHAR(20) NOT NULL,     -- H3 hexagon index for spatial binning
    time_bucket VARCHAR(20),           -- "weekday_morning", "weekend_evening", etc.
    avg_cognitive_load NUMERIC(3,1),
    sample_count INTEGER,
    dominant_sound_sources JSONB,      -- Top 3 sound categories
    last_updated TIMESTAMPTZ DEFAULT NOW(),
    
    CONSTRAINT unique_bin UNIQUE (h3_index, time_bucket)
);

-- Indexes for performance
CREATE INDEX IF NOT EXISTS idx_audio_timestamp ON audio_features(timestamp);
CREATE INDEX IF NOT EXISTS idx_audio_location ON audio_features USING GIST(location);
CREATE INDEX IF NOT EXISTS idx_audio_created_at ON audio_features(created_at);

CREATE INDEX IF NOT EXISTS idx_predictions_score ON predictions(predicted_score);
CREATE INDEX IF NOT EXISTS idx_predictions_audio_id ON predictions(audio_feature_id);

CREATE INDEX IF NOT EXISTS idx_anomalies_severity ON anomalies(severity);
CREATE INDEX IF NOT EXISTS idx_anomalies_created_at ON anomalies(created_at);

CREATE INDEX IF NOT EXISTS idx_checkins_user ON check_ins(user_id);
CREATE INDEX IF NOT EXISTS idx_checkins_stress ON check_ins(self_reported_stress);

CREATE INDEX IF NOT EXISTS idx_heatmap_h3 ON heatmap_bins(h3_index);
CREATE INDEX IF NOT EXISTS idx_heatmap_time ON heatmap_bins(time_bucket);

-- View for easy querying of predictions with locations
CREATE OR REPLACE VIEW predictions_with_location AS
SELECT 
    p.id,
    p.predicted_score,
    p.confidence_interval,
    p.model_version,
    p.created_at,
    af.timestamp,
    ST_X(af.location::geometry) AS longitude,
    ST_Y(af.location::geometry) AS latitude,
    af.context,
    af.duration_seconds
FROM predictions p
JOIN audio_features af ON p.audio_feature_id = af.id;

-- View for anomaly analysis
CREATE OR REPLACE VIEW anomalies_with_details AS
SELECT 
    a.id,
    a.anomaly_type,
    a.severity,
    a.reconstruction_error,
    a.created_at,
    af.timestamp,
    ST_X(af.location::geometry) AS longitude,
    ST_Y(af.location::geometry) AS latitude,
    af.features
FROM anomalies a
JOIN audio_features af ON a.audio_feature_id = af.id;

-- Function to get cognitive load by geographic area
CREATE OR REPLACE FUNCTION get_avg_load_in_bbox(
    min_lng NUMERIC,
    min_lat NUMERIC,
    max_lng NUMERIC,
    max_lat NUMERIC,
    start_time TIMESTAMPTZ DEFAULT NULL,
    end_time TIMESTAMPTZ DEFAULT NULL
)
RETURNS TABLE (
    longitude NUMERIC,
    latitude NUMERIC,
    avg_score NUMERIC,
    sample_count BIGINT
) AS $$
BEGIN
    RETURN QUERY
    SELECT 
        ST_X(af.location::geometry) AS longitude,
        ST_Y(af.location::geometry) AS latitude,
        AVG(p.predicted_score) AS avg_score,
        COUNT(*) AS sample_count
    FROM audio_features af
    JOIN predictions p ON p.audio_feature_id = af.id
    WHERE 
        ST_X(af.location::geometry) BETWEEN min_lng AND max_lng
        AND ST_Y(af.location::geometry) BETWEEN min_lat AND max_lat
        AND (start_time IS NULL OR af.timestamp >= start_time)
        AND (end_time IS NULL OR af.timestamp <= end_time)
    GROUP BY ST_X(af.location::geometry), ST_Y(af.location::geometry);
END;
$$ LANGUAGE plpgsql;
