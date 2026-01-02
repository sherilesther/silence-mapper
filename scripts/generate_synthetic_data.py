"""
Generate synthetic training data for Silence Mapper MVP.

Creates audio features + cognitive load labels based on heuristics.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import json

# Add parent to path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.common.logger import setup_logger
from src.common.config import settings

logger = setup_logger(__name__)


def generate_synthetic_audio_features(n_samples: int = 1000) -> np.ndarray:
    """
    Generate synthetic 47-dimensional audio features.
    
    Simulates different acoustic environments:
    - Quiet (parks, nature)
    - Moderate (residential)
    - Loud (traffic, construction)
    """
    features = []
    
    for _ in range(n_samples):
        # Random environment type
        env_type = np.random.choice(['quiet', 'moderate', 'loud'], p=[0.3, 0.4, 0.3])
        
        # MFCCs (20 features)
        if env_type == 'quiet':
            mfcc_base = np.random.normal(-5, 2, 20)
        elif env_type == 'moderate':
            mfcc_base = np.random.normal(0, 3, 20)
        else:  # loud
            mfcc_base = np.random.normal(5, 4, 20)
        
        # Spectral features (5 features)
        if env_type == 'quiet':
            spectral = [
                np.random.uniform(1000, 2000),  # centroid
                np.random.uniform(2000, 3000),  # rolloff
                np.random.uniform(500, 1000),   # bandwidth
                np.random.uniform(10, 20),      # contrast
                np.random.uniform(0.1, 0.3)     # flatness
            ]
        elif env_type == 'moderate':
            spectral = [
                np.random.uniform(1500, 2500),
                np.random.uniform(2500, 4000),
                np.random.uniform(800, 1500),
                np.random.uniform(15, 25),
                np.random.uniform(0.2, 0.4)
            ]
        else:
            spectral = [
                np.random.uniform(2000, 3500),
                np.random.uniform(3500, 5000),
                np.random.uniform(1200, 2000),
                np.random.uniform(20, 35),
                np.random.uniform(0.3, 0.6)
            ]
        
        # Temporal features (4 features)
        temporal = [
            np.random.uniform(0.05, 0.15),  # zcr_mean
            np.random.uniform(0.01, 0.05),  # zcr_std
            np.random.uniform(60, 140),     # tempo
            np.random.uniform(0.1, 0.5)     # onset_strength
        ]
        
        # Rhythmic features (8 features)
        rhythmic = np.random.uniform(0.1, 0.6, 8).tolist()
        
        # Semantic categories (10 features - one-hot)
        semantic = [0.0] * 10
        if env_type == 'quiet':
            category = np.random.choice([4, 8])  # nature or quiet
        elif env_type == 'moderate':
            category = np.random.choice([3, 5, 9])  # voices, music, other
        else:
            category = np.random.choice([0, 1, 2])  # traffic, siren, construction
        semantic[category] = 1.0
        
        # Combine all features
        sample = np.array(mfcc_base.tolist() + spectral + temporal + rhythmic + semantic)
        features.append(sample)
    
    return np.array(features, dtype=np.float32)


def generate_cognitive_load_labels(features: np.ndarray) -> np.ndarray:
    """
    Generate cognitive load labels based on feature heuristics.
    
    Higher cognitive load for:
    - High energy sounds (traffic, construction)
    - Unpredictable sounds (sirens)
    - Low nature sounds
    """
    labels = []
    
    for feature_vec in features:
        # Semantic categories (last 10 features)
        categories = feature_vec[-10:]
        
        # Base score from categories
        category_idx = np.argmax(categories)
        category_scores = {
            0: 7.5,  # traffic
            1: 8.5,  # siren
            2: 8.0,  # construction
            3: 6.0,  # voices
            4: 3.0,  # nature
            5: 5.0,  # music
            6: 6.5,  # mechanical
            7: 8.0,  # alarm
            8: 2.0,  # quiet
            9: 5.5   # other
        }
        
        base_score = category_scores[category_idx]
        
        # Modulate by spectral features
        spectral_centroid = feature_vec[20]  # Index of spectral_centroid
        if spectral_centroid > 2500:
            base_score += np.random.uniform(0, 0.5)
        
        # Add noise
        score = base_score + np.random.normal(0, 0.8)
        score = np.clip(score, 0.0, 10.0)
        
        labels.append(score)
    
    return np.array(labels, dtype=np.float32)


def generate_context_features(n_samples: int) -> pd.DataFrame:
    """Generate context features (hour, day_type, location_type, sensitivity)."""
    contexts = []
    
    for _ in range(n_samples):
        context = {
            'hour': np.random.randint(0, 24),
            'day_type': np.random.choice([0, 1], p=[0.7, 0.3]),  # 0=weekday, 1=weekend
            'location_type': np.random.choice([0, 1, 2], p=[0.3, 0.5, 0.2]),  # indoor/outdoor/transit
            'user_sensitivity': np.random.choice([0, 1, 2], p=[0.3, 0.5, 0.2])  # low/medium/high
        }
        contexts.append(context)
    
    return pd.DataFrame(contexts)


def main():
    """Generate and save synthetic dataset."""
    n_samples = 2000
    
    logger.info(f"Generating {n_samples} synthetic samples...")
    
    # Generate features
    audio_features = generate_synthetic_audio_features(n_samples)
    logger.info(f"Generated audio features: shape={audio_features.shape}")
    
    # Generate labels
    labels = generate_cognitive_load_labels(audio_features)
    logger.info(f"Generated labels: mean={np.mean(labels):.2f}, std={np.std(labels):.2f}")
    
    # Generate context
    contexts = generate_context_features(n_samples)
    logger.info(f"Generated context features")
    
    # Combine audio + context
    combined_features = np.concatenate([
        audio_features,
        contexts.values
    ], axis=1)
    
    # Save
    data_dir = Path(settings.data_path) / 'datasets'
    data_dir.mkdir(parents=True, exist_ok=True)
    
    np.save(data_dir / 'synthetic_features.npy', combined_features)
    np.save(data_dir / 'synthetic_labels.npy', labels)
    
    # Save feature names
    from src.features.audio.feature_extractor import AudioFeatureExtractor
    extractor = AudioFeatureExtractor()
    audio_feature_names = extractor._get_feature_names()
    context_feature_names = ['hour', 'day_type', 'location_type', 'user_sensitivity']
    all_feature_names = audio_feature_names + context_feature_names
    
    with open(data_dir / 'feature_names.json', 'w') as f:
        json.dump(all_feature_names, f, indent=2)
    
    logger.info(f"Saved dataset to {data_dir}")
    logger.info(f"Features shape: {combined_features.shape}")
    logger.info(f"Labels shape: {labels.shape}")
    
    # Statistics
    print("\n=== Dataset Statistics ===")
    print(f"Total samples: {n_samples}")
    print(f"Feature dimensions: {combined_features.shape[1]}")
    print(f"Label range: [{np.min(labels):.2f}, {np.max(labels):.2f}]")
    print(f"Label mean: {np.mean(labels):.2f} ± {np.std(labels):.2f}")
    print(f"\nLabel distribution:")
    print(f"  Low (0-3): {np.sum(labels < 3)} ({100*np.sum(labels < 3)/n_samples:.1f}%)")
    print(f"  Medium (3-7): {np.sum((labels >= 3) & (labels < 7))} ({100*np.sum((labels >= 3) & (labels < 7))/n_samples:.1f}%)")
    print(f"  High (7-10): {np.sum(labels >= 7)} ({100*np.sum(labels >= 7)/n_samples:.1f}%)")


if __name__ == "__main__":
    main()
