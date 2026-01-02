"""
Audio Feature Extractor for Silence Mapper.

Extracts 47-dimensional acoustic feature vectors from audio files.
Privacy-first: No raw audio is stored, only mathematical features.
"""
import librosa
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Union, Tuple
import warnings

from ...common.logger import setup_logger
from ...common.config import settings

warnings.filterwarnings('ignore', category=UserWarning)
logger = setup_logger(__name__)


class AudioFeatureExtractor:
    """
    Extracts comprehensive acoustic features from audio files.
    
    Features extracted (47 total):
    - 20 MFCCs (mean, std, max, min for first 5 coefficients)
    - 5 Spectral features (centroid, rolloff, bandwidth, contrast, flatness)
    - 4 Temporal features (zero-crossing rate, tempo, onset strength)
    - 8 Rhythmic features (chroma energy mean & std)
    - 10 Semantic categories (one-hot encoded sound sources)
    """
    
    def __init__(self, sample_rate: int = None):
        """
        Initialize the feature extractor.
        
        Args:
            sample_rate: Target sample rate (default from settings)
        """
        self.sample_rate = sample_rate or settings.sample_rate
        self.feature_dim = 47
        
    def extract_features(
        self, 
        audio_path: Union[str, Path],
        delete_after: bool = False
    ) -> Dict[str, np.ndarray]:
        """
        Extract acoustic features from an audio file.
        
        Args:
            audio_path: Path to audio file
            delete_after: If True, delete the audio file after extraction
            
        Returns:
            Dictionary containing:
                - 'features': 47-dimensional feature vector
                - 'feature_names': List of feature names
                - 'metadata': Audio metadata (duration, sample_rate)
                
        Raises:
            FileNotFoundError: If audio file doesn't exist
            ValueError: If audio format is unsupported or extraction fails
        """
        audio_path = Path(audio_path)
        
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        try:
            # Load audio
            logger.info(f"Loading audio from {audio_path}")
            y, sr = librosa.load(
                audio_path, 
                sr=self.sample_rate,
                duration=settings.max_audio_duration_seconds
            )
            
            duration = librosa.get_duration(y=y, sr=sr)
            logger.info(f"Audio loaded: duration={duration:.2f}s, sr={sr}")
            
            # Extract features
            features = self._extract_all_features(y, sr)
            feature_names = self._get_feature_names()
            
            result = {
                'features': features,
                'feature_names': feature_names,
                'metadata': {
                    'duration': float(duration),
                    'sample_rate': int(sr),
                    'file_path': str(audio_path.name)
                }
            }
            
            logger.info(f"Extracted {len(features)} features successfully")
            
            # Privacy enforcement: Delete raw audio
            if delete_after:
                audio_path.unlink()
                logger.info(f"Deleted raw audio file: {audio_path}")
            
            return result
            
        except Exception as e:
            logger.error(f"Feature extraction failed: {e}")
            raise ValueError(f"Failed to extract features: {e}")
    
    def _extract_all_features(self, y: np.ndarray, sr: int) -> np.ndarray:
        """Extract all 47 acoustic features."""
        features = []
        
        # 1. MFCCs (20 features: mean, std, max, min for first 5 coefficients)
        mfcc_features = self._extract_mfcc_features(y, sr)
        features.extend(mfcc_features)
        
        # 2. Spectral features (5 features)
        spectral_features = self._extract_spectral_features(y, sr)
        features.extend(spectral_features)
        
        # 3. Temporal features (4 features)
        temporal_features = self._extract_temporal_features(y, sr)
        features.extend(temporal_features)
        
        # 4. Rhythmic features (8 features)
        rhythmic_features = self._extract_rhythmic_features(y, sr)
        features.extend(rhythmic_features)
        
        # 5. Semantic categories (10 features - simplified for MVP)
        semantic_features = self._extract_semantic_features(y, sr)
        features.extend(semantic_features)
        
        return np.array(features, dtype=np.float32)
    
    def _extract_mfcc_features(self, y: np.ndarray, sr: int) -> list:
        """Extract MFCC statistics (20 features)."""
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=5)
        
        features = []
        for i in range(5):
            features.append(float(np.mean(mfccs[i])))
            features.append(float(np.std(mfccs[i])))
            features.append(float(np.max(mfccs[i])))
            features.append(float(np.min(mfccs[i])))
        
        return features
    
    def _extract_spectral_features(self, y: np.ndarray, sr: int) -> list:
        """Extract spectral features (5 features)."""
        # Spectral centroid
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        
        # Spectral rolloff
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        
        # Spectral bandwidth
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        
        # Spectral contrast
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        
        # Spectral flatness
        flatness = librosa.feature.spectral_flatness(y=y)
        
        features = [
            float(np.mean(centroid)),
            float(np.mean(rolloff)),
            float(np.mean(bandwidth)),
            float(np.mean(contrast)),
            float(np.mean(flatness))
        ]
        
        return features
    
    def _extract_temporal_features(self, y: np.ndarray, sr: int) -> list:
        """Extract temporal features (4 features)."""
        # Zero-crossing rate
        zcr = librosa.feature.zero_crossing_rate(y)
        
        # Tempo estimation
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        
        # Onset strength
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        
        features = [
            float(np.mean(zcr)),
            float(np.std(zcr)),
            float(tempo),
            float(np.mean(onset_env))
        ]
        
        return features
    
    def _extract_rhythmic_features(self, y: np.ndarray, sr: int) -> list:
        """Extract rhythmic/chroma features (8 features)."""
        # Chroma energy
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        
        features = []
        # Mean and std for each of 4 selected chroma bins
        for i in range(0, 12, 3):  # Sample every 3rd bin (4 bins total)
            features.append(float(np.mean(chroma[i])))
            features.append(float(np.std(chroma[i])))
        
        return features
    
    def _extract_semantic_features(self, y: np.ndarray, sr: int) -> list:
        """
        Extract semantic sound source categories (10 features).
        
        Simplified heuristic-based classification for MVP.
        In production, this would use pre-trained YAMNet or similar.
        
        Categories:
        0: traffic (high energy, low-mid frequency)
        1: siren (high energy, high frequency, periodic)
        2: construction (high energy, irregular)
        3: human_voice (mid frequency, moderate energy)
        4: nature (high frequency, low energy)
        5: music (harmonic, structured)
        6: mechanical (repetitive, mid frequency)
        7: alarm (high frequency, periodic)
        8: quiet (low energy overall)
        9: other
        """
        # Simplified heuristic classification
        features = [0.0] * 10
        
        # Energy-based heuristics
        rms = librosa.feature.rms(y=y)[0]
        energy = float(np.mean(rms))
        
        # Frequency content
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        freq_center = float(np.mean(spectral_centroid))
        
        # Periodicity (tempo confidence)
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
        periodicity = len(beats) / (len(y) / sr) if len(beats) > 0 else 0
        
        # Simple classification logic
        if energy < 0.01:
            features[8] = 1.0  # quiet
        elif freq_center > 4000 and energy > 0.1 and periodicity > 1.5:
            features[1] = 1.0  # siren (high freq, high energy, periodic)
        elif freq_center > 3000 and energy < 0.05:
            features[4] = 1.0  # nature (high freq, low energy)
        elif energy > 0.1 and freq_center < 2000:
            features[0] = 1.0  # traffic (high energy, low-mid freq)
        elif 1000 < freq_center < 3000 and energy > 0.05:
            features[3] = 1.0  # human_voice (mid freq, moderate energy)
        else:
            features[9] = 1.0  # other
        
        return features
    
    def _get_feature_names(self) -> list:
        """Get human-readable feature names."""
        names = []
        
        # MFCCs
        for i in range(1, 6):
            names.extend([
                f'mfcc_{i}_mean',
                f'mfcc_{i}_std',
                f'mfcc_{i}_max',
                f'mfcc_{i}_min'
            ])
        
        # Spectral
        names.extend([
            'spectral_centroid',
            'spectral_rolloff',
            'spectral_bandwidth',
            'spectral_contrast',
            'spectral_flatness'
        ])
        
        # Temporal
        names.extend([
            'zcr_mean',
            'zcr_std',
            'tempo',
            'onset_strength'
        ])
        
        # Rhythmic
        for i in range(4):
            names.extend([f'chroma_{i}_mean', f'chroma_{i}_std'])
        
        # Semantic
        names.extend([
            'category_traffic',
            'category_siren',
            'category_construction',
            'category_human_voice',
            'category_nature',
            'category_music',
            'category_mechanical',
            'category_alarm',
            'category_quiet',
            'category_other'
        ])
        
        return names


def extract_features_batch(
    audio_paths: list,
    delete_after: bool = False
) -> list:
    """
    Extract features from multiple audio files.
    
    Args:
        audio_paths: List of audio file paths
        delete_after: Delete files after extraction
        
    Returns:
        List of feature dictionaries
    """
    extractor = AudioFeatureExtractor()
    results = []
    
    for path in audio_paths:
        try:
            result = extractor.extract_features(path, delete_after=delete_after)
            results.append(result)
        except Exception as e:
            logger.error(f"Failed to process {path}: {e}")
            continue
    
    logger.info(f"Processed {len(results)}/{len(audio_paths)} files successfully")
    return results
