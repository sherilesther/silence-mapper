"""Audio validation utilities."""
from pathlib import Path
from typing import Tuple, Optional
import magic  # python-magic for file type detection

from ...common.logger import setup_logger
from ...common.config import settings

logger = setup_logger(__name__)


class AudioValidator:
    """Validates audio files before processing."""
    
    def __init__(self):
        self.max_duration = settings.max_audio_duration_seconds
        self.supported_formats = settings.supported_formats
        self.max_file_size_mb = 50  # 50MB max
    
    def validate(self, file_path: Path) -> Tuple[bool, Optional[str]]:
        """
        Validate an audio file.
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        # Check existence
        if not file_path.exists():
            return False, f"File not found: {file_path}"
        
        # Check file size
        file_size_mb = file_path.stat().st_size / (1024 * 1024)
        if file_size_mb > self.max_file_size_mb:
            return False, f"File too large: {file_size_mb:.2f}MB (max: {self.max_file_size_mb}MB)"
        
        # Check format by extension
        extension = file_path.suffix.lower().lstrip('.')
        if extension not in self.supported_formats:
            return False, f"Unsupported format: {extension} (supported: {', '.join(self.supported_formats)})"
        
        # All checks passed
        return True, None
    
    def sanitize_filename(self, filename: str) -> str:
        """
        Sanitize filename to prevent path traversal attacks.
        
        Args:
            filename: Original filename
            
        Returns:
            Sanitized filename
        """
        # Remove path components
        filename = Path(filename).name
        
        # Remove special characters
        safe_chars = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-')
        filename = ''.join(c if c in safe_chars else '_' for c in filename)
        
        return filename
