"""
Configuration settings for the anemia detection project.
"""
import logging
from pathlib import Path
from typing import Optional

# Setup logging
def setup_logging(level: int = logging.INFO, log_file: Optional[Path] = None) -> logging.Logger:
    """
    Setup logging configuration.
    
    Args:
        level: Logging level (default: INFO)
        log_file: Optional path to log file
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger('anemia')
    logger.setLevel(level)
    
    # Remove existing handlers
    logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    # File handler if specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
    
    return logger

# Default paths
DEFAULT_MODEL_PATH = Path('anemia_model.pkl')
DEFAULT_SEGMENTED_MODEL_PATH = Path('anemia_model_segmented.pkl')
DEFAULT_DATASET_CACHE = Path.home() / '.cache' / 'kagglehub' / 'datasets' / 'harshwardhanfartale' / 'eyes-defy-anemia'

# Model configuration
DEFAULT_IMAGE_SIZE = 512
DEFAULT_BATCH_SIZE = 16
DEFAULT_EPOCHS = 50
DEFAULT_LEARNING_RATE = 1e-3

# Normal ranges for Hb
HB_NORMAL_RANGE_WOMEN = (12.0, 16.0)  # g/dL
HB_NORMAL_RANGE_MEN = (14.0, 18.0)  # g/dL

# Dataset configuration
DATASET_NAME = "harshwardhanfartale/eyes-defy-anemia"
DATASET_SUBDIR = "dataset anemia"

