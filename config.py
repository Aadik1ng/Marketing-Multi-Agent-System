import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

class Config:
    """Configuration settings for the Marketing Multi-Agent System"""
    
    # API Configuration
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    
    # Dataset Configuration
    DATASET_PATH = Path(os.getenv("DATASET_PATH", "dataset"))
    
    # Logging Configuration
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    
    # Redis Configuration
    REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
    
    # Celery Configuration
    CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379")
    CELERY_RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379")
    
    # Agent Configuration
    MAX_CONTEXT_LENGTH = 8192
    MEMORY_CONSOLIDATION_INTERVAL = 3600  # 1 hour
    
    # Performance Thresholds
    LEAD_SCORE_THRESHOLD = 70
    CONVERSION_THRESHOLD = 0.05
    ENGAGEMENT_THRESHOLD = 0.1
    
    # Communication Protocol
    MESSAGE_TIMEOUT = 30
    MAX_RETRIES = 3
    
    @classmethod
    def get_dataset_file(cls, filename: str) -> Path:
        """Get full path to dataset file"""
        return cls.DATASET_PATH / filename
    
    @classmethod
    def validate_config(cls) -> bool:
        """Validate required configuration settings"""
        required_settings = [
            cls.GEMINI_API_KEY,
            cls.DATASET_PATH
        ]
        return all(setting is not None for setting in required_settings)