
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    SECRET_KEY: str
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    TEMP_FILE_ENCRYPTION_KEY: str | None = None
    REDIS_URL: str = "redis://127.0.0.1:6379/0"

    STAGING_DIR: str = "storage/staging"
    RESULTS_DIR: str = "storage/results"
    STAGING_TTL_HOURS: int = 2
    MAX_UPLOAD_SIZE: int = 80 * 1024 * 1024

    TEXTURE_DETECTOR_CKPT: str = ""
    AUTHENTICITY_THRESHOLD: float = 0.60
    FAKE_PROB_THRESHOLD: float = 0.50
    FORENSIC_SIDECAR_URL: str = ""
    FORENSIC_SIDECAR_TIMEOUT: float = 20
    CLASSIFIER_CKPT: str = ""
    CLASSIFIER_LABELS: str = ""
    CLASSIFIER_PREPROCESS: str = ""
    ANALYZE_MAX_UPLOAD_MB: float = 12

    class Config:
        env_file = ".env"


settings = Settings()