from dataclasses import dataclass
from pathlib import Path
from typing import Dict


@dataclass
class Config:
    """Configuration class for managing project paths and settings."""

    BASE_DIR: Path = Path(__file__).parent.parent

    # Directory configurations
    FIGURES_DIR: Path = BASE_DIR / "reports" / "figures"
    LOGS_DIR: Path = BASE_DIR / "logs"
    MODEL_CHECKPOINT_DIR: Path = BASE_DIR / "models"
    RAW_DATA_DIR: Path = BASE_DIR / "data" / "raw"
    REPORTS_DIR: Path = BASE_DIR / "reports"
    SUBMISSION_DIR: Path = BASE_DIR / "data" / "submissions"

    # File paths
    TEST_DATA_CLEAN_PATH: Path = BASE_DIR / "data" / "processed" / "test.csv"
    TEST_DATA_RAW_PATH: Path = RAW_DATA_DIR / "test.csv"
    TRAIN_DATA_CLEAN_PATH: Path = BASE_DIR / "data" / "processed" / "train.csv"
    TRAIN_DATA_RAW_PATH: Path = RAW_DATA_DIR / "train.csv"

    def __post_init__(self):
        """Create directories if they don't exist."""
        dirs_to_create = [
            self.FIGURES_DIR,
            self.LOGS_DIR,
            self.MODEL_CHECKPOINT_DIR,
            self.RAW_DATA_DIR,
            self.REPORTS_DIR,
            self.SUBMISSION_DIR,
            self.TEST_DATA_CLEAN_PATH.parent,
        ]

        for dir_path in dirs_to_create:
            dir_path.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> Dict[str, Path]:
        """Convert config to dictionary."""
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}


# Create global config instance
config = Config()
