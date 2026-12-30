"""Shared paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "sen1floods11"
IMAGE_DIR = DATA_DIR / "S1Hand"
LABEL_DIR = DATA_DIR / "LabelHand"
SPLIT_DIR = DATA_DIR / "splits"
OUTPUT_DIR = ROOT / "outputs" / "phase1"

BUCKET = "sen1floods11"
REMOTE_PREFIXES = {
    "v1.1/data/flood_events/HandLabeled/S1Hand/": IMAGE_DIR,
    "v1.1/data/flood_events/HandLabeled/LabelHand/": LABEL_DIR,
    "v1.1/splits/flood_handlabeled/": SPLIT_DIR,
}

SPLIT_FILES = {
    "train": "flood_train_data.csv",
    "valid": "flood_valid_data.csv",
    "test": "flood_test_data.csv",
    "bolivia": "flood_bolivia_data.csv",
}

# Rough box around Assam (west, south, east, north). It includes some neighbouring land.
ASSAM_BOX = (89.7, 24.1, 96.1, 28.0)
