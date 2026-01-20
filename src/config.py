import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Default to a local data directory if not specified
DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
FLICKR_DATASET_PATH = DATA_DIR / "Images"
CAPTIONS_PATH = DATA_DIR / "captions.txt"

print(f"Data directory: {DATA_DIR}")
print(f"Flickr dataset path: {FLICKR_DATASET_PATH}")
print(f"Captions path: {CAPTIONS_PATH}")

# Ensure data directory exists
if not DATA_DIR.exists():
    print(f"Warning: Data directory {DATA_DIR} does not exist. Please configure DATA_DIR or move your data.")
