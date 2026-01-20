import os
from pathlib import Path
from src.config import CAPTIONS_PATH, DATA_DIR

print(f"DATA_DIR: {DATA_DIR}")
print(f"CAPTIONS_PATH: {CAPTIONS_PATH}")

if DATA_DIR.exists():
    print(f"DATA_DIR exists.")
    print(f"Contents of DATA_DIR: {os.listdir(DATA_DIR)}")
else:
    print(f"DATA_DIR does NOT exist.")

if CAPTIONS_PATH.exists():
    print(f"CAPTIONS_PATH exists.")
else:
    print(f"CAPTIONS_PATH does NOT exist.")

