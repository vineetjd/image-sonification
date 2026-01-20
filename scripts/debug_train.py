import sys
import traceback

print("Attempting to import src.captioning.train...")
try:
    import src.captioning.train
    print("Import successful.")
except Exception:
    traceback.print_exc()

print("Attempting to run train function...")
try:
    src.captioning.train.train()
except Exception:
    traceback.print_exc()
