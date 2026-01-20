import sys
import os
# Add project root to path
sys.path.append(os.path.abspath("c:/Users/vinee/dev/image-sonification/project"))

try:
    print("Attempting imports...")
    from src.captioning.model import VGG16_Encoder, Rnn_Local_Decoder
    print("Captioning model imported.")
    from src.captioning.utils import load_image, get_feature_extractor
    print("Captioning utils imported.")
    from src.music.generator import load_music_model
    print("Music generator imported.")
    from src.config import CAPTIONS_PATH
    print("Config imported.")
    print("All imports successful!")
except Exception as e:
    print(f"Import failed: {e}")
    exit(1)
