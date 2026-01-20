import tensorflow as tf
import numpy as np
import os
from src.captioning.model import TransformerDecoder
from src.captioning.utils import load_image, load_captions, load_tokenizer_from_file, calc_max_length, extract_features
from src.captioning.train import CustomSchedule
from src.config import CAPTIONS_PATH, FLICKR_DATASET_PATH

def debug_inference():
    print("Loading resources...")
    tokenizer = load_tokenizer_from_file('tokenizer.pkl')
    caption_mapping, text_data = load_captions(CAPTIONS_PATH)
    max_length = calc_max_length(tokenizer.texts_to_sequences(text_data))
    
    # Model Params
    embedding_dim = 256
    units = 512
    num_layers = 2
    num_heads = 2
    dropout_rate = 0.1
    
    # Initialize Transformer
    transformer = TransformerDecoder(
        tokenizer=tokenizer,
        units=units,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout_rate=dropout_rate,
        max_length=max_length
    )
    
    # Optimizer & Checkpoint
    learning_rate = CustomSchedule(units)
    optimizer = tf.keras.optimizers.Adam(learning_rate, beta_1=0.9, beta_2=0.98, epsilon=1e-9)
    
    checkpoint_path = "./checkpoints/train_transformer"
    ckpt = tf.train.Checkpoint(transformer=transformer, optimizer=optimizer)
    ckpt_manager = tf.train.CheckpointManager(ckpt, checkpoint_path, max_to_keep=5)
    
    # Force build
    print("Building model...")
    dummy_img = tf.zeros((1, 49, 1280))
    dummy_tar = tf.zeros((1, 1), dtype=tf.int64)
    _ = transformer((dummy_img, dummy_tar), training=False)
    
    if ckpt_manager.latest_checkpoint:
        ckpt.restore(ckpt_manager.latest_checkpoint).expect_partial()
        print(f'Restored from checkpoint: {ckpt_manager.latest_checkpoint}')
    else:
        print("No checkpoint found!")
        return

    # Feature Extractor
    image_model = tf.keras.applications.EfficientNetB0(include_top=False, weights='imagenet')
    new_input = image_model.input
    hidden_layer = image_model.layers[-1].output
    feature_extractor = tf.keras.Model(new_input, hidden_layer)

    # Test on a known training image
    # Let's pick the first image from caption_mapping
    image_id = list(caption_mapping.keys())[0]
    image_path = str(FLICKR_DATASET_PATH / image_id)
    actual_caption = caption_mapping[image_id][0]
    
    print(f"\nTesting on image: {image_id}")
    print(f"Actual Caption: {actual_caption}")
    
    # Extract features
    features = extract_features(image_path, feature_extractor)
    # extract_features returns (1, 49, 1280)
    
    # Generate
    print("Generating...")
    result = transformer.simple_gen(features, temperature=0.0)
    print(f"Predicted Caption: {' '.join(result)}")

if __name__ == "__main__":
    debug_inference()
