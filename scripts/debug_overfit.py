import tensorflow as tf
import numpy as np
import os
import time
from src.captioning.model import TransformerDecoder
from src.captioning.utils import load_image, load_captions, load_tokenizer_from_file, calc_max_length, extract_features
from src.captioning.train import CustomSchedule, train_step
from src.config import CAPTIONS_PATH, FLICKR_DATASET_PATH

def debug_overfit():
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
    
    # Optimizer - Use fixed LR for overfitting
    # learning_rate = CustomSchedule(units)
    optimizer = tf.keras.optimizers.Adam(learning_rate=3e-4, beta_1=0.9, beta_2=0.98, epsilon=1e-9)
    
    # Feature Extractor
    image_model = tf.keras.applications.EfficientNetB0(include_top=False, weights='imagenet')
    new_input = image_model.input
    hidden_layer = image_model.layers[-1].output
    feature_extractor = tf.keras.Model(new_input, hidden_layer)

    # Pick ONE image and ONE caption
    image_id = list(caption_mapping.keys())[0]
    image_path = str(FLICKR_DATASET_PATH / image_id)
    caption = caption_mapping[image_id][0]
    
    print(f"Overfitting on image: {image_id}")
    print(f"Caption: {caption}")
    
    # Prepare data
    img, _ = load_image(image_path)
    img = tf.expand_dims(img, 0) # (1, 224, 224, 3)
    
    seq = tokenizer.texts_to_sequences([caption])
    seq = tf.keras.preprocessing.sequence.pad_sequences(seq, maxlen=max_length, padding='post')
    seq = tf.convert_to_tensor(seq, dtype=tf.int64) # (1, max_len)
    
    input_tokens = seq[:, :-1]
    target_tokens = seq[:, 1:]
    
    print("Starting overfitting loop...")
    for epoch in range(100):
        loss, acc = train_step(img, input_tokens, target_tokens, feature_extractor, transformer, optimizer)
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch}: Loss={loss:.4f}, Acc={acc:.4f}")
            
            # Try to generate
            features = extract_features(image_path, feature_extractor)
            result = transformer.simple_gen(features)
            print(f"  Pred: {' '.join(result)}")
            
            if acc > 0.99:
                print("Converged!")
                break

if __name__ == "__main__":
    debug_overfit()
