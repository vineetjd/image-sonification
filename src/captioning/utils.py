import tensorflow as tf
import numpy as np
import pickle
import os
from ..config import CAPTIONS_PATH

def load_image(image_path):
    img = tf.io.read_file(image_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (224, 224))
    img = tf.keras.applications.efficientnet.preprocess_input(img)
    return img, image_path

def get_feature_extractor():
    image_model = tf.keras.applications.EfficientNetB0(include_top=False, weights='imagenet')
    new_input = image_model.input
    hidden_layer = image_model.layers[-1].output
    image_features_extract_model = tf.keras.Model(new_input, hidden_layer)
    return image_features_extract_model

def extract_features(image_path, feature_extractor):
    img, _ = load_image(image_path)
    img = tf.expand_dims(img, 0) # Batch size 1
    features = feature_extractor(img, training=False)
    features = tf.reshape(features, (features.shape[0], -1, features.shape[3]))
    return features

def load_captions(captions_path=CAPTIONS_PATH):
    with open(captions_path, 'r') as f:
        captions = f.read()
    
    caption_mapping = {}
    text_data = []
    
    lines = captions.split('\n')
    # Skip header if present
    if lines and lines[0].lower().startswith('image,caption'):
        lines = lines[1:]

    for line in lines:
        # Split by comma, but be careful if caption contains commas. 
        # Ideally use csv module, but for simplicity assuming filename doesn't have comma.
        # Format: filename.jpg,Caption text
        parts = line.split(',', 1) 
        if len(parts) < 2:
            continue
            
        image_id, caption = parts[0], parts[1]
        image_id = image_id.strip()
        caption = caption.strip()
        
        caption = f"<start> {caption} <end>"
        text_data.append(caption)
        
        if image_id not in caption_mapping:
            caption_mapping[image_id] = []
        caption_mapping[image_id].append(caption)
        
    return caption_mapping, text_data

def create_tokenizer(text_data, top_k=5000):
    tokenizer = tf.keras.preprocessing.text.Tokenizer(num_words=top_k,
                                                  oov_token="<unk>",
                                                  filters=r'!"#$%^&*()?.+,:;=?@[\]^_`{|}~')
    tokenizer.fit_on_texts(text_data)
    tokenizer.word_index['<pad>'] = 0
    tokenizer.index_word[0] = '<pad>'
    return tokenizer

def save_tokenizer(tokenizer, path='tokenizer.pkl'):
    with open(path, 'wb') as f:
        pickle.dump(tokenizer, f)

def load_tokenizer_from_file(path='tokenizer.pkl'):
    with open(path, 'rb') as f:
        tokenizer = pickle.load(f)
    return tokenizer

def calc_max_length(tensor):
    return max(len(t) for t in tensor)

def create_padding_mask(seq):
    seq = tf.cast(tf.math.equal(seq, 0), tf.float32)
    # add extra dimensions to add the padding
    # to the attention logits.
    return seq[:, tf.newaxis, tf.newaxis, :]  # (batch_size, 1, 1, seq_len)

def create_look_ahead_mask(size):
    mask = 1 - tf.linalg.band_part(tf.ones((size, size)), -1, 0)
    return mask  # (seq_len, seq_len)
