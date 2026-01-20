import tensorflow as tf
import numpy as np
import nltk
from nltk.translate.bleu_score import corpus_bleu
from tqdm import tqdm
import os
from .utils import load_image, extract_features, load_captions, create_tokenizer, load_tokenizer_from_file, calc_max_length
from .model import TransformerDecoder
from ..config import CAPTIONS_PATH, FLICKR_DATASET_PATH

# Custom Learning Rate Schedule (Must match train.py)
class CustomSchedule(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, d_model, warmup_steps=4000):
        super().__init__()
        self.d_model = d_model
        self.d_model = tf.cast(self.d_model, tf.float32)
        self.warmup_steps = warmup_steps

    def __call__(self, step):
        step = tf.cast(step, dtype=tf.float32)
        arg1 = tf.math.rsqrt(step)
        arg2 = step * (self.warmup_steps ** -1.5)
        return tf.math.rsqrt(self.d_model) * tf.math.minimum(arg1, arg2)

def evaluate_model(transformer, tokenizer, feature_extractor, image_ids, caption_mapping, max_length=50):
    actual, predicted = [], []
    
    print("Generating captions for evaluation...")
    for image_id in tqdm(image_ids):
        image_path = str(FLICKR_DATASET_PATH / image_id)
        if not os.path.exists(image_path):
            continue
            
        # Generate caption
        try:
            # Extract features
            # Note: extract_features returns (1, 7, 7, 1280) for EfficientNetB0
            features = extract_features(image_path, feature_extractor)
            
            # Features are already reshaped in extract_features to (1, 49, 1280)
            # features = tf.reshape(features, (features.shape[0], -1, features.shape[3]))
            
            # Generate using Beam Search
            # We use beam_size=3 to explore top 3 reliable paths
            pred_caption = transformer.beam_search_gen(features, beam_size=3)
            
            # pred_caption is a single string "a brown dog"
            # We need a list of tokens for BLEU and for consistent printing
            pred_tokens = pred_caption.split()
            predicted.append(pred_tokens)
            
            # Get actual captions for this image
            raw_captions = caption_mapping[image_id]
            img_captions = []
            for c in raw_captions:
                # c is "<start> caption text <end>"
                # We want just "caption text" split by space
                # Lowercase to match tokenizer
                tokens = c.lower().split()[1:-1] 
                img_captions.append(tokens)
            actual.append(img_captions)
            
            # DEBUG: Print first 5 examples
            if len(predicted) <= 5:
                print(f"\nImage: {image_id}")
                print(f"Predicted: {pred_caption}")
                print(f"Actual (first): {' '.join(img_captions[0])}")
                
        except Exception as e:
            print(f"Error processing {image_id}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Calculate BLEU scores
    print("Calculating BLEU scores...")
    bleu1 = corpus_bleu(actual, predicted, weights=(1.0, 0, 0, 0))
    bleu2 = corpus_bleu(actual, predicted, weights=(0.5, 0.5, 0, 0))
    bleu3 = corpus_bleu(actual, predicted, weights=(0.3, 0.3, 0.3, 0))
    bleu4 = corpus_bleu(actual, predicted, weights=(0.25, 0.25, 0.25, 0.25))
    
    return bleu1, bleu2, bleu3, bleu4

if __name__ == "__main__":
    # Load data
    print("Loading data...")
    caption_mapping, text_data = load_captions(CAPTIONS_PATH)
    
    # Load tokenizer
    if os.path.exists('tokenizer.pkl'):
        tokenizer = load_tokenizer_from_file('tokenizer.pkl')
    else:
        print("Creating tokenizer...")
        tokenizer = create_tokenizer(text_data)
    
    vocab_size = len(tokenizer.word_index) + 1
    max_length = calc_max_length(tokenizer.texts_to_sequences(text_data))
    
    # Initialize Models
    embedding_dim = 256
    units = 512
    num_layers = 2
    num_heads = 2
    dropout_rate = 0.1
    
    transformer = TransformerDecoder(
        tokenizer=tokenizer,
        units=units,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout_rate=dropout_rate,
        max_length=max_length
    )

    # Optimizer - Match train.py exactly
    learning_rate = CustomSchedule(units, warmup_steps=2000)
    optimizer = tf.keras.optimizers.Adam(learning_rate, beta_1=0.9, beta_2=0.98, epsilon=1e-9)

    checkpoint_path = "./checkpoints/train_transformer"
    # ONLY restore the transformer, ignore optimizer
    ckpt = tf.train.Checkpoint(transformer=transformer)
    ckpt_manager = tf.train.CheckpointManager(ckpt, checkpoint_path, max_to_keep=5)
    
    # Force build the model by calling it on dummy data
    print("Building model...")
    dummy_img = tf.zeros((1, 49, 1280))
    dummy_tar = tf.zeros((1, 1), dtype=tf.int64)
    _ = transformer((dummy_img, dummy_tar), training=False)

    # DEBUG: Check weights before restore
    print(f"Weight sample before restore (feature_dense): {transformer.feature_dense.kernel.numpy().mean()}")

    # Priority 1: Check 'best' checkpoint
    best_ckpt_path = "./checkpoints/train_transformer/best"
    best_ckpt_manager = tf.train.CheckpointManager(ckpt, best_ckpt_path, max_to_keep=1)
    
    if best_ckpt_manager.latest_checkpoint:
        print(f"Found BEST checkpoint at {best_ckpt_path}")
        status = ckpt.restore(best_ckpt_manager.latest_checkpoint).expect_partial()
        print(f'Restored from BEST checkpoint: {best_ckpt_manager.latest_checkpoint}')
        print(f"Weight sample after restore (feature_dense): {transformer.feature_dense.kernel.numpy().mean()}")
    
    # Priority 2: Check standard latest checkpoint
    elif ckpt_manager.latest_checkpoint:
        print(f"No 'best' checkpoint found. Falling back to latest in {checkpoint_path}")
        # Use expect_partial() because checkpoint has optimizer data we are ignoring
        status = ckpt.restore(ckpt_manager.latest_checkpoint).expect_partial()
        print(f'Restored from checkpoint: {ckpt_manager.latest_checkpoint}')
        # DEBUG: Check weights after restore
        print(f"Weight sample after restore (feature_dense): {transformer.feature_dense.kernel.numpy().mean()}")
    else:
        print("Warning: No checkpoints found anywhere! Evaluating untrained model.")
    
    # Feature extractor (EfficientNetB0)
    image_model = tf.keras.applications.EfficientNetB0(include_top=False, weights='imagenet')
    image_model.trainable = False # Match train.py
    new_input = image_model.input
    hidden_layer = image_model.layers[-1].output
    feature_extractor = tf.keras.Model(new_input, hidden_layer)
    
    # Select a subset of images for evaluation (e.g., first 20)
    all_image_ids = list(caption_mapping.keys())
    test_image_ids = all_image_ids[:5] # Reduce to 5 for debugging
    
    print(f"Evaluating on {len(test_image_ids)} images...")
    
    # DEBUG: Inspect features for first image
    first_img_path = str(FLICKR_DATASET_PATH / test_image_ids[0])
    feats = extract_features(first_img_path, feature_extractor)
    print(f"Feature stats: Mean={np.mean(feats)}, Std={np.std(feats)}, Max={np.max(feats)}, Min={np.min(feats)}")

    b1, b2, b3, b4 = evaluate_model(transformer, tokenizer, feature_extractor, test_image_ids, caption_mapping)
    
    print(f"BLEU-1: {b1}")
    print(f"BLEU-2: {b2}")
    print(f"BLEU-3: {b3}")
    print(f"BLEU-4: {b4}")
