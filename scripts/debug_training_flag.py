import tensorflow as tf
import numpy as np
import os
from src.captioning.model import TransformerDecoder
from src.captioning.utils import load_image, load_captions, load_tokenizer_from_file, calc_max_length, extract_features
from src.captioning.train import CustomSchedule
from src.config import CAPTIONS_PATH, FLICKR_DATASET_PATH

def debug_training_flag():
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
    image_id = list(caption_mapping.keys())[0]
    image_path = str(FLICKR_DATASET_PATH / image_id)
    actual_caption = caption_mapping[image_id][0]
    
    print(f"\nTesting on image: {image_id}")
    print(f"Actual Caption: {actual_caption}")
    
    # Extract features
    features = extract_features(image_path, feature_extractor)
    print(f"Feature Stats: Mean={tf.reduce_mean(features):.4f}, Std={tf.math.reduce_std(features):.4f}, Min={tf.reduce_min(features):.4f}, Max={tf.reduce_max(features):.4f}")
    
    # 1. Test with training=False (Standard Inference)
    print("\n--- Inference with training=False ---")
    result_false = simple_gen_custom(transformer, features, training=False)
    pred_text_false = ' '.join(result_false)
    print(f"Predicted: {pred_text_false}")
    calculate_bleu(actual_caption, pred_text_false)
    
    # 2. Test with training=True (Training Mode Inference)
    print("\n--- Inference with training=True ---")
    result_true = simple_gen_custom(transformer, features, training=True)
    pred_text_true = ' '.join(result_true)
    print(f"Predicted: {pred_text_true}")
    calculate_bleu(actual_caption, pred_text_true)

def calculate_bleu(actual, predicted):
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    
    # Preprocess actual: remove <start>, <end>, split
    ref = actual.replace('<start>', '').replace('<end>', '').strip().split()
    hyp = predicted.split()
    
    cc = SmoothingFunction()
    b1 = sentence_bleu([ref], hyp, weights=(1, 0, 0, 0), smoothing_function=cc.method1)
    b4 = sentence_bleu([ref], hyp, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=cc.method1)
    
    print(f"BLEU-1: {b1:.4f}")
    print(f"BLEU-4: {b4:.4f}")

def simple_gen_custom(model, image, training=False):
    # Initial token
    initial = model.tokenizer.texts_to_sequences(['<start>'])
    initial = tf.convert_to_tensor(initial, dtype=tf.int64) # (1, 1)
    
    tokens = initial
    
    for n in range(20): # Short generation
        # Pass through model with specific training flag
        preds = model((image, tokens), training=training) 
        
        # Select last token logits
        preds = preds[:, -1, :]  # (1, vocab_size)
        
        if n == 0:
            probs = tf.nn.softmax(preds, axis=-1)
            top_probs, top_ids = tf.math.top_k(probs, k=5)
            print(f"Top 5 predictions at step 0:")
            for i in range(5):
                tid = top_ids[0][i].numpy()
                prob = top_probs[0][i].numpy()
                word = model.tokenizer.index_word.get(tid, '<unk>')
                print(f"  {word} ({tid}): {prob:.4f}")
        
        # Greedy decode
        next_token = tf.argmax(preds, axis=-1)[:, tf.newaxis]
        
        # Append to sequence
        tokens = tf.concat([tokens, next_token], axis=1)
        
        if model.tokenizer.index_word.get(next_token.numpy()[0][0]) == '<end>':
            break
            
    # Decode
    result = []
    for i in tokens.numpy()[0]:
        word = model.tokenizer.index_word.get(i)
        if word == '<start>': continue
        if word == '<end>': break
        result.append(word)
        
    return result

if __name__ == "__main__":
    debug_training_flag()
