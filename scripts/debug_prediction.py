import tensorflow as tf
from src.captioning.model import TransformerDecoder
from src.captioning.utils import load_tokenizer_from_file

# Load tokenizer to get vocab size
tokenizer = load_tokenizer_from_file('tokenizer.pkl')
vocab_size = len(tokenizer.word_index) + 1
max_length = 50

# Recreate model structure
transformer = TransformerDecoder(
    tokenizer=tokenizer,
    units=512,
    num_layers=2,
    num_heads=2,
    dropout_rate=0.1,
    max_length=max_length
)

# Load weights
checkpoint_path = "./checkpoints/train_transformer"
ckpt = tf.train.Checkpoint(transformer=transformer)
ckpt_manager = tf.train.CheckpointManager(ckpt, checkpoint_path, max_to_keep=5)

import os
print(f"Current Directory: {os.getcwd()}")
if os.path.exists("./checkpoints"):
    print(f"Checkpoints dir content: {os.listdir('./checkpoints')}")
    if os.path.exists("./checkpoints/train_transformer"):
        print(f"Transformer ckpt dir content: {os.listdir('./checkpoints/train_transformer')}")

ckpt = tf.train.Checkpoint(transformer=transformer)
ckpt_manager = tf.train.CheckpointManager(ckpt, checkpoint_path, max_to_keep=5)

if ckpt_manager.latest_checkpoint:
    ckpt.restore(ckpt_manager.latest_checkpoint).expect_partial()
    print(f"Restored from {ckpt_manager.latest_checkpoint}")
else:
    print(f"No checkpoint found in {checkpoint_path}!")
    # Use explicit path fallback for debugging
    fallback = "./checkpoints/train_transformer/ckpt-20"
    if os.path.exists(fallback + ".index"):
         print(f"Attempting fallback restore from {fallback}")
         ckpt.restore(fallback).expect_partial()
    else:
         exit()

# Build model
dummy_img = tf.zeros((1, 49, 1280))
dummy_tar = tf.zeros((1, 1), dtype=tf.int64)
_ = transformer((dummy_img, dummy_tar), training=False)

# Inspect Weights
print("\n--- Weight Inspection ---")
for layer in transformer.layers:
    if hasattr(layer, 'trainable_variables'):
        if len(layer.trainable_variables) > 0:
            print(f"Layer: {layer.name}")
            for v in layer.trainable_variables:
                mean = v.numpy().mean()
                std = v.numpy().std()
                print(f"  {v.name}: Mean={mean:.4f}, Std={std:.4f}")
                if tf.math.is_nan(mean) or tf.math.is_inf(mean):
                    print("  CRITICAL: Weight contains NaNs or Infs!")

# Inspect Predictions
print("\n--- Prediction Inspection ---")
dummy_img = tf.random.normal((1, 49, 1280))
dummy_tar = tf.constant([[tokenizer.word_index['<start>']]], dtype=tf.int64)

preds = transformer((dummy_img, dummy_tar), training=False) # (1, 1, vocab)
logits = preds[0, 0, :]
probs = tf.nn.softmax(logits).numpy()

top_probs, top_ids = tf.math.top_k(logits, k=5)
print("Top 5 Logits:")
for i in range(5):
    idx = top_ids[i].numpy()
    score = top_probs[i].numpy()
    word = tokenizer.index_word.get(idx, '<unk>')
    print(f"  {word} ({idx}): {score:.4f}")

# Check unk logic specifically
unk_idx = tokenizer.word_index['<unk>']
print(f"\n<unk> ({unk_idx}) Logit: {logits[unk_idx].numpy():.4f}, Prob: {probs[unk_idx]:.4f}")
print(f"<start> Logit: {logits[tokenizer.word_index['<start>']].numpy():.4f}")
print(f"a Logit: {logits[tokenizer.word_index['a']].numpy():.4f}")
