print("DEBUG: Starting train.py...")
import tensorflow as tf
print("DEBUG: Imported tensorflow")
import numpy as np
import os
import time
import pickle
from sklearn.model_selection import train_test_split
print("DEBUG: Importing local modules...")
from .model import TransformerDecoder
from .utils import load_image, load_captions, create_tokenizer, save_tokenizer, calc_max_length
from ..config import CAPTIONS_PATH, FLICKR_DATASET_PATH, DATA_DIR
print("DEBUG: Imports complete.")

# Constants
BATCH_SIZE = 32 # Increased batch size for Transformer
BUFFER_SIZE = 1000
embedding_dim = 256
units = 512
num_layers = 2
num_heads = 2
dropout_rate = 0.5
EPOCHS = 30

print("DEBUG: Total epochs is ", EPOCHS)

# Custom Learning Rate Schedule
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

def masked_loss(labels, preds):
    loss = tf.nn.sparse_softmax_cross_entropy_with_logits(labels, preds)
    mask = (labels != 0) & (loss < 1e8) 
    mask = tf.cast(mask, loss.dtype)
    loss = loss*mask
    loss = tf.reduce_sum(loss)/tf.reduce_sum(mask)
    return loss

def masked_acc(labels, preds):
    mask = tf.cast(labels!=0, tf.float32)
    preds = tf.argmax(preds, axis=-1)
    labels = tf.cast(labels, tf.int64)
    match = tf.cast(preds == labels, mask.dtype)
    acc = tf.reduce_sum(match*mask)/tf.reduce_sum(mask)
    return acc

@tf.function
def train_step(img_tensor, input_tokens, target_tokens, feature_extractor, transformer, optimizer):
    with tf.GradientTape() as tape:
        # Extract features (Frozen for now)
        features = feature_extractor(img_tensor, training=False)
        # Reshape (batch, 7, 7, 1280) -> (batch, 49, 1280)
        features = tf.reshape(features, (features.shape[0], -1, features.shape[3]))
        
        # Forward pass
        predictions = transformer((features, input_tokens), training=True)
        loss = masked_loss(target_tokens, predictions)

    gradients = tape.gradient(loss, transformer.trainable_variables)
    optimizer.apply_gradients(zip(gradients, transformer.trainable_variables))
    
    acc = masked_acc(target_tokens, predictions)
    return loss, acc

@tf.function
def validate_step(img_tensor, input_tokens, target_tokens, feature_extractor, transformer):
    # Extract features
    features = feature_extractor(img_tensor, training=False)
    features = tf.reshape(features, (features.shape[0], -1, features.shape[3]))
    
    # Forward pass (training=False)
    predictions = transformer((features, input_tokens), training=False)
    loss = masked_loss(target_tokens, predictions)
    acc = masked_acc(target_tokens, predictions)
    return loss, acc

def train():
    # Load and preprocess data
    print("Loading captions...")
    caption_mapping, text_data = load_captions(CAPTIONS_PATH)
    
    # Create tokenizer
    print("Creating tokenizer...")
    tokenizer = create_tokenizer(text_data)
    save_tokenizer(tokenizer, 'tokenizer.pkl')
    vocab_size = len(tokenizer.word_index) + 1
    print(f"Vocabulary size: {vocab_size}")

    # Create training vectors
    all_captions = []
    all_img_name_vector = []

    for img_name, captions in caption_mapping.items():
        for cap in captions:
            full_path = FLICKR_DATASET_PATH / img_name
            if os.path.exists(full_path):
                all_img_name_vector.append(str(full_path))
                all_captions.append(cap)

    # Shuffle and split
    img_name_train, img_name_val, cap_train, cap_val = train_test_split(
        all_img_name_vector, all_captions, test_size=0.2, random_state=0
    )

    # Tokenize captions
    cap_train = tokenizer.texts_to_sequences(cap_train)
    cap_val_raw = cap_val # Store raw captions for validation printing
    cap_val = tokenizer.texts_to_sequences(cap_val)

    # Pad captions
    max_length = calc_max_length(tokenizer.texts_to_sequences(text_data))
    cap_train = tf.keras.preprocessing.sequence.pad_sequences(cap_train, maxlen=max_length, padding='post')
    cap_val = tf.keras.preprocessing.sequence.pad_sequences(cap_val, maxlen=max_length, padding='post')

    # Create Dataset
    print("Creating tf.data.Dataset...")
    
    # EfficientNetB0 Feature Extractor
    image_model = tf.keras.applications.EfficientNetB0(include_top=False, weights='imagenet')
    image_model.trainable = False # Keep frozen for Transformer training initially
    new_input = image_model.input
    hidden_layer = image_model.layers[-1].output
    image_features_extract_model = tf.keras.Model(new_input, hidden_layer)
    
    def map_func(img_path, cap):
        img, _ = load_image(img_path)
        return img, cap

    dataset = tf.data.Dataset.from_tensor_slices((img_name_train, cap_train))
    # Use map to load images - load_image is pure TF, so no need for numpy_function
    dataset = dataset.map(map_func, num_parallel_calls=tf.data.AUTOTUNE)

    dataset = dataset.shuffle(BUFFER_SIZE).batch(BATCH_SIZE)
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)

    # Validation Dataset
    val_dataset = tf.data.Dataset.from_tensor_slices((img_name_val, cap_val))
    val_dataset = val_dataset.map(map_func, num_parallel_calls=tf.data.AUTOTUNE)
    val_dataset = val_dataset.batch(BATCH_SIZE).prefetch(buffer_size=tf.data.AUTOTUNE)

    # Initialize Transformer
    # Initialize Transformer with new Smart Init support
    transformer = TransformerDecoder(
        tokenizer=tokenizer,
        units=units,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout_rate=dropout_rate,
        max_length=max_length
    )

    # Smart Init: Adapt output layer bias
    print("Adapting output layer bias...")
    # Create a dataset of just the labels for adaptation
    def get_labels(img, cap):
        return cap
    
    label_ds = dataset.map(get_labels)
    transformer.output_layer.adapt(label_ds)
    print("Bias adaptation complete.")

    # Optimizer
    # Use CustomSchedule for long training runs to decay LR
    learning_rate = CustomSchedule(units, warmup_steps=2000)
    optimizer = tf.keras.optimizers.Adam(learning_rate, beta_1=0.9, beta_2=0.98, epsilon=1e-9)

    # Checkpoints
    checkpoint_path = "./checkpoints/train_transformer"
    ckpt = tf.train.Checkpoint(transformer=transformer,
                               optimizer=optimizer)
    ckpt_manager = tf.train.CheckpointManager(ckpt, checkpoint_path, max_to_keep=5)
    
    # Checkpoint Manager for Best Model
    best_ckpt_path = "./checkpoints/train_transformer/best"
    best_ckpt_manager = tf.train.CheckpointManager(ckpt, best_ckpt_path, max_to_keep=1)
    best_val_loss = float('inf')

    start_epoch = 0
    if ckpt_manager.latest_checkpoint:
        start_epoch = int(ckpt_manager.latest_checkpoint.split('-')[-1])
        ckpt.restore(ckpt_manager.latest_checkpoint)
        print(f'Restored from checkpoint: {ckpt_manager.latest_checkpoint}')

    print(f"Starting training for {EPOCHS} epochs...")

    for epoch in range(start_epoch, EPOCHS):
        start = time.time()
        total_loss = 0
        total_acc = 0
        batch_count = 0

        for (batch, (img, target)) in enumerate(dataset):
            # Prepare inputs and targets for Transformer
            # input_tokens: <start> ...
            # target_tokens: ... <end>
            input_tokens = target[:, :-1]
            target_tokens = target[:, 1:]
            
            batch_loss, batch_acc = train_step(img, input_tokens, target_tokens, image_features_extract_model, transformer, optimizer)
            total_loss += batch_loss
            total_acc += batch_acc
            batch_count += 1

            if batch % 100 == 0:
                print(f'Epoch {epoch + 1} Batch {batch} Loss {batch_loss:.4f} Acc {batch_acc:.4f}')

        print(f'Epoch {epoch + 1} Loss {total_loss / batch_count:.4f} Acc {total_acc / batch_count:.4f}')
        print(f'Time taken for 1 epoch {time.time() - start:.2f} sec')

        # Run Validation Loop
        print("Running validation...")
        total_val_loss = 0
        total_val_acc = 0
        val_batch_count = 0
        for (batch, (img, target)) in enumerate(val_dataset):
            input_tokens = target[:, :-1]
            target_tokens = target[:, 1:]
            val_loss, val_acc = validate_step(img, input_tokens, target_tokens, image_features_extract_model, transformer)
            total_val_loss += val_loss
            total_val_acc += val_acc
            val_batch_count += 1
        
        avg_val_loss = total_val_loss / val_batch_count
        avg_val_acc = total_val_acc / val_batch_count
        print(f'Val Loss {avg_val_loss:.4f} Val Acc {avg_val_acc:.4f}')

        # Save Best Checkpoint
        if avg_val_loss < best_val_loss:
            print(f"Validation Loss improved from {best_val_loss:.4f} to {avg_val_loss:.4f}. Saving best model...")
            best_val_loss = avg_val_loss
            best_ckpt_manager.save()

        
        # Validation: Generate caption for one image
        try:
            val_img_path = img_name_val[0]
            img = load_image(val_img_path)[0]
            img = tf.expand_dims(img, 0) # (1, 224, 224, 3)
            val_features = image_features_extract_model(img)
            val_features = tf.reshape(val_features, (1, -1, val_features.shape[3]))
            val_pred = transformer.simple_gen(val_features)
            print(f"Validation Prediction: {' '.join(val_pred)}")
            print(f"Actual: {cap_val_raw[0]}")
        except Exception as e:
            print(f"Validation failed: {e}")

        if (epoch + 1) % 5 == 0:
            ckpt_manager.save()

    print("Training complete.")

if __name__ == "__main__":
    train()
