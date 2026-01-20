import tensorflow as tf
import numpy as np
import collections
from .utils import create_padding_mask, create_look_ahead_mask

# -----------------------------------------------------------------------------
# Layers
# -----------------------------------------------------------------------------



class SeqEmbedding(tf.keras.layers.Layer):
    def __init__(self, vocab_size, max_length, depth):
        super().__init__()
        self.d_model = depth
        self.token_embedding = tf.keras.layers.Embedding(
            input_dim=vocab_size,
            output_dim=depth,
            mask_zero=True  # <— important: padding token = 0 is masked
        )
        self.pos_embedding = tf.keras.layers.Embedding(
            input_dim=max_length,
            output_dim=depth
        )
        self.add = tf.keras.layers.Add()

    def call(self, seq):
        # seq: (batch, seq_len) integer tokens
        token_emb = self.token_embedding(seq)  # (batch, seq, depth)

        seq_len = tf.shape(seq)[1]
        positions = tf.range(seq_len)[tf.newaxis, :]  # (1, seq)
        pos_emb = self.pos_embedding(positions)       # (1, seq, depth)

        # Tile pos_emb to match batch size for Add layer (fix for strict shape check)
        pos_emb = tf.tile(pos_emb, [tf.shape(seq)[0], 1, 1])
        return self.add([token_emb, pos_emb])

    def compute_mask(self, seq, mask=None):
        # propagate mask from the embedding
        return self.token_embedding.compute_mask(seq)


class CausalSelfAttention(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__()
        self.mha = tf.keras.layers.MultiHeadAttention(**kwargs)
        self.add = tf.keras.layers.Add()
        self.layernorm = tf.keras.layers.LayerNormalization()

    def call(self, x, training=False):
        # x carries a Keras mask from SeqEmbedding (mask_zero=True)
        attn = self.mha(
            query=x,
            value=x,
            use_causal_mask=True  # look-ahead mask handled internally
        )
        x = self.add([x, attn])
        return self.layernorm(x)


class CrossAttention(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__()
        self.mha = tf.keras.layers.MultiHeadAttention(**kwargs)
        self.add = tf.keras.layers.Add()
        self.layernorm = tf.keras.layers.LayerNormalization()

    def call(self, x, y, training=False):
        # x = text sequence (masked), y = image features (no mask needed)
        attn, scores = self.mha(
            query=x,
            value=y,
            return_attention_scores=True
        )
        self.last_attention_scores = scores
        x = self.add([x, attn])
        return self.layernorm(x)


class FeedForward(tf.keras.layers.Layer):
    def __init__(self, units, dropout_rate=0.1):
        super().__init__()
        self.seq = tf.keras.Sequential([
            tf.keras.layers.Dense(units=2*units, activation='relu'),
            tf.keras.layers.Dense(units=units),
            tf.keras.layers.Dropout(rate=dropout_rate),
        ])
        self.layernorm = tf.keras.layers.LayerNormalization()

    def call(self, x, training=False):
        x = x + self.seq(x, training=training)
        return self.layernorm(x)


class DecoderLayer(tf.keras.layers.Layer):
    def __init__(self, units, num_heads=1, dropout_rate=0.1):
        super().__init__()
        self.self_attention = CausalSelfAttention(
            num_heads=num_heads,
            key_dim=units,
            dropout=dropout_rate
        )
        self.cross_attention = CrossAttention(
            num_heads=num_heads,
            key_dim=units,
            dropout=dropout_rate
        )
        self.ff = FeedForward(units=units, dropout_rate=dropout_rate)

    def call(self, inputs, training=False):
        in_seq, out_seq = inputs  # in_seq = image features, out_seq = text emb

        out_seq = self.self_attention(out_seq, training=training)
        out_seq = self.cross_attention(out_seq, in_seq, training=training)
        self.last_attention_scores = self.cross_attention.last_attention_scores
        out_seq = self.ff(out_seq, training=training)

        return out_seq


class TokenOutput(tf.keras.layers.Layer):
    def __init__(self, tokenizer, banned_tokens=('', '<unk>', '<start>'), **kwargs):
        super().__init__()
        self.tokenizer = tokenizer
        self.vocab_size = len(tokenizer.word_index) + 1  # +1 for padding=0
        self.dense = tf.keras.layers.Dense(
            units=self.vocab_size,
            **kwargs
        )
        self.banned_tokens = banned_tokens
        self.bias = None   # will be set by `adapt`

    def adapt(self, ds):
        """
        ds: tf.data.Dataset of integer token sequences, e.g. labels.
            Yields tensors of shape (batch, seq_len) or (seq_len,).
        Runs in eager mode.
        """
        counts = collections.Counter()
        vocab_dict = dict(self.tokenizer.word_index)  # word -> id
        vocab_size = self.vocab_size

        for tokens in ds:
            # flatten and count
            arr = tokens.numpy().astype('int32').flatten()
            counts.update(arr.tolist())

        counts_arr = np.zeros(shape=(vocab_size,), dtype=np.float32)
        if counts:
            idxs = np.array(list(counts.keys()), dtype=np.int32)
            vals = np.array(list(counts.values()), dtype=np.float32)
            # keep only valid indices
            mask = (idxs >= 0) & (idxs < vocab_size)
            idxs = idxs[mask]
            vals = vals[mask]
            counts_arr[idxs] = vals

        # Zero out banned tokens
        for tok in self.banned_tokens:
            if tok in vocab_dict:
                tid = vocab_dict[tok]
                if tid < vocab_size:
                    counts_arr[tid] = 0.0

        total = counts_arr.sum()
        if total == 0:
            # fallback: uniform prior
            p = np.ones_like(counts_arr) / len(counts_arr)
        else:
            p = counts_arr / total

        # avoid log(0) before we mask them
        p[counts_arr == 0] = 1.0
        log_p = np.log(p)
        log_p[counts_arr == 0] = -1e9  # impossible tokens

        self.bias = tf.constant(log_p, dtype=tf.float32)

    def call(self, x):
        x = self.dense(x)
        if self.bias is not None:
            x = x + self.bias
        return x


# def build_efficientnetb0_encoder(image_size=224):
#     base = tf.keras.applications.EfficientNetB0(
#         include_top=False,
#         weights='imagenet',
#         input_shape=(image_size, image_size, 3)
#     )
#     base.trainable = False  # optionally unfreeze later

#     inputs = tf.keras.Input(shape=(image_size, image_size, 3))
#     x = tf.keras.applications.efficientnet.preprocess_input(inputs)
#     x = base(x)  # (B, h, w, c)
#     # flatten spatial dims -> sequence
#     x = tf.reshape(x, (tf.shape(x)[0], -1, tf.shape(x)[-1]))
#     return tf.keras.Model(inputs, x, name="efficientnetb0_encoder")


class TransformerDecoder(tf.keras.Model):
    def __init__(
        self,
        tokenizer,
        units=256,
        num_layers=2,
        num_heads=2,
        dropout_rate=0.1,
        max_length=50,
        start_token='<start>',
        end_token='<end>',
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.units = units
        self.max_length = max_length

        # Special tokens (from Keras Tokenizer)
        self.start_token_str = start_token
        self.end_token_str = end_token
        self.start_id = tokenizer.word_index.get(start_token, None)
        self.end_id = tokenizer.word_index.get(end_token, None)

        if self.start_id is None or self.end_id is None:
            print("[WARNING] start/end tokens not found in tokenizer.word_index.")

        # Text embedding
        vocab_size = len(tokenizer.word_index) + 1
        self.seq_embedding = SeqEmbedding(
            vocab_size=vocab_size,
            max_length=max_length,
            depth=units
        )

        # Project image features to decoder dimension
        self.feature_dense = tf.keras.layers.Dense(units, activation='relu')
        self.feature_norm = tf.keras.layers.LayerNormalization(epsilon=1e-6)

        # Decoder stack
        self.decoder_layers = [
            DecoderLayer(units, num_heads=num_heads, dropout_rate=dropout_rate)
            for _ in range(num_layers)
        ]

        # Output layer with frequency bias (call adapt() before training)
        self.output_layer = TokenOutput(tokenizer)

    def call(self, inputs, training=False):
        """
        inputs: (image_features, txt)
          - image_features: (B, N, C) e.g. (B, 49, 1280)
          - txt:   (B, seq_len) integer token ids.
        """
        image_features, txt = inputs

        # Project features
        image_features = self.feature_dense(image_features)
        image_features = self.feature_norm(image_features)

        # Embed text (applies positional embedding & mask_zero=True)
        txt = self.seq_embedding(txt)

        # Decoder
        for dec_layer in self.decoder_layers:
            txt = dec_layer(inputs=(image_features, txt), training=training)

        # Output logits
        logits = self.output_layer(txt)
        return logits

    # ---------- Generation (greedy / sampling) ----------

    def simple_gen(self, image, temperature=0.0):
        """
        image: (1, N, C) - ALREADY EXTRACTED FEATURES.
        Returns: caption string.
        """
        if self.start_id is None:
            raise ValueError("start_token not found in tokenizer.word_index.")

        # Assume input 'image' is actually features (1, 49, 1280)
        image_features = image
        
        # Start sequence: [[start_id]]
        tokens = tf.convert_to_tensor([[self.start_id]], dtype=tf.int64)

        for _ in range(self.max_length):
            logits = self((image_features, tokens), training=False)  # (1, seq_len, vocab)
            logits = logits[:, -1, :]  # (1, vocab_size)

            if temperature == 0:
                next_token = tf.argmax(logits, axis=-1)[:, tf.newaxis]  # (1, 1)
            else:
                next_token = tf.random.categorical(logits / temperature, num_samples=1)

            tokens = tf.concat([tokens, next_token], axis=1)

            next_id = int(next_token.numpy()[0][0])
            if self.end_id is not None and next_id == self.end_id:
                break

        # Decode
        ids = tokens.numpy()[0].tolist()
        words = []
        for i in ids:
            if i == self.start_id:
                continue
            if self.end_id is not None and i == self.end_id:
                break
            w = self.tokenizer.index_word.get(i, '')
            if w:
                words.append(w)

        return " ".join(words)

    # ---------- Generation (beam search) ----------

    def beam_search_gen(self, image, beam_size=3):
        """
        image: (1, N, C) features. 
        Returns: caption string (best beam).
        """
        if self.start_id is None:
            raise ValueError("start_token not found in tokenizer.word_index.")

        # Assume image is features (1, 49, 1280)
        image_features = image

        initial = tf.convert_to_tensor([[self.start_id]], dtype=tf.int64)
        beams = [(0.0, initial, False)]  # (score, tokens, finished)

        for _ in range(self.max_length):
            new_beams = []
            for score, tokens, finished in beams:
                if finished:
                    new_beams.append((score, tokens, finished))
                    continue

                logits = self((image_features, tokens), training=False)  # (1, seq_len, vocab)
                logits = logits[:, -1, :]   # (1, vocab_size)
                log_probs = tf.nn.log_softmax(logits)  # (1, vocab_size)

                top_log_probs, top_ids = tf.math.top_k(log_probs, k=beam_size)

                for i in range(beam_size):
                    new_score = score + float(top_log_probs[0, i].numpy())
                    new_token_id = int(top_ids[0, i].numpy())
                    next_token = tf.constant([[new_token_id]], dtype=tf.int64)
                    new_tokens = tf.concat([tokens, next_token], axis=1)

                    is_finished = (self.end_id is not None and new_token_id == self.end_id)
                    new_beams.append((new_score, new_tokens, is_finished))

            # keep top beams
            new_beams.sort(key=lambda x: x[0], reverse=True)
            beams = new_beams[:beam_size]

            if all(b[2] for b in beams):
                break

        best_score, best_tokens, _ = beams[0]

        # Decode best beam
        ids = best_tokens.numpy()[0].tolist()
        words = []
        for i in ids:
            if i == self.start_id:
                continue
            if self.end_id is not None and i == self.end_id:
                break
            w = self.tokenizer.index_word.get(i, '')
            if w:
                words.append(w)

        return " ".join(words)

# Example instantiation (for debug only, train.py handles real one)
# from .utils import create_tokenizer
# tokenizer = create_tokenizer(["hello world"]) # Dummy
# model = TransformerDecoder(
#     tokenizer=tokenizer,
#     units=256,
#     num_layers=2,
#     num_heads=2,
#     dropout_rate=0.5,
#     max_length=50,
#     start_token='<start>',
#     end_token='<end>',
# )
