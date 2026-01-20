import marimo

__generated_with = "0.18.1"
app = marimo.App()


@app.cell
def _(mo):
    mo.md("""
    # Image Sonification App
    """)
    return


@app.cell
def _():
    import os
    import tensorflow as tf
    import torch
    from PIL import Image
    import numpy as np
    import marimo as mo

    # custom modules
    from src.captioning.model import VGG16_Encoder, Rnn_Local_Decoder
    from src.captioning.utils import load_image, get_feature_extractor, extract_features, load_tokenizer_from_file, create_tokenizer, load_captions
    from src.music.generator import load_music_model, generate_abc
    from src.config import CAPTIONS_PATH

    mo.output.replace(CAPTIONS_PATH)
    return (
        CAPTIONS_PATH,
        Rnn_Local_Decoder,
        VGG16_Encoder,
        create_tokenizer,
        extract_features,
        generate_abc,
        get_feature_extractor,
        load_captions,
        load_music_model,
        load_tokenizer_from_file,
        mo,
        os,
        tf,
    )


@app.cell
def _(
    CAPTIONS_PATH,
    create_tokenizer,
    load_captions,
    load_tokenizer_from_file,
    mo,
    os,
):
    # tokenizer
    tokenizer = None
    if os.path.exists('tokenizer.pkl'):
        tokenizer = load_tokenizer_from_file('tokenizer.pkl')
    elif os.path.exists(CAPTIONS_PATH):
        mo.output.replace(mo.md("Loading captions to build tokenizer..."))
        _, text_data = load_captions(CAPTIONS_PATH)
        tokenizer = create_tokenizer(text_data)
        # save_tokenizer(tokenizer)
        mo.output.append('Tokenizer saved...')
    else:
        mo.output.replace(mo.md("Warning: No tokenizer or captions found. Captioning will not work properly."))
    return (tokenizer,)


@app.cell
def _(Rnn_Local_Decoder, VGG16_Encoder, get_feature_extractor, tokenizer):
    # models
    embedding_dim = 256
    units = 512
    vocab_size = len(tokenizer.word_index) + 1 if tokenizer else 5001

    encoder = VGG16_Encoder(embedding_dim)
    decoder = Rnn_Local_Decoder(embedding_dim, units, vocab_size)

    # feature extractor
    feature_extractor = get_feature_extractor()

    # currently using random weights
    # encoder.load_weights('path/to/encoder_weights')
    # decoder.load_weights('path/to/decoder_weights')
    return decoder, feature_extractor


@app.cell
def _(load_music_model):
    # music model
    music_tokenizer, music_model = load_music_model()
    return music_model, music_tokenizer


@app.cell
def _(mo):
    image_upload = mo.ui.file(kind="button", label="Upload Image")
    image_upload
    return (image_upload,)


@app.cell
def _(
    decoder,
    extract_features,
    feature_extractor,
    generate_abc,
    image_upload,
    mo,
    music_model,
    music_tokenizer,
    os,
    tf,
    tokenizer,
):
    if image_upload.value:
        # Ssave temp file
        temp_path = "temp_image.jpg"
        with open(temp_path, "wb") as f:
            f.write(image_upload.contents())

        mo.output.append(mo.image(image_upload.contents()))

        # caption
        if tokenizer:
            # extract features
            features = extract_features(temp_path, feature_extractor)

            # caption loop
            hidden = decoder.reset_state(batch_size=1)
            dec_input = tf.expand_dims([tokenizer.word_index['<start>']], 0)
            result = []
            max_length = 50 # max length

            for i in range(max_length):
                predictions, hidden, _ = decoder(dec_input, features, hidden)
                predicted_id = tf.argmax(predictions[0]).numpy()

                if tokenizer.index_word.get(predicted_id) == '<end>':
                    break

                result.append(tokenizer.index_word.get(predicted_id, ''))
                dec_input = tf.expand_dims([predicted_id], 0)

            caption = ' '.join(result)
            mo.output.append(mo.md(f"**Generated Caption:** {caption}"))

            # music
            if caption:
                mo.output.append(mo.md("Generating Music..."))
                tunes = generate_abc(caption, music_tokenizer, music_model, num_tunes=1)
                abc_notation = tunes[0]

                mo.output.append(mo.md(f"**Generated ABC Notation:**\n```\n{abc_notation}\n```"))

        else:
             mo.output.append(mo.md("Tokenizer not available."))

        # cleanup
        if os.path.exists(temp_path):
            os.remove(temp_path)
    return


if __name__ == "__main__":
    app.run()
