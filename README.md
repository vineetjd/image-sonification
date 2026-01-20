# Image Sonification Project

This project generates music from images using a two-stage process:
1.  **Image Captioning:** An Encoder-Decoder model (**EfficientNetB0 + Transformer Decoder**) generates a textual description of the image.
2.  **Music Generation:** A Transformer-based model (`sander-wood/text-to-music`) converts the caption into ABC musical notation.

## Prerequisites

*   Python 3.12
*   [uv](https://github.com/astral-sh/uv) (for dependency management)
*   **GPU Support (Optional but Recommended):** See [GPU_SETUP.md](GPU_SETUP.md) for running on Windows/WSL2 with NVIDIA GPUs.

## Installation

1.  Clone the repository (if applicable).
2.  Navigate to the `project` directory:
    ```bash
    cd project
    ```
3.  Install dependencies:
    ```bash
    uv sync
    ```

## Usage

### Running the App

This project uses [marimo](https://marimo.io/) for the interactive application.

To run the app:
```bash
uv run marimo edit app.py
```
This will open the app in your browser.

### Data Setup

The image captioning model requires the Flickr8k dataset.
1.  Place the `Flickr8k_Dataset` folder and `Flickr8k.token.txt` in a `data` directory (or configure `DATA_DIR` in `src/config.py`).
2.  The app will attempt to build a tokenizer from the captions file if `tokenizer.pkl` is not found.

### Models

*   **Image Captioning:** A **Transformer Decoder** model with **EfficientNetB0** for image feature extraction.
    *   **Architecture:** Decoupled Transformer architecture. Images are processed by EfficientNetB0 to extract features (7x7x1280), which are then projected and fed into a Multi-Head Attention based Transformer Decoder.
    *   **Training:** Uses a Custom Learning Rate Schedule with Warmup, Masked Sparse Categorical Crossentropy loss, and smart bias initialization.
    > **Checkpoint Setup:** The model uses TensorFlow Checkpoints.
    > *   Pre-trained checkpoints should be placed in `project/checkpoints/train_transformer/`.
    > *   The app automatically loads the latest checkpoint found in that directory.
*   **Music Generation:** Uses the pre-trained `sander-wood/text-to-music` model from Hugging Face. It will be downloaded automatically.

## Project Structure

*   `app.py`: Main marimo application.
*   `src/`: Source code modules.
    *   `captioning/`: Image captioning logic (Model, Utils).
    *   `music/`: Music generation logic.
    *   `config.py`: Configuration settings.
*   `scripts/`: Utility scripts for debugging and data validation.
*   `pyproject.toml`: Dependency definitions.
