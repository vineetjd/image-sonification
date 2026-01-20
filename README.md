# Image Sonification Project

This project generates music from images using a two-stage process:
1.  **Image Captioning:** An Encoder-Decoder model (VGG16 + GRU with Attention) generates a textual description of the image.
2.  **Music Generation:** A Transformer-based model (`sander-wood/text-to-music`) converts the caption into ABC musical notation.

## Prerequisites

*   Python 3.12
*   [uv](https://github.com/astral-sh/uv) (for dependency management)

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

*   **Image Captioning:** The model architecture is defined in `src/captioning/model.py`. **Note:** The model requires pre-trained weights to produce meaningful captions. Currently, it is instantiated with random weights for demonstration purposes.
*   **Music Generation:** Uses the pre-trained `sander-wood/text-to-music` model from Hugging Face. It will be downloaded automatically.

## Project Structure

*   `app.py`: Main marimo application.
*   `src/`: Source code modules.
    *   `captioning/`: Image captioning logic (Model, Utils).
    *   `music/`: Music generation logic.
    *   `config.py`: Configuration settings.
*   `pyproject.toml`: Dependency definitions.
