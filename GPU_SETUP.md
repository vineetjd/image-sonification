# GPU Training Setup Guide (WSL2)

Running TensorFlow with GPU support on Windows requires **WSL2 (Windows Subsystem for Linux)**. Native Windows GPU support was dropped after TensorFlow 2.10.

## 1. Prepare WSL2 Environment

Open your Ubuntu/WSL2 terminal and run the following commands to ensure your environment is ready.

### Install Python and UV
```bash
# Update system
sudo apt update && sudo apt upgrade -y

# Install Python 3.12 (if not present)
sudo apt install python3.12 python3.12-venv python3-pip -y

# Install uv (Dependency Manager)
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.cargo/env
```

### Verify NVIDIA Drivers
You do **NOT** need to install NVIDIA drivers inside WSL2. The drivers installed on Windows are automatically passed through.
Verify they are working:
```bash
nvidia-smi
```
*If you see your GPU listed, you are good to go.*

## 2. Move Project to WSL2 Filesystem
**Crucial:** Do not run the project from `/mnt/c/Users/...` (the Windows mount). It is extremely slow due to file system overhead. Move or clone the project into your Linux home directory.

```bash
# Create a directory in your home folder
mkdir -p ~/projects
cd ~/projects

# Option A: Clone from Git (Recommended)
git clone <your-repo-url>
cd <repo-name>

# Option B: Copy from Windows
# cp -r /mnt/c/Users/<your-username>/path/to/project .
# cd project
```

## 3. Set Up Dependencies
Set up the environment using `uv`.

```bash
# Sync dependencies
uv sync
```

## 4. Verify GPU Access
Run a quick test to ensure TensorFlow sees your GPU.

```bash
uv run python -c "import tensorflow as tf; print('Num GPUs Available: ', len(tf.config.list_physical_devices('GPU')))"
```
*Expected Output:* `Num GPUs Available: 1`

## 5. Run Training
Now you can run the training script.

```bash
uv run python -m src.captioning.train
```

## Troubleshooting
*   **"libcuda.so.1: cannot open shared object file":** This usually means the NVIDIA Container Toolkit is missing or drivers are outdated on Windows. Ensure your Windows NVIDIA drivers are up to date.
*   **OOM (Out of Memory):** If you run out of GPU memory, reduce `BATCH_SIZE` in `src/captioning/train.py` or your config file.
