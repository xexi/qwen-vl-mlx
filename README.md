# Qwen3-VL MLX

Run [Qwen3-VL-8B-Instruct](https://huggingface.co/mlx-community/Qwen3-VL-8B-Instruct-4bit) locally on Apple Silicon using [MLX](https://github.com/ml-explore/mlx).

Includes a web gallery that automatically processes images and displays results in real-time.

## Requirements

- Apple Silicon Mac (M1/M2/M3/M4)
- 16GB+ unified memory recommended
- Python 3.11+

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

Copy and edit `.env`:

```env
IMAGE_DIR=./img_converted
ORIENTATION=landscape
PROMPT=Describe this image in short sentences. Focus on the character's actions.
MAX_TOKENS=512
PORT=8080
MODEL_ID=mlx-community/Qwen3-VL-8B-Instruct-4bit
```

Settings priority: CLI args > OS env vars > `.env` file > defaults

## Usage

### Web Gallery (recommended)

Automatically processes all images and shows progress + results in a live web UI.

```bash
# Using .env settings
python app.py

# Or with CLI args
python app.py /path/to/images --orientation landscape
```

Open `http://localhost:8080` to view the gallery.

- Images are processed in filename order
- Results are saved as `.txt` files next to each image
- Already processed images (with existing `.txt`) are skipped
- Live progress bar and per-image status updates via SSE

### Batch Convert Images

Resize images to 1080p while keeping aspect ratio (no cropping).

```bash
# Landscape (1920x1080)
python convert.py /path/to/images --orientation landscape

# Portrait (1080x1920)
python convert.py /path/to/images --orientation portrait

# Custom output folder
python convert.py /path/to/images -o /path/to/output
```

### Single Image Inference

```bash
python run.py --image photo.jpg --prompt "Describe this image."

# With auto-resize
python run.py --image photo.jpg --resize landscape
```

## Project Structure

```
.env                 # Configuration
app.py               # Web gallery + auto inference
convert.py           # Batch image resizer
run.py               # Single image inference
templates/
  gallery.html       # Gallery web UI
```
