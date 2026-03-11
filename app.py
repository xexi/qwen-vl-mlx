import threading
import time
import tempfile
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from starlette.requests import Request
from sse_starlette.sse import EventSourceResponse
import uvicorn
import asyncio
import json

from PIL import Image

app = FastAPI()
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
LANDSCAPE = (1920, 1080)
PORTRAIT = (1080, 1920)

# Config loaded from .env
config = {
    "image_dir": Path("."),
    "orientation": "landscape",
    "prompt": "Describe this image in short sentences. Focus on the character's actions.",
    "max_tokens": 512,
    "port": 8080,
    "model_id": "mlx-community/Qwen3-VL-8B-Instruct-4bit",
}

# Processing state
state = {
    "status": "idle",  # idle, loading_model, processing, done
    "current_file": "",
    "processed": 0,
    "total": 0,
    "results": {},  # filename -> text result
}
state_lock = threading.Lock()


def load_env():
    import os

    # Load from .env file first
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key, val = key.strip(), val.strip()
            if key == "IMAGE_DIR":
                config["image_dir"] = Path(val).resolve()
            elif key == "ORIENTATION":
                config["orientation"] = val
            elif key == "PROMPT":
                config["prompt"] = val
            elif key == "MAX_TOKENS":
                config["max_tokens"] = int(val)
            elif key == "PORT":
                config["port"] = int(val)
            elif key == "MODEL_ID":
                config["model_id"] = val

    # OS environment variables override .env
    if os.getenv("IMAGE_DIR"):
        config["image_dir"] = Path(os.environ["IMAGE_DIR"]).resolve()
    if os.getenv("ORIENTATION"):
        config["orientation"] = os.environ["ORIENTATION"]
    if os.getenv("PROMPT"):
        config["prompt"] = os.environ["PROMPT"]
    if os.getenv("MAX_TOKENS"):
        config["max_tokens"] = int(os.environ["MAX_TOKENS"])
    if os.getenv("PORT"):
        config["port"] = int(os.environ["PORT"])
    if os.getenv("MODEL_ID"):
        config["model_id"] = os.environ["MODEL_ID"]


def get_sorted_image_files() -> list[Path]:
    return sorted(
        [
            f for f in config["image_dir"].iterdir()
            if f.suffix.lower() in SUPPORTED_EXTS and not f.name.startswith(".")
        ],
        key=lambda f: f.name,
    )


def get_sorted_images() -> list[dict]:
    files = get_sorted_image_files()
    result = []
    for f in files:
        img = Image.open(f)
        txt_path = f.with_suffix(".txt")
        text = txt_path.read_text() if txt_path.exists() else None
        with state_lock:
            status = "done" if text else ("processing" if state["current_file"] == f.name else "pending")
        result.append({
            "name": f.name,
            "size": f"{img.size[0]}x{img.size[1]}",
            "text": text,
            "status": status,
        })
        img.close()
    return result


def resize_for_inference(image_path: Path, orientation: str) -> str:
    target = LANDSCAPE if orientation == "landscape" else PORTRAIT
    img = Image.open(image_path).convert("RGB")
    img.thumbnail(target, Image.LANCZOS)
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False, dir=tempfile.gettempdir())
    img.save(tmp.name, "JPEG", quality=95)
    return tmp.name


def process_images():
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    model_id = config["model_id"]

    with state_lock:
        state["status"] = "loading_model"

    print(f"Loading model: {model_id}")
    model, processor = load(model_id)
    model_config = load_config(model_id)

    files = get_sorted_image_files()

    # Skip already processed files
    files = [f for f in files if not f.with_suffix(".txt").exists()]

    with state_lock:
        state["total"] = len(files)
        state["processed"] = 0
        state["status"] = "processing"

    for i, f in enumerate(files):
        with state_lock:
            state["current_file"] = f.name

        print(f"[{i + 1}/{len(files)}] Processing: {f.name}")

        resized_path = resize_for_inference(f, config["orientation"])
        chat_prompt = apply_chat_template(processor, model_config, config["prompt"], num_images=1)

        t0 = time.time()
        output = generate(
            model, processor, chat_prompt,
            image=resized_path,
            max_tokens=config["max_tokens"],
            temperature=0.0,
            verbose=False,
        )
        elapsed = time.time() - t0
        text = output.text if hasattr(output, "text") else str(output)

        # Save text result
        txt_path = f.with_suffix(".txt")
        txt_path.write_text(text)

        # Clean up temp file
        Path(resized_path).unlink(missing_ok=True)

        with state_lock:
            state["processed"] = i + 1
            state["results"][f.name] = text

        print(f"  Done in {elapsed:.1f}s → {txt_path.name}")

    with state_lock:
        state["status"] = "done"
        state["current_file"] = ""

    print("All images processed.")


@app.get("/", response_class=HTMLResponse)
async def gallery(request: Request):
    images = get_sorted_images()
    with state_lock:
        s = dict(state)
    return templates.TemplateResponse(
        request, "gallery.html", {"images": images, "folder": str(config["image_dir"]), "state": s}
    )


@app.get("/images/{filename}")
async def serve_image(filename: str):
    path = config["image_dir"] / filename
    if not path.exists() or path.suffix.lower() not in SUPPORTED_EXTS:
        return HTMLResponse("Not found", status_code=404)
    return FileResponse(path)


@app.get("/api/status")
async def api_status():
    with state_lock:
        return dict(state)


@app.get("/api/stream")
async def stream_status():
    async def event_generator():
        last_sent = ""
        while True:
            with state_lock:
                data = json.dumps(state)
            if data != last_sent:
                yield {"data": data}
                last_sent = data
            if state["status"] == "done":
                yield {"data": data}
                break
            await asyncio.sleep(0.5)

    return EventSourceResponse(event_generator())


def main():
    load_env()

    # CLI args override .env
    import argparse
    parser = argparse.ArgumentParser(description="Qwen3-VL Gallery + Auto Inference")
    parser.add_argument("folder", nargs="?", default=None, help="Folder with images (overrides .env)")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--orientation", type=str, choices=["landscape", "portrait"], default=None)
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    args = parser.parse_args()

    if args.folder:
        config["image_dir"] = Path(args.folder).resolve()
    if args.port:
        config["port"] = args.port
    if args.orientation:
        config["orientation"] = args.orientation
    if args.prompt:
        config["prompt"] = args.prompt
    if args.max_tokens:
        config["max_tokens"] = args.max_tokens

    if not config["image_dir"].is_dir():
        print(f"Error: {config['image_dir']} is not a directory")
        return

    # Start processing in background thread
    thread = threading.Thread(target=process_images, daemon=True)
    thread.start()

    print(f"Serving gallery: {config['image_dir']}")
    print(f"Open: http://localhost:{config['port']}")
    uvicorn.run(app, host="0.0.0.0", port=config["port"])


if __name__ == "__main__":
    main()
