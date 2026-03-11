import argparse
import tempfile
from pathlib import Path
from PIL import Image
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config

MODEL_ID = "mlx-community/Qwen3-VL-8B-Instruct-4bit"

LANDSCAPE = (1920, 1080)
PORTRAIT = (1080, 1920)


def resize_image(image_path: str, orientation: str) -> str:
    """Resize image to 1080p keeping aspect ratio. Returns path to resized image."""
    target = LANDSCAPE if orientation == "landscape" else PORTRAIT
    img = Image.open(image_path).convert("RGB")
    original_size = img.size
    img.thumbnail(target, Image.LANCZOS)
    print(f"Resized: {original_size} → {img.size}")

    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    img.save(tmp.name, "JPEG", quality=95)
    return tmp.name


def main():
    parser = argparse.ArgumentParser(description="Qwen3-VL-8B MLX Inference")
    parser.add_argument("--image", type=str, required=True, help="Path or URL to image")
    parser.add_argument("--prompt", type=str, default="Describe this image.", help="Text prompt")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    parser.add_argument(
        "--resize",
        type=str,
        choices=["landscape", "portrait"],
        default=None,
        help="Resize to 1080p in landscape (1920x1080) or portrait (1080x1920)",
    )
    args = parser.parse_args()

    image_path = args.image
    if args.resize:
        image_path = resize_image(args.image, args.resize)

    print(f"Loading model: {MODEL_ID}")
    model, processor = load(MODEL_ID)
    config = load_config(MODEL_ID)

    prompt = apply_chat_template(processor, config, args.prompt, num_images=1)

    print("Generating...")
    output = generate(
        model,
        processor,
        prompt,
        image=image_path,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        verbose=False,
    )
    text = output.text if hasattr(output, "text") else str(output)
    print(text)


if __name__ == "__main__":
    main()
