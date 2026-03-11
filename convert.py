import argparse
from pathlib import Path
from PIL import Image

LANDSCAPE = (1920, 1080)
PORTRAIT = (1080, 1920)
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def resize_fit(img: Image.Image, target: tuple[int, int]) -> Image.Image:
    """Resize image to fit within target dimensions, keeping aspect ratio. No cropping."""
    img.thumbnail(target, Image.LANCZOS)
    return img


def convert_folder(input_dir: Path, output_dir: Path, orientation: str):
    target = LANDSCAPE if orientation == "landscape" else PORTRAIT
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(
        [f for f in input_dir.iterdir() if f.suffix.lower() in SUPPORTED_EXTS],
        key=lambda f: f.name,
    )

    if not files:
        print(f"No images found in {input_dir}")
        return

    print(f"Converting {len(files)} images → {orientation} {target[0]}x{target[1]}")

    for f in files:
        img = Image.open(f).convert("RGB")
        original_size = img.size
        img = resize_fit(img, target)
        out_path = output_dir / f"{f.stem}.jpg"
        img.save(out_path, "JPEG", quality=95)
        print(f"  {f.name} {original_size} → {img.size} → {out_path.name}")

    print(f"Done. Output: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Batch resize images for Qwen3-VL")
    parser.add_argument("input", type=str, help="Input folder with images")
    parser.add_argument("-o", "--output", type=str, default=None, help="Output folder (default: input_converted)")
    parser.add_argument(
        "--orientation",
        type=str,
        choices=["landscape", "portrait"],
        default="landscape",
        help="Target orientation (default: landscape)",
    )
    args = parser.parse_args()

    input_dir = Path(args.input)
    if not input_dir.is_dir():
        print(f"Error: {input_dir} is not a directory")
        return

    output_dir = Path(args.output) if args.output else input_dir.parent / f"{input_dir.name}_converted"
    convert_folder(input_dir, output_dir, args.orientation)


if __name__ == "__main__":
    main()
