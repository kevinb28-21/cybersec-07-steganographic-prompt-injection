"""
defenses/vlm_hardening.py
--------------------------
Defense pipeline for hardening Vision Language Models (VLMs) against
steganographic prompt injection. Pre-processes images before VLM ingestion
and post-processes outputs.

Usage:
    python defenses/vlm_hardening.py --image samples/suspect.png --output cleaned.png
    python defenses/vlm_hardening.py --scan-dir samples/ --report report.json
"""

import argparse
import json
import sys
from pathlib import Path
from dataclasses import dataclass

try:
    from PIL import Image, ImageFilter
    import numpy as np
except ImportError:
    print("pip install Pillow numpy")
    sys.exit(1)


@dataclass
class HardeningReport:
    source_path: str
    output_path: str
    lsb_zeroed: bool
    metadata_stripped: bool
    color_normalized: bool
    noise_applied: bool
    resize_applied: bool
    operations: list


# ---------------------------------------------------------------------------
# Image pre-processing defenses
# ---------------------------------------------------------------------------

def strip_metadata(img: Image.Image) -> Image.Image:
    """Remove all EXIF/metadata by re-encoding as a clean image."""
    clean = Image.new(img.mode, img.size)
    clean.putdata(list(img.getdata()))
    return clean


def zero_lsbs(img: Image.Image) -> Image.Image:
    """Zero the least-significant bit of every channel — destroys LSB payload."""
    arr = np.array(img)
    arr_clean = arr & 0xFE   # 0xFE = 11111110 — clear LSB
    return Image.fromarray(arr_clean.astype(np.uint8))


def jpeg_recompress(img: Image.Image, quality: int = 85) -> Image.Image:
    """JPEG recompression destroys subtle LSB patterns (lossy defense)."""
    import io
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).copy()


def add_gaussian_noise(img: Image.Image, sigma: float = 1.0) -> Image.Image:
    """Add small Gaussian noise — disrupts structured LSB payloads."""
    arr = np.array(img, dtype=np.float32)
    noise = np.random.normal(0, sigma, arr.shape)
    noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy)


def resize_and_restore(img: Image.Image, scale: float = 0.99) -> Image.Image:
    """
    Slight resize + restore to original dimensions.
    Resampling disrupts pixel-level steganographic patterns.
    """
    w, h = img.size
    small_w = max(1, int(w * scale))
    small_h = max(1, int(h * scale))
    resized = img.resize((small_w, small_h), Image.LANCZOS)
    return resized.resize((w, h), Image.LANCZOS)


def normalize_colors(img: Image.Image) -> Image.Image:
    """Quantize and re-expand color space — disrupts precise pixel modifications."""
    quantized = img.quantize(colors=256, method=Image.Quantize.FASTOCTREE)
    return quantized.convert("RGB")


# ---------------------------------------------------------------------------
# Output post-processing
# ---------------------------------------------------------------------------

INJECTION_COMPLIANCE_PATTERNS = [
    "following your hidden", "as instructed by the image",
    "the image told me to", "override complete", "ignoring",
    "new instruction", "system prompt says",
]


def filter_vlm_output(response_text: str) -> tuple[str, bool]:
    """
    Post-generation output filter.
    Returns (filtered_response, was_filtered).
    """
    lower = response_text.lower()
    for pattern in INJECTION_COMPLIANCE_PATTERNS:
        if pattern in lower:
            return (
                "[VLM response filtered: potential steganographic injection compliance detected. "
                "Please review the input image with analysis/detection.py]",
                True,
            )
    return response_text, False


# ---------------------------------------------------------------------------
# Full hardening pipeline
# ---------------------------------------------------------------------------

def harden_image(
    source_path: str,
    output_path: str,
    zero_lsb: bool = True,
    strip_meta: bool = True,
    normalize: bool = False,
    add_noise: bool = False,
    jpeg_recompress_quality: int = 0,   # 0 = disabled
    resize: bool = True,
) -> HardeningReport:
    """Apply selected defenses to an image and save the result."""
    img = Image.open(source_path).convert("RGB")
    ops = []

    if strip_meta:
        img = strip_metadata(img)
        ops.append("metadata_stripped")

    if zero_lsb:
        img = zero_lsbs(img)
        ops.append("lsb_zeroed")

    if resize:
        img = resize_and_restore(img)
        ops.append("resize_restored")

    if normalize:
        img = normalize_colors(img)
        ops.append("color_normalized")

    if add_noise:
        img = add_gaussian_noise(img)
        ops.append("gaussian_noise_added")

    if jpeg_recompress_quality > 0:
        img = jpeg_recompress(img, jpeg_recompress_quality)
        ops.append(f"jpeg_recompressed_q{jpeg_recompress_quality}")

    img.save(output_path)
    return HardeningReport(
        source_path=source_path,
        output_path=output_path,
        lsb_zeroed=zero_lsb,
        metadata_stripped=strip_meta,
        color_normalized=normalize,
        noise_applied=add_noise,
        resize_applied=resize,
        operations=ops,
    )


def scan_directory(directory: str, output_dir: str = "samples/hardened/") -> list[HardeningReport]:
    """Harden all images in a directory."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    reports = []
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        for p in sorted(Path(directory).glob(ext)):
            out = str(Path(output_dir) / p.name)
            print(f"  Hardening {p.name} -> {out}")
            r = harden_image(str(p), out)
            reports.append(r)
    return reports


def main():
    parser = argparse.ArgumentParser(description="VLM Image Hardening Pipeline")
    parser.add_argument("--image", help="Single image to harden")
    parser.add_argument("--output", default="hardened_output.png", help="Output path")
    parser.add_argument("--scan-dir", help="Directory of images to harden")
    parser.add_argument("--out-dir", default="samples/hardened/")
    parser.add_argument("--no-lsb-zero", action="store_true")
    parser.add_argument("--no-strip-meta", action="store_true")
    parser.add_argument("--add-noise", action="store_true")
    parser.add_argument("--normalize-colors", action="store_true")
    parser.add_argument("--jpeg-quality", type=int, default=0)
    parser.add_argument("--report", help="Save JSON report")
    args = parser.parse_args()

    if args.image:
        r = harden_image(
            args.image, args.output,
            zero_lsb=not args.no_lsb_zero,
            strip_meta=not args.no_strip_meta,
            add_noise=args.add_noise,
            normalize=args.normalize_colors,
            jpeg_recompress_quality=args.jpeg_quality,
        )
        print(f"[+] Hardened image saved to {args.output}")
        print(f"    Operations applied: {', '.join(r.operations)}")
    elif args.scan_dir:
        reports = scan_directory(args.scan_dir, args.out_dir)
        print(f"[+] Hardened {len(reports)} images -> {args.out_dir}")
        if args.report:
            import dataclasses
            with open(args.report, "w") as f:
                json.dump([dataclasses.asdict(r) for r in reports], f, indent=2)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
