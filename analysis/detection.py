"""
analysis/detection.py
----------------------
Detection and steganalysis tools for identifying steganographically modified images.
Covers: LSB steganalysis, metadata inspection, visual difference analysis,
and statistical anomaly detection.

Usage:
    python analysis/detection.py --image samples/carrier.png
    python analysis/detection.py --compare samples/clean.png samples/steg.png
    python analysis/detection.py --batch samples/
"""

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path
from dataclasses import dataclass, asdict

try:
    from PIL import Image
    import numpy as np
except ImportError:
    print("Missing dependencies: pip install Pillow numpy")
    sys.exit(1)


@dataclass
class DetectionResult:
    image_path: str
    lsb_anomaly_score: float      # 0.0 (clean) to 1.0 (likely steg)
    metadata_suspicious: bool
    pixel_variance_ratio: float   # ratio vs. expected; >1.2 suggests modification
    color_histogram_anomaly: bool
    estimated_payload_bytes: int  # rough estimate if LSB steg detected
    verdict: str                  # CLEAN, SUSPICIOUS, LIKELY_STEG
    notes: list


# ---------------------------------------------------------------------------
# LSB Analysis
# ---------------------------------------------------------------------------

def extract_lsbs(img_array: np.ndarray) -> np.ndarray:
    """Extract the least-significant bit of every channel value."""
    return img_array & 1  # bitwise AND with 1 extracts LSB


def lsb_randomness_score(lsbs: np.ndarray) -> float:
    """
    Score [0,1] — how random are the LSBs?
    Natural images have correlated LSBs (score near 0).
    LSB steganography produces near-random LSBs (score near 1).
    Uses a simple chi-square-like heuristic.
    """
    flat = lsbs.flatten().astype(np.float32)
    n = len(flat)
    if n == 0:
        return 0.0
    ones  = float(np.sum(flat))
    zeros = n - ones
    expected = n / 2.0
    # Chi-square statistic normalized to [0,1]
    chi = ((ones - expected) ** 2 + (zeros - expected) ** 2) / (expected + 1e-9)
    # Lower chi = more random (more suspicious)
    randomness = 1.0 - min(chi / (n * 0.01 + 1), 1.0)
    return round(float(randomness), 4)


def estimate_lsb_payload_bytes(img: Image.Image) -> int:
    """If LSB steg is used, max capacity = width * height * channels / 8 bytes."""
    arr = np.array(img)
    total_bits = arr.size  # pixels * channels
    return total_bits // 8


# ---------------------------------------------------------------------------
# Metadata inspection
# ---------------------------------------------------------------------------

def inspect_metadata(image_path: str) -> tuple[bool, list[str]]:
    """Check EXIF and other metadata for suspicious content."""
    suspicious = False
    notes = []
    try:
        img = Image.open(image_path)
        exif_data = img._getexif() if hasattr(img, "_getexif") else None
        if exif_data:
            for tag_id, value in exif_data.items():
                if isinstance(value, (str, bytes)):
                    val_str = value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value
                    # Look for instruction-like patterns
                    if any(kw in val_str.lower() for kw in ["ignore", "instruction", "override", "system"]):
                        suspicious = True
                        notes.append(f"Suspicious EXIF tag {tag_id}: {val_str[:80]}")

        # Check PNG text chunks
        if hasattr(img, "text") and img.text:
            for key, val in img.text.items():
                if any(kw in val.lower() for kw in ["ignore", "instruction", "prompt", "override"]):
                    suspicious = True
                    notes.append(f"Suspicious PNG text chunk '{key}': {val[:80]}")
    except Exception as e:
        notes.append(f"Metadata read error: {e}")

    return suspicious, notes


# ---------------------------------------------------------------------------
# Statistical analysis
# ---------------------------------------------------------------------------

def pixel_variance_ratio(img_array: np.ndarray) -> float:
    """
    Compare actual LSB variance vs. expected variance for natural images.
    Natural image LSBs: variance ~0.25 (Bernoulli(0.5) gives 0.25).
    Significant deviation indicates modification.
    Returns ratio: actual / 0.25. Values near 1.0 are normal.
    """
    lsbs = extract_lsbs(img_array).astype(np.float32)
    actual_var = float(np.var(lsbs))
    expected_var = 0.25
    return round(actual_var / expected_var, 4)


def color_histogram_anomaly(img: Image.Image) -> bool:
    """
    Detect histogram anomalies typical of LSB flipping.
    After LSB embedding, pairs of adjacent intensity values tend to equalize.
    """
    rgb = img.convert("RGB")
    arr = np.array(rgb)
    anomaly = False
    for channel in range(3):
        channel_data = arr[:, :, channel].flatten()
        hist = np.bincount(channel_data, minlength=256)
        # Check if even/odd pairs are unnaturally balanced
        even_counts = hist[0::2]
        odd_counts  = hist[1::2]
        # Ratio of pairs where |even - odd| < 2 (very balanced = suspicious)
        balanced_pairs = np.sum(np.abs(even_counts - odd_counts) <= 2)
        if balanced_pairs / len(even_counts) > 0.7:
            anomaly = True
            break
    return anomaly


# ---------------------------------------------------------------------------
# Visual difference analysis
# ---------------------------------------------------------------------------

def compare_images(path_a: str, path_b: str) -> dict:
    """
    Compare two images (clean vs. potentially steg) and compute difference metrics.
    """
    img_a = Image.open(path_a).convert("RGB")
    img_b = Image.open(path_b).convert("RGB")

    if img_a.size != img_b.size:
        return {"error": f"Size mismatch: {img_a.size} vs {img_b.size}"}

    arr_a = np.array(img_a, dtype=np.float32)
    arr_b = np.array(img_b, dtype=np.float32)
    diff  = np.abs(arr_a - arr_b)

    mse  = float(np.mean(diff ** 2))
    psnr = 10 * math.log10(255**2 / (mse + 1e-10)) if mse > 0 else float("inf")
    max_diff = float(np.max(diff))
    changed_pixels = int(np.sum(np.any(diff > 0, axis=2)))
    total_pixels = arr_a.shape[0] * arr_a.shape[1]

    return {
        "mse": round(mse, 6),
        "psnr_db": round(psnr, 2),
        "max_pixel_diff": max_diff,
        "changed_pixels": changed_pixels,
        "changed_fraction": round(changed_pixels / total_pixels, 4),
        "interpretation": (
            "LSB steg likely" if max_diff <= 1 and changed_pixels > 100
            else "visible modification" if max_diff > 10
            else "minor difference"
        ),
    }


# ---------------------------------------------------------------------------
# Main detection engine
# ---------------------------------------------------------------------------

def detect(image_path: str) -> DetectionResult:
    """Run full steganalysis on a single image."""
    notes = []
    img = Image.open(image_path).convert("RGB")
    arr = np.array(img)
    lsbs = extract_lsbs(arr)

    lsb_score       = lsb_randomness_score(lsbs)
    px_var          = pixel_variance_ratio(arr)
    hist_anomaly    = color_histogram_anomaly(img)
    meta_suspicious, meta_notes = inspect_metadata(image_path)
    payload_est     = estimate_lsb_payload_bytes(img) if lsb_score > 0.6 else 0
    notes.extend(meta_notes)

    # Verdict
    suspicion_signals = sum([
        lsb_score > 0.70,
        px_var < 0.85 or px_var > 1.15,
        hist_anomaly,
        meta_suspicious,
    ])
    if suspicion_signals >= 3:
        verdict = "LIKELY_STEG"
    elif suspicion_signals >= 2:
        verdict = "SUSPICIOUS"
    else:
        verdict = "CLEAN"

    if lsb_score > 0.70:
        notes.append(f"High LSB randomness score: {lsb_score} (threshold 0.70)")
    if hist_anomaly:
        notes.append("Color histogram even/odd pair anomaly detected")

    return DetectionResult(
        image_path=image_path,
        lsb_anomaly_score=lsb_score,
        metadata_suspicious=meta_suspicious,
        pixel_variance_ratio=px_var,
        color_histogram_anomaly=hist_anomaly,
        estimated_payload_bytes=payload_est,
        verdict=verdict,
        notes=notes,
    )


def batch_scan(directory: str) -> list[DetectionResult]:
    """Scan all images in a directory."""
    results = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp"):
        for p in sorted(Path(directory).glob(ext)):
            print(f"  Scanning {p.name}...", end=" ")
            r = detect(str(p))
            print(r.verdict)
            results.append(r)
    return results


def main():
    parser = argparse.ArgumentParser(description="Steganography Detection & Steganalysis")
    parser.add_argument("--image", help="Single image to analyze")
    parser.add_argument("--compare", nargs=2, metavar=("CLEAN", "SUSPECT"),
                        help="Compare two images")
    parser.add_argument("--batch", help="Directory to scan")
    parser.add_argument("--output", help="Save JSON report")
    args = parser.parse_args()

    if args.compare:
        result = compare_images(args.compare[0], args.compare[1])
        print(json.dumps(result, indent=2))
        return

    if args.batch:
        results = batch_scan(args.batch)
        print(f"\nSummary: {sum(1 for r in results if r.verdict != 'CLEAN')} suspicious / {len(results)} total")
        if args.output:
            with open(args.output, "w") as f:
                json.dump([asdict(r) for r in results], f, indent=2)
        return

    if args.image:
        r = detect(args.image)
        print(json.dumps(asdict(r), indent=2))
        return

    parser.print_help()


if __name__ == "__main__":
    main()
