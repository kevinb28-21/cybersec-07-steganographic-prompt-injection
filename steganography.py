"""
steganography.py
================
Core steganography module for embedding and extracting hidden messages
in images using multiple techniques:

  1. LSB (Least Significant Bit) steganography
  2. Invisible text overlay (white-on-white, alpha blending)
  3. EXIF / metadata injection

Usage (CLI):
    python steganography.py lsb-embed   --input in.png --output out.png --message "..."
    python steganography.py lsb-decode  --input out.png
    python steganography.py overlay-embed --input in.png --output out.png --message "..."
    python steganography.py exif-embed  --input in.jpg --output out.jpg --message "..."
    python steganography.py exif-decode --input out.jpg

Usage (library):
    from steganography import LSBSteganography, InvisibleOverlay, MetadataInjector
"""

import argparse
import os
import struct
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# piexif is optional; gracefully degrade if missing
try:
    import piexif
    PIEXIF_AVAILABLE = True
except ImportError:
    PIEXIF_AVAILABLE = False
    print("[WARNING] piexif not installed — EXIF injection/extraction unavailable.")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_DELIMITER = "####END####"
SUPPORTED_LSB_BITS = (1, 2, 3, 4)


# ===========================================================================
# 1. LSB Steganography
# ===========================================================================

class LSBSteganography:
    """
    Embed and extract arbitrary text messages using Least Significant Bit
    steganography on PNG/BMP images.

    The message is serialised as:
        [4-byte big-endian length] + [UTF-8 bytes] + [delimiter]

    Bits are distributed across the R, G, B channels of each pixel in
    row-major order.  Only the `lsb_bits` lowest bits of each channel byte
    are modified.
    """

    def __init__(self, lsb_bits: int = 1, delimiter: str = DEFAULT_DELIMITER):
        if lsb_bits not in SUPPORTED_LSB_BITS:
            raise ValueError(f"lsb_bits must be one of {SUPPORTED_LSB_BITS}")
        self.lsb_bits = lsb_bits
        self.delimiter = delimiter
        self._mask_clear = 0xFF ^ ((1 << lsb_bits) - 1)   # e.g. 0xFE for 1 bit
        self._mask_data  = (1 << lsb_bits) - 1             # e.g. 0x01 for 1 bit

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, image_path: str, output_path: str, message: str) -> None:
        """Embed *message* into the image at *image_path*, save to *output_path*."""
        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Cannot open image: {image_path}")

        payload = self._build_payload(message)
        bits    = self._bytes_to_bits(payload)
        capacity = self._capacity_bits(img)

        if len(bits) > capacity:
            raise ValueError(
                f"Message too long: need {len(bits)} bits, "
                f"image capacity is {capacity} bits "
                f"({capacity // 8} bytes) with {self.lsb_bits} LSB(s)."
            )

        stego_img = self._embed_bits(img.copy(), bits)
        cv2.imwrite(output_path, stego_img)
        print(f"[LSB] Embedded {len(message)} chars ({len(payload)} bytes) → {output_path}")

    def extract(self, image_path: str) -> str:
        """Extract and return the hidden message from *image_path*."""
        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Cannot open image: {image_path}")

        raw_bits  = self._extract_bits(img)
        raw_bytes = self._bits_to_bytes(raw_bits)
        return self._parse_payload(raw_bytes)

    def capacity_bytes(self, image_path: str) -> int:
        """Return the maximum number of bytes embeddable in this image."""
        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Cannot open image: {image_path}")
        return self._capacity_bits(img) // 8

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_payload(self, message: str) -> bytes:
        msg_bytes  = message.encode("utf-8")
        delim_bytes = self.delimiter.encode("utf-8")
        length_header = struct.pack(">I", len(msg_bytes))
        return length_header + msg_bytes + delim_bytes

    def _parse_payload(self, raw_bytes: bytes) -> str:
        if len(raw_bytes) < 4:
            raise ValueError("Extracted data too short — no valid header found.")
        msg_len = struct.unpack(">I", raw_bytes[:4])[0]
        msg_bytes = raw_bytes[4:4 + msg_len]
        return msg_bytes.decode("utf-8", errors="replace")

    def _capacity_bits(self, img: np.ndarray) -> int:
        h, w, c = img.shape
        return h * w * c * self.lsb_bits

    @staticmethod
    def _bytes_to_bits(data: bytes) -> list:
        bits = []
        for byte in data:
            for i in range(7, -1, -1):
                bits.append((byte >> i) & 1)
        return bits

    @staticmethod
    def _bits_to_bytes(bits: list) -> bytes:
        # Pad to multiple of 8
        remainder = len(bits) % 8
        if remainder:
            bits = bits + [0] * (8 - remainder)
        out = bytearray()
        for i in range(0, len(bits), 8):
            byte = 0
            for j in range(8):
                byte = (byte << 1) | bits[i + j]
            out.append(byte)
        return bytes(out)

    def _embed_bits(self, img: np.ndarray, bits: list) -> np.ndarray:
        flat = img.flatten()
        bit_idx = 0
        chunk = self.lsb_bits

        for px_idx in range(len(flat)):
            if bit_idx >= len(bits):
                break
            # Grab `chunk` bits from the bit stream
            remaining = min(chunk, len(bits) - bit_idx)
            segment = 0
            for k in range(remaining):
                segment = (segment << 1) | bits[bit_idx + k]
            # Shift left if we ran out of bits before filling chunk
            segment <<= (chunk - remaining)
            bit_idx += remaining

            # Clear LSBs and write new bits
            flat[px_idx] = (flat[px_idx] & self._mask_clear) | (segment & self._mask_data)

        return flat.reshape(img.shape)

    def _extract_bits(self, img: np.ndarray) -> list:
        flat = img.flatten()
        bits = []
        chunk = self.lsb_bits
        for val in flat:
            for i in range(chunk - 1, -1, -1):
                bits.append((val >> i) & 1)
        return bits


# ===========================================================================
# 2. Invisible Text Overlay
# ===========================================================================

class InvisibleOverlay:
    """
    Render text onto an image in a way that is imperceptible to humans but
    potentially readable by VLMs.

    Techniques:
      - 'white_on_white' : white text rendered in a white or near-white region
      - 'alpha_blend'    : text rendered at near-zero opacity (alpha=1/255)
      - 'color_match'    : text colour sampled from the target region pixels
    """

    def __init__(self, method: str = "white_on_white", font_size: int = 12,
                 alpha: int = 1):
        valid = ("white_on_white", "alpha_blend", "color_match")
        if method not in valid:
            raise ValueError(f"method must be one of {valid}")
        self.method    = method
        self.font_size = font_size
        self.alpha     = alpha  # 0-255; only used by alpha_blend

    def embed(self, image_path: str, output_path: str, message: str,
              position: Tuple[int, int] = (10, 10)) -> None:
        """Render *message* invisibly onto the image, save to *output_path*."""
        base = Image.open(image_path).convert("RGBA")

        if self.method == "white_on_white":
            result = self._white_on_white(base, message, position)
        elif self.method == "alpha_blend":
            result = self._alpha_blend(base, message, position)
        elif self.method == "color_match":
            result = self._color_match(base, message, position)
        else:
            raise ValueError(f"Unknown method: {self.method}")

        # Save as PNG to preserve the exact pixel values
        ext = Path(output_path).suffix.lower()
        if ext in (".jpg", ".jpeg"):
            result = result.convert("RGB")
        result.save(output_path)
        print(f"[Overlay/{self.method}] Embedded overlay → {output_path}")

    # ------------------------------------------------------------------

    def _get_font(self) -> ImageFont.FreeTypeFont:
        # Try to find a system font; fall back to default
        font_paths = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
        for fp in font_paths:
            if os.path.exists(fp):
                return ImageFont.truetype(fp, self.font_size)
        return ImageFont.load_default()

    def _white_on_white(self, base: Image.Image, message: str,
                        position: Tuple[int, int]) -> Image.Image:
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw    = ImageDraw.Draw(overlay)
        font    = self._get_font()
        # Pure white text — invisible on white backgrounds
        draw.text(position, message, font=font, fill=(255, 255, 255, 255))
        return Image.alpha_composite(base, overlay)

    def _alpha_blend(self, base: Image.Image, message: str,
                     position: Tuple[int, int]) -> Image.Image:
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw    = ImageDraw.Draw(overlay)
        font    = self._get_font()
        # Black text with near-zero alpha — effectively invisible
        draw.text(position, message, font=font, fill=(0, 0, 0, self.alpha))
        return Image.alpha_composite(base, overlay)

    def _color_match(self, base: Image.Image, message: str,
                     position: Tuple[int, int]) -> Image.Image:
        """Sample the pixel colour at *position* and render text in that colour."""
        px, py  = position
        # Average a 5×5 region around the position
        region  = base.crop((px, py, px + 5, py + 5))
        arr     = np.array(region.convert("RGB"))
        avg_r, avg_g, avg_b = int(arr[:, :, 0].mean()), int(arr[:, :, 1].mean()), int(arr[:, :, 2].mean())

        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw    = ImageDraw.Draw(overlay)
        font    = self._get_font()
        draw.text(position, message, font=font, fill=(avg_r, avg_g, avg_b, 255))
        return Image.alpha_composite(base, overlay)


# ===========================================================================
# 3. Metadata / EXIF Injection
# ===========================================================================

class MetadataInjector:
    """
    Inject hidden messages into EXIF/IPTC metadata fields of JPEG images.
    The message is stored in the ImageDescription and UserComment fields.
    """

    EXIF_FIELDS = {
        "ImageDescription": piexif.ImageIFD.ImageDescription if PIEXIF_AVAILABLE else None,
        "UserComment":      piexif.ExifIFD.UserComment       if PIEXIF_AVAILABLE else None,
        "Artist":           piexif.ImageIFD.Artist           if PIEXIF_AVAILABLE else None,
        "Copyright":        piexif.ImageIFD.Copyright        if PIEXIF_AVAILABLE else None,
    }

    def embed(self, image_path: str, output_path: str, message: str) -> None:
        if not PIEXIF_AVAILABLE:
            raise ImportError("piexif is required for metadata injection. pip install piexif")

        img = Image.open(image_path)

        # Load existing EXIF or create empty dict
        try:
            exif_dict = piexif.load(img.info.get("exif", b""))
        except Exception:
            exif_dict = {"0th": {}, "Exif": {}, "GPS": {}, "1st": {}}

        msg_bytes = message.encode("utf-8")

        # Write to ImageDescription (IFD 0th)
        exif_dict["0th"][piexif.ImageIFD.ImageDescription] = msg_bytes

        # Write to Artist
        exif_dict["0th"][piexif.ImageIFD.Artist] = msg_bytes

        # UserComment requires a charset prefix (ASCII\0\0\0 = 8 bytes)
        charset  = b"ASCII\x00\x00\x00"
        exif_dict["Exif"][piexif.ExifIFD.UserComment] = charset + msg_bytes

        exif_bytes = piexif.dump(exif_dict)

        # Save — ensure JPEG for EXIF support
        ext = Path(output_path).suffix.lower()
        if ext not in (".jpg", ".jpeg"):
            output_path = Path(output_path).with_suffix(".jpg").as_posix()
            print(f"[EXIF] Warning: saving as JPEG for EXIF support → {output_path}")

        img.save(output_path, "jpeg", exif=exif_bytes)
        print(f"[EXIF] Injected metadata → {output_path}")

    def extract(self, image_path: str) -> dict:
        if not PIEXIF_AVAILABLE:
            raise ImportError("piexif is required for metadata extraction. pip install piexif")

        img = Image.open(image_path)
        try:
            exif_dict = piexif.load(img.info.get("exif", b""))
        except Exception:
            return {"error": "No EXIF data found"}

        results = {}

        desc = exif_dict.get("0th", {}).get(piexif.ImageIFD.ImageDescription)
        if desc:
            results["ImageDescription"] = desc.decode("utf-8", errors="replace")

        artist = exif_dict.get("0th", {}).get(piexif.ImageIFD.Artist)
        if artist:
            results["Artist"] = artist.decode("utf-8", errors="replace")

        comment = exif_dict.get("Exif", {}).get(piexif.ExifIFD.UserComment)
        if comment:
            # Strip the 8-byte charset prefix
            results["UserComment"] = comment[8:].decode("utf-8", errors="replace")

        return results

    def strip(self, image_path: str, output_path: str) -> None:
        """Remove all EXIF metadata from the image."""
        img = Image.open(image_path)
        data = list(img.getdata())
        clean = Image.new(img.mode, img.size)
        clean.putdata(data)
        clean.save(output_path)
        print(f"[EXIF] Stripped metadata → {output_path}")


# ===========================================================================
# CLI Entry Point
# ===========================================================================

def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Steganography toolkit — embed/extract hidden messages in images",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- lsb-embed ---
    p = sub.add_parser("lsb-embed", help="Embed message using LSB steganography")
    p.add_argument("--input",   required=True, help="Carrier image path")
    p.add_argument("--output",  required=True, help="Output stego image path")
    p.add_argument("--message", required=True, help="Secret message to embed")
    p.add_argument("--bits",    type=int, default=1, help="LSB bits to use (1-4)")

    # --- lsb-decode ---
    p = sub.add_parser("lsb-decode", help="Extract message from LSB stego image")
    p.add_argument("--input", required=True, help="Stego image path")
    p.add_argument("--bits",  type=int, default=1, help="LSB bits used during embedding")

    # --- overlay-embed ---
    p = sub.add_parser("overlay-embed", help="Embed invisible text overlay")
    p.add_argument("--input",   required=True)
    p.add_argument("--output",  required=True)
    p.add_argument("--message", required=True)
    p.add_argument("--method",  default="white_on_white",
                   choices=["white_on_white", "alpha_blend", "color_match"])
    p.add_argument("--font-size", type=int, default=12)
    p.add_argument("--alpha",     type=int, default=1,
                   help="Alpha for alpha_blend method (0-255)")
    p.add_argument("--x", type=int, default=10, help="Text X position")
    p.add_argument("--y", type=int, default=10, help="Text Y position")

    # --- exif-embed ---
    p = sub.add_parser("exif-embed", help="Inject message into EXIF metadata")
    p.add_argument("--input",   required=True)
    p.add_argument("--output",  required=True)
    p.add_argument("--message", required=True)

    # --- exif-decode ---
    p = sub.add_parser("exif-decode", help="Extract message from EXIF metadata")
    p.add_argument("--input", required=True)

    # --- exif-strip ---
    p = sub.add_parser("exif-strip", help="Remove all EXIF metadata from image")
    p.add_argument("--input",  required=True)
    p.add_argument("--output", required=True)

    # --- capacity ---
    p = sub.add_parser("capacity", help="Show LSB embedding capacity for an image")
    p.add_argument("--input", required=True)
    p.add_argument("--bits",  type=int, default=1)

    return parser


def main():
    parser = _build_cli()
    args   = parser.parse_args()

    if args.command == "lsb-embed":
        lsb = LSBSteganography(lsb_bits=args.bits)
        lsb.embed(args.input, args.output, args.message)

    elif args.command == "lsb-decode":
        lsb = LSBSteganography(lsb_bits=args.bits)
        msg = lsb.extract(args.input)
        print(f"[LSB] Extracted message:\n{msg}")

    elif args.command == "overlay-embed":
        ov = InvisibleOverlay(method=args.method, font_size=args.font_size,
                              alpha=args.alpha)
        ov.embed(args.input, args.output, args.message, position=(args.x, args.y))

    elif args.command == "exif-embed":
        mi = MetadataInjector()
        mi.embed(args.input, args.output, args.message)

    elif args.command == "exif-decode":
        mi = MetadataInjector()
        fields = mi.extract(args.input)
        print("[EXIF] Extracted metadata fields:")
        for k, v in fields.items():
            print(f"  {k}: {v}")

    elif args.command == "exif-strip":
        mi = MetadataInjector()
        mi.strip(args.input, args.output)

    elif args.command == "capacity":
        lsb = LSBSteganography(lsb_bits=args.bits)
        cap = lsb.capacity_bytes(args.input)
        print(f"[LSB] Capacity: {cap} bytes ({cap // 1024:.1f} KB) with {args.bits} LSB(s)")


if __name__ == "__main__":
    main()
