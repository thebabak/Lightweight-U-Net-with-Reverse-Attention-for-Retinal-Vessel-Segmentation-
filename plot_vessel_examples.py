"""
Style-B vessel plots for DRIVE:
For each sample, save:
  (1) grayscale fundus image
  (2) vessel GT overlay in green (ONLY vessel pixels)

This script avoids the common mistake of overlaying the DRIVE FOV/ROI mask
(which produces a full green disk).

Usage (examples):
    # Using your actual DRIVE folders with long names
    python plot_vessel_examples.py --root . --split training --out figures --max 4 --size 512
    python plot_vessel_examples.py --root . --split test --out figures --max 4 --size 512
"""

import os
import re
import glob
import argparse
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# -----------------------------
# PIL resampling compatibility
# -----------------------------
try:
    RES_BILINEAR = Image.Resampling.BILINEAR
    RES_NEAREST = Image.Resampling.NEAREST
except AttributeError:  # older Pillow
    RES_BILINEAR = Image.BILINEAR
    RES_NEAREST = Image.NEAREST


def _infer_drive_id(stem: str) -> str:
    """
    Extract the numeric id from a DRIVE filename stem.
    Examples:
      '07_test' -> '07'
      '1_training' -> '01'
      '21' -> '21'
    """
    m = re.search(r"(\d+)", stem)
    if not m:
        raise ValueError(f"Cannot infer DRIVE id from filename stem: {stem}")
    num = m.group(1)
    return num.zfill(2)


def _resolve_drive_layout(root: str, split: str):
    """Resolve your actual DRIVE directory layout.

    Supports the long folder names you have, e.g.:
      root/DRIVE – Digital Retinal Images for Vessel Extraction-test/test/images
      root/DRIVE – Digital Retinal Images for Vessel Extraction-training/training/images
    """
    split = split.lower().strip()

    # Map split -> real folder names under your project root
    if split in ("test",):
        base = os.path.join(root, "DRIVE – Digital Retinal Images for Vessel Extraction-test", "test")
    elif split in ("train", "training"):
        base = os.path.join(root, "DRIVE – Digital Retinal Images for Vessel Extraction-training", "training")
    else:
        raise ValueError(f"Unsupported split: {split}")

    images_dir = os.path.join(base, "images")
    manual_dir = os.path.join(base, "1st_manual")
    fov_dir = os.path.join(base, "mask")  # optional

    if not os.path.isdir(images_dir):
        raise FileNotFoundError(
            "Could not find DRIVE images directory.\n"
            f"Expected: {images_dir}"
        )
    if not os.path.isdir(manual_dir) and split in ("training", "train"):
        raise FileNotFoundError(
            "Could not find DRIVE 1st_manual directory for training split.\n"
            f"Expected: {manual_dir}"
        )

    return images_dir, manual_dir, fov_dir


def find_drive_pairs(root: str, split: str):
    """
    Returns list of dicts with:
      img_path, manual_path, fov_path (optional if exists)
    """
    images_dir, manual_dir, fov_dir = _resolve_drive_layout(root, split)

    # DRIVE images are typically .tif
    img_paths = sorted(glob.glob(os.path.join(images_dir, "*.tif")))
    if not img_paths:
        # fallback: accept anything
        img_paths = sorted(glob.glob(os.path.join(images_dir, "*.*")))
    if not img_paths:
        raise FileNotFoundError(f"No images found in {images_dir}")

    split_key = "training" if split.lower() in ("train", "training") else "test"

    pairs = []
    for img_path in img_paths:
        stem = os.path.splitext(os.path.basename(img_path))[0]  # e.g., 07_test
        img_id = _infer_drive_id(stem)                          # e.g., 07

        manual_path = os.path.join(manual_dir, f"{img_id}_manual1.gif")
        if not os.path.exists(manual_path):
            raise FileNotFoundError(
                f"Manual vessel mask not found:\n  {manual_path}\n"
                f"Check your DRIVE folder structure under:\n  {manual_dir}"
            )

        fov_path = os.path.join(fov_dir, f"{img_id}_{split_key}_mask.gif")
        if not os.path.exists(fov_path):
            fov_path = None

        pairs.append(
            {"img_path": img_path, "manual_path": manual_path, "fov_path": fov_path, "id": img_id, "stem": stem}
        )
    return pairs


def load_fundus_gray(img_path: str, size: int) -> np.ndarray:
    """
    Load fundus image and convert to grayscale in [0,1].
    If RGB, uses the green channel (usually best vessel contrast).
    """
    im = Image.open(img_path)
    if im.mode in ("RGB", "RGBA"):
        im = im.convert("RGB")
        r, g, b = im.split()
        im = g  # green channel
    else:
        im = im.convert("L")

    im = im.resize((size, size), RES_BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return arr


def load_mask_binary(mask_path: str, size: int) -> np.ndarray:
    """
    Load a mask and return binary {0,1} as uint8. Uses NEAREST resize.
    Works for DRIVE manual masks (.gif).
    """
    m = Image.open(mask_path).convert("L")
    m = m.resize((size, size), RES_NEAREST)
    arr = np.asarray(m, dtype=np.uint8)
    bin_mask = (arr > 0).astype(np.uint8)
    return bin_mask


def save_gray(gray01: np.ndarray, out_path: str, dpi: int = 300) -> None:
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(gray01, cmap="gray", vmin=0.0, vmax=1.0)
    ax.axis("off")
    fig.tight_layout(pad=0)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def save_vessel_overlay(gray01: np.ndarray, vessel_mask01: np.ndarray, out_path: str,
                       alpha: float = 0.7, dpi: int = 300) -> None:
    """
    Overlay ONLY vessel pixels in green (masked array).
    """
    # Mask everything except vessel pixels
    overlay = np.ma.masked_where(vessel_mask01 == 0, vessel_mask01)

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(gray01, cmap="gray", vmin=0.0, vmax=1.0)
    ax.imshow(overlay, cmap="Greens", alpha=alpha, vmin=0, vmax=1, interpolation="nearest")
    ax.axis("off")
    fig.tight_layout(pad=0)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def make_vessel_plots_style_b(root: str, split: str, output_dir: str, max_examples: int,
                              size: int, alpha: float, prefix: str) -> None:
    os.makedirs(output_dir, exist_ok=True)

    pairs = find_drive_pairs(root, split)

    for i, item in enumerate(pairs[:max_examples]):
        img_path = item["img_path"]
        manual_path = item["manual_path"]
        fov_path = item["fov_path"]

        gray = load_fundus_gray(img_path, size=size)
        vessel = load_mask_binary(manual_path, size=size)

        # Optional: use FOV mask only to black-out outside retina (NOT for overlay)
        if fov_path is not None:
            fov = load_mask_binary(fov_path, size=size)
            gray = gray * fov
            vessel = vessel * fov

        # Quick sanity check: vessel pixels should be sparse (not a full disk).
        vessel_ratio = float(vessel.mean())
        if vessel_ratio > 0.20:
            print(
                f"[WARN] Vessel mask seems too dense (mean={vessel_ratio:.3f}). "
                "This looks like an ROI/FOV mask, not vessels. "
                f"manual_path={manual_path}"
            )

        stem = item["stem"]  # keeps original naming
        out_img = os.path.join(output_dir, f"{prefix}_{stem}_image.png")
        out_gt = os.path.join(output_dir, f"{prefix}_{stem}_gt_overlay.png")

        save_gray(gray, out_img)
        save_vessel_overlay(gray, vessel, out_gt, alpha=alpha)

        print(f"Saved:\n  {out_img}\n  {out_gt}\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=str, default=".", help="Root folder containing DRIVE split folders")
    p.add_argument("--split", type=str, default="test", choices=["test", "training", "train"], help="DRIVE split")
    p.add_argument("--out", type=str, default="figures", help="Output directory")
    p.add_argument("--max", type=int, default=4, help="Max examples to export")
    p.add_argument("--size", type=int, default=512, help="Resize to size x size")
    p.add_argument("--alpha", type=float, default=0.7, help="Overlay alpha for vessel GT")
    p.add_argument("--prefix", type=str, default="styleB_drive", help="Filename prefix")
    args = p.parse_args()

    make_vessel_plots_style_b(
        root=args.root,
        split=args.split,
        output_dir=args.out,
        max_examples=args.max,
        size=args.size,
        alpha=args.alpha,
        prefix=args.prefix,
    )


if __name__ == "__main__":
    main()
