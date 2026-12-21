# -*- coding: utf-8 -*-
"""
Tự động khử nhiễu, cân bằng tương phản dịu (CLAHE),
nâng độ phân giải 2x (Lanczos + lọc mịn biên) cho ảnh nhỏ (< 1000px),
và tăng độ sắc nét tự nhiên (Unsharp Mask) cho toàn bộ ảnh trong assets/images/.
"""
import importlib
import json
import subprocess
import sys
from pathlib import Path


def ensure_package(import_name: str, pip_name: str):
    try:
        return importlib.import_module(import_name)
    except ImportError:
        print(f"Installing missing package: {pip_name} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])
        return importlib.import_module(import_name)


ensure_package("PIL", "pillow")
ensure_package("cv2", "opencv-python-headless")
ensure_package("numpy", "numpy")

import cv2
import numpy as np
from PIL import Image, ImageFilter

BASE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BASE_DIR / "assets" / "images"
METRICS_PATH = Path(r"D:\AntiGravity\Temp\qua-tang-linh\image_metrics.json")

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def pil_to_bgr(im: Image.Image) -> np.ndarray:
    rgb = np.array(im)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def enhance_single_image(img_path: Path) -> dict:
    with Image.open(img_path) as raw:
        raw.load()
        if raw.mode in ("RGBA", "LA", "P"):
            bg = Image.new("RGB", raw.size, (253, 251, 247))
            rgba = raw.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[-1])
            im = bg
        else:
            im = raw.convert("RGB")

    orig_w, orig_h = im.size
    orig_size_kb = round(img_path.stat().st_size / 1024, 1)
    is_low_res_orig = (orig_w < 1000 or orig_h < 700)

    # 1. Khử nhiễu hạt nhẹ bằng Non-local Means
    bgr = pil_to_bgr(im)
    bgr_denoised = cv2.fastNlMeansDenoisingColored(
        bgr, None, h=4, hColor=4, templateWindowSize=7, searchWindowSize=21
    )

    # 2. Cân bằng tương phản cục bộ dịu (CLAHE) trên kênh L (LAB), trộn 65/35
    lab = cv2.cvtColor(bgr_denoised, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_ch)
    l_blend = cv2.addWeighted(l_clahe, 0.65, l_ch, 0.35, 0)
    bgr_clahe = cv2.cvtColor(cv2.merge([l_blend, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    # 3. Nếu chiều rộng < 1000px: nâng độ phân giải 2x bằng Lanczos + làm mịn viền nhẹ
    upscaled = False
    if orig_w < 1000:
        upscaled = True
        pil_mid = bgr_to_pil(bgr_clahe)
        target_size = (orig_w * 2, orig_h * 2)
        pil_up = pil_mid.resize(target_size, Image.Resampling.LANCZOS)
        bgr_up = pil_to_bgr(pil_up)
        bgr_smooth = cv2.bilateralFilter(bgr_up, d=5, sigmaColor=22, sigmaSpace=22)
        bgr_work = cv2.addWeighted(bgr_smooth, 0.35, bgr_up, 0.65, 0)
    else:
        bgr_work = bgr_clahe

    # 4. Tăng độ sắc nét biên vừa phải (Unsharp Mask)
    pil_work = bgr_to_pil(bgr_work)
    pil_final = pil_work.filter(ImageFilter.UnsharpMask(radius=1.4, percent=115, threshold=3))

    # 5. Lưu đè bản tối ưu JPEG
    out_path = img_path.with_suffix(".jpg")
    pil_final.save(out_path, "JPEG", quality=93, optimize=True, progressive=True)
    if out_path != img_path and img_path.exists():
        img_path.unlink()

    new_w, new_h = pil_final.size
    new_size_kb = round(out_path.stat().st_size / 1024, 1)

    return {
        "filename": out_path.name,
        "orig_w": orig_w,
        "orig_h": orig_h,
        "orig_size_kb": orig_size_kb,
        "new_w": new_w,
        "new_h": new_h,
        "new_size_kb": new_size_kb,
        "upscaled_2x": upscaled,
        "is_low_res_orig": is_low_res_orig,
        "aspect": round(new_w / new_h, 3) if new_h else 1.0,
    }


def main():
    if not IMAGES_DIR.exists():
        print(f"Images directory not found: {IMAGES_DIR}")
        sys.exit(1)

    files = sorted(
        f for f in IMAGES_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS
    )
    if not files:
        print("No images found to enhance.")
        sys.exit(1)

    print(f"Enhancing {len(files)} images in {IMAGES_DIR} ...")
    metrics = []
    for f in files:
        info = enhance_single_image(f)
        metrics.append(info)
        tag = "2x UPSCALE" if info["upscaled_2x"] else "NATIVE HD"
        print(
            f"  [OK] {info['filename']:15s} | {info['orig_w']:4d}x{info['orig_h']:<4d} -> "
            f"{info['new_w']:4d}x{info['new_h']:<4d} | {tag:10s} | {info['new_size_kb']:6.1f} KB"
        )

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
