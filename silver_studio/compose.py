"""قرار دادن محصول در مرکز کادر با فاصله‌ی قابل تنظیم تا لبه‌ها."""

import numpy as np
import cv2


def product_bbox(mask: np.ndarray):
    ys, xs = np.where(mask > 127)
    if xs.size == 0:
        h, w = mask.shape
        return 0, 0, w, h
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def crop_to_frame(bgr: np.ndarray, mask: np.ndarray, config) -> np.ndarray:
    """حالت crop: کراپ با نسبت ابعاد و فاصله‌ی تنظیمی، بدون هیچ تغییر رنگ و کیفیت.

    خروجی دقیقاً پیکسل‌های اصلی است (بدون ریسایز)؛ اگر کادر از مرز تصویر
    بیرون بزند، با تکرار پیکسل‌های لبه پر می‌شود.
    """
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = product_bbox(mask)
    pw = max(1, x1 - x0)
    ph = max(1, y1 - y0)
    m = float(np.clip(config.margin, 0.0, 0.45))
    ratio = float(config.aspect_ratio)
    denom = 1 - 2 * m
    fw = int(np.ceil(max(pw / denom, ratio * ph / denom)))
    fh = int(np.ceil(fw / ratio))

    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2
    fx = (w - fw) / 2 if fw >= w else float(np.clip(cx - fw / 2, 0, w - fw))
    fy = (h - fh) / 2 if fh >= h else float(np.clip(cy - fh / 2, 0, h - fh))
    sx = int(round(fx))
    sy = int(round(fy))

    ys = np.clip(sy + np.arange(fh), 0, h - 1)
    xs = np.clip(sx + np.arange(fw), 0, w - 1)
    return bgr[np.ix_(ys, xs)]


def compose(bgr: np.ndarray, mask: np.ndarray, fill_color: tuple, config) -> np.ndarray:
    """محصول را وسط کادر مربع خروجی می‌گذارد و از هر طرف margin فاصله می‌دهد."""
    size = config.output_size
    margin_px = int(round(config.margin * size))

    x0, y0, x1, y1 = product_bbox(mask)
    prod_w = x1 - x0
    prod_h = y1 - y0

    avail = size - 2 * margin_px
    scale = min(avail / prod_w, avail / prod_h)
    new_w = max(1, int(round(prod_w * scale)))
    new_h = max(1, int(round(prod_h * scale)))

    crop = bgr[y0:y1, x0:x1]
    crop_resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    mask_resized = cv2.resize(mask[y0:y1, x0:x1], (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    off_x = (size - new_w) // 2
    off_y = (size - new_h) // 2

    canvas = np.full((size, size, 3), fill_color, dtype=np.uint8)

    alpha = (mask_resized.astype(np.float32) / 255.0)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.5)[..., None]
    region = canvas[off_y:off_y + new_h, off_x:off_x + new_w].astype(np.float32)
    prod = crop_resized.astype(np.float32)
    blended = prod * alpha + region * (1.0 - alpha)
    canvas[off_y:off_y + new_h, off_x:off_x + new_w] = np.clip(blended, 0, 255).astype(np.uint8)

    return canvas
