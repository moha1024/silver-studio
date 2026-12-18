"""قرار دادن محصول در مرکز کادر با فاصله‌ی قابل تنظیم تا لبه‌ها."""

import numpy as np
import cv2


def product_bbox(mask: np.ndarray):
    ys, xs = np.where(mask > 127)
    if xs.size == 0:
        h, w = mask.shape
        return 0, 0, w, h
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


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
