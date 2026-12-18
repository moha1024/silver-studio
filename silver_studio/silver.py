"""تصحیح رنگ فقط روی بخش نقره‌ای محصول تا نقره‌ی خالص و نقش‌ونگار زنده.

نگین‌های رنگی (پیکسل‌های پراشباع داخل ماسک محصول) به‌طور کامل از این
تصحیح خارج می‌شوند تا رنگشان ذره‌ای تغییر نکند.
"""

import numpy as np
import cv2


def _silver_weight(bgr: np.ndarray, product_mask: np.ndarray, config) -> np.ndarray:
    """نقشه‌ی وزن «نقره‌ای بودن» هر پیکسل داخل ماسک محصول، بین 0 و 1."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    L = lab[..., 0]
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0
    sat = np.sqrt(a * a + b * b)

    sat_w = np.clip(1.0 - sat / config.silver_sat_max, 0.0, 1.0)
    low_v = np.clip((L - config.silver_value_min) / 30.0, 0.0, 1.0)
    high_v = np.clip((245.0 - L) / 20.0, 0.0, 1.0)
    weight = sat_w * low_v * high_v
    weight = cv2.GaussianBlur(weight, (0, 0), 2.0)
    return weight * (product_mask.astype(np.float32) / 255.0)


def _gem_mask(bgr: np.ndarray, product_mask: np.ndarray, config) -> np.ndarray:
    """ماسک نگین‌های رنگی داخل محصول — این نواحی محافظت می‌شوند."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[..., 1].astype(np.float32)
    val = hsv[..., 2].astype(np.float32)
    gem = ((sat > config.gem_sat_threshold) & (val > 40)).astype(np.float32) * 255.0
    gem = cv2.dilate(gem, np.ones((5, 5), np.uint8))
    gem = cv2.GaussianBlur(gem, (0, 0), 3.0)
    return np.clip(gem / 255.0, 0, 1) * (product_mask.astype(np.float32) / 255.0)


def correct_silver(bgr: np.ndarray, product_mask: np.ndarray, config) -> np.ndarray:
    """کاست رنگی نقره را حذف و به نقره‌ی خنثی می‌رساند؛ نقش‌ها را زنده می‌کند."""
    weight = _silver_weight(bgr, product_mask, config)
    gem = _gem_mask(bgr, product_mask, config)
    weight = np.clip(weight * (1.0 - gem), 0, 1)
    if weight.max() < 0.05:
        return bgr

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    L = lab[..., 0]

    s = config.silver_strength
    total_w = float(weight.sum())

    a = lab[..., 1]
    b = lab[..., 2]

    cast_a = float((a * weight).sum() / total_w)
    cast_b = float((b * weight).sum() / total_w)

    target = 128.0
    shift_a = (target - cast_a) * s
    shift_b = (target - cast_b) * s
    pixel_w = weight[..., None]

    residual_a = a - 128.0
    residual_b = b - 128.0
    neutralized_a = 128.0 + residual_a * (1.0 - 0.35 * s)
    neutralized_b = 128.0 + residual_b * (1.0 - 0.35 * s)

    new_a = a + ((neutralized_a + shift_a) - a) * pixel_w[..., 0]
    new_b = b + ((neutralized_b + shift_b) - b) * pixel_w[..., 0]

    lab[..., 1] = new_a
    lab[..., 2] = new_b

    out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_Lab2BGR)
    out = _revive_engraving(out, weight, config)
    return out


def _revive_engraving(bgr: np.ndarray, silver_weight: np.ndarray, config) -> np.ndarray:
    """کنتراست موضعی و شارپ ملایم فقط روی نواحی نقره‌ای، برای نقش‌ونگار زنده."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    L = lab[..., 0]

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_u8 = np.clip(L, 0, 255).astype(np.uint8)
    l_clahe = clahe.apply(l_u8).astype(np.float32)

    blur = cv2.GaussianBlur(L, (0, 0), 2.0)
    l_sharp = L + (L - blur) * 0.6

    w = silver_weight
    new_l = L + (l_clahe - L) * w * 0.55 + (l_sharp - L) * w

    lab[..., 0] = new_l
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_Lab2BGR)
