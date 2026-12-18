"""رفع تاری و افزایش کیفیت فقط روی محصول، بدون تغییر رنگ نگین‌ها.

کل کار روی کانال روشنایی (L در Lab) انجام می‌شود؛ کانال‌های رنگ (a, b)
دست نمی‌خورند، پس اشباع و ته‌رنگ نگین‌ها ذره‌ای تغییر نمی‌کند.
"""

import numpy as np
import cv2


def blur_score(bgr: np.ndarray, product_mask: np.ndarray = None) -> float:
    """واریانس لاپلاسین به‌عنوان معیار تاری؛ عدد کمتر = تارتر."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if product_mask is not None:
        gray = gray * (product_mask.astype(np.float32) / 255.0)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def needs_enhancement(bgr: np.ndarray, product_mask: np.ndarray, config) -> bool:
    if config.sharpen == "always":
        return True
    if config.sharpen == "never":
        return False
    return blur_score(bgr, product_mask) < config.blur_threshold


def enhance_quality(bgr: np.ndarray, product_mask: np.ndarray, config) -> np.ndarray:
    """دونواز + شارپ تک‌کاناله روی L، فقط داخل ماسک محصول."""
    if not needs_enhancement(bgr, product_mask, config):
        return bgr

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    L = lab[..., 0]
    l_u8 = np.clip(L, 0, 255).astype(np.uint8)

    if config.denoise:
        l_u8 = cv2.fastNlMeansDenoising(l_u8, h=5, templateWindowSize=7, searchWindowSize=21)

    l_f = l_u8.astype(np.float32)

    medium = cv2.GaussianBlur(l_f, (0, 0), 1.2)
    fine = cv2.GaussianBlur(l_f, (0, 0), 0.6)
    l_sharp = l_f + (l_f - medium) * 1.1 + (l_f - fine) * 0.7

    edge = cv2.Laplacian(l_u8, cv2.CV_32F)
    detail = np.abs(edge)
    detail = cv2.GaussianBlur(detail, (0, 0), 3.0)
    detail_w = np.clip(detail / 12.0, 0.0, 1.0)

    w = detail_w * (product_mask.astype(np.float32) / 255.0)
    new_l = L + (l_sharp - L) * w

    lab[..., 0] = new_l
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_Lab2BGR)
