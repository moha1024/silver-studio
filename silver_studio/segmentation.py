"""شناسایی محصول و ساخت ماسک آن.

روش اصلی اگر rembg نصب باشد مدل U2-Net (isnet-general-use) است؛
در نبود آن، از GrabCut به‌عنوان جایگزین محلی استفاده می‌شود.
"""

import numpy as np
import cv2


def _largest_component(mask: np.ndarray) -> np.ndarray:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if num <= 2:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + int(np.argmax(areas))
    return np.where(labels == keep, 255, 0).astype(np.uint8)


def _clean_mask(mask: np.ndarray, close_px: int = 9) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return _largest_component(mask)


def _mask_from_rembg(bgr: np.ndarray) -> np.ndarray:
    from rembg import remove, new_session

    session = new_session("isnet-general-use")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    out = remove(rgb, session=session, only_mask=True)
    arr = np.array(out)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr
    return np.where(gray > 127, 255, 0).astype(np.uint8)


def _mask_from_grabcut(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    grab = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    rect = (int(w * 0.08), int(h * 0.08), int(w * 0.84), int(h * 0.84))
    cv2.grabCut(bgr, grab, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    mask = np.where((grab == cv2.GC_FGD) | (grab == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return _clean_mask(mask)


def segment_product(bgr: np.ndarray) -> np.ndarray:
    """ماسک باینری محصول را برمی‌گرداند (255 داخل محصول)."""
    bgr = bgr if bgr.shape[0] <= 2048 and bgr.shape[1] <= 2048 else _downscale(bgr)
    try:
        mask = _mask_from_rembg(bgr)
    except Exception:
        mask = _mask_from_grabcut(bgr)
    if mask.shape[:2] != bgr.shape[:2]:
        mask = cv2.resize(mask, (bgr.shape[1], bgr.shape[0]))
    return _clean_mask(mask)


def _downscale(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = 2048 / max(h, w)
    return cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def soft_mask(mask: np.ndarray, feather_px: int = 25) -> np.ndarray:
    """لبه‌ی نرم ماسک برای ترکیب طبیعی با پس‌زمینه."""
    alpha = cv2.GaussianBlur(mask, (0, 0), feather_px)
    return alpha.astype(np.float32) / 255.0
