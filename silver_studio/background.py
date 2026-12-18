"""روشن‌کردن پس‌زمینه فقط در فضای بیرون محصول، با ظاهر استودیویی طبیعی."""

import numpy as np
import cv2

from .segmentation import soft_mask


def _background_median_lab(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    bg_mask = mask == 0
    if not bg_mask.any():
        return np.array([246.0, 128.0, 128.0])
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
    pixels = lab[bg_mask].astype(np.float32)
    return np.median(pixels, axis=0)


def brighten_background(bgr: np.ndarray, mask: np.ndarray, config) -> np.ndarray:
    """پس‌زمینه را به‌سمت سفید استودیویی روشن می‌کند؛ محصول دست‌نخورده می‌ماند.

    - روی کانال L در فضای Lab کار می‌کند تا ته‌رنگ عوض نشود.
    - منحنی gamma وابسته به روشنایی است: نواحی تیره‌ی پس‌زمینه بیشتر
      روشن می‌شوند و هایلایت‌ها طبیعی کم‌می‌شوند، پس تصویر مسطح نمی‌شود.
    - گرادیان ملایم استودیویی حفظ می‌شود (سفید مطلق یکدست نمی‌سازد).
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    L = lab[..., 0]
    bg_median_l = float(_background_median_lab(bgr, mask)[0])
    target_l = config.bg_target_l

    lift_needed = target_l - bg_median_l
    if lift_needed <= 0:
        return bgr

    strength = config.bg_brightness

    lift_amount = (target_l - L) * strength
    dark_floor = bg_median_l * 0.45
    shade_protect = np.clip((L - dark_floor) / max(bg_median_l - dark_floor, 1.0), 0.0, 1.0)
    boosted = L + lift_amount * shade_protect
    boosted = np.clip(boosted, 0, 255)

    alpha = soft_mask(mask)
    new_l = boosted * (1 - alpha) + L * alpha
    lab[..., 0] = new_l

    out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_Lab2BGR)

    if config.shadow_strength > 0:
        out = _soft_contact_shadow(out, mask, config)
    return out


def _soft_contact_shadow(bgr: np.ndarray, mask: np.ndarray, config) -> np.ndarray:
    """سایه‌ی تماس خیلی ملایم زیر محصول تا تصویر «شناور» به نظر نرسد."""
    h, w = mask.shape
    shadow = cv2.GaussianBlur(mask, (0, 0), max(h, w) * 0.012)
    shadow = cv2.erode(shadow, np.ones((3, 3), np.uint8))
    shadow = np.clip(shadow.astype(np.float32) / 255.0 * config.shadow_strength, 0, 0.35)
    shifted = np.roll(shadow, int(h * 0.006), axis=0)
    out = bgr.astype(np.float32)
    darken = 1.0 - shifted[..., None]
    return np.clip(out * darken, 0, 255).astype(np.uint8)


def background_fill_color(bgr: np.ndarray, mask: np.ndarray) -> tuple:
    """میانگین رنگ پس‌زمینه‌ی روشن‌شده برای پرکردن کادر خروجی."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    bg = lab[mask == 0]
    if bg.size == 0:
        bg = lab.reshape(-1, 3)
    median = np.median(bg, axis=0)
    patch = np.zeros((1, 1, 3), np.uint8)
    patch[0, 0] = np.clip(np.round(median), 0, 255).astype(np.uint8)
    b, g, r = cv2.cvtColor(patch, cv2.COLOR_Lab2BGR)[0, 0]
    return int(round(r)), int(round(g)), int(round(b))
