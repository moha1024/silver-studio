"""تست پایپ‌لاین با تصویر مصنوعی: انگشتر نقره با نگین قرمز روی پس‌زمینه‌ی گرم.

اجرا:  python tests/test_pipeline.py
"""

import math
import os
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from silver_studio import StudioConfig, process_image  # noqa: E402
from silver_studio.enhance import blur_score  # noqa: E402
from silver_studio.compose import product_bbox  # noqa: E402


def make_synthetic_ring(size=1000):
    rng = np.random.default_rng(7)

    bg = np.full((size, size, 3), (168, 186, 205), np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    vignette = 1.0 - 0.04 * (((xx - size / 2) / size) ** 2 + ((yy - size / 2) / size) ** 2)
    bg *= vignette[..., None]
    bg += rng.normal(0, 2.5, bg.shape)

    img = bg.copy()
    cx, cy = 380, 430
    outer_r, inner_r = 240, 150

    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ring = (dist <= outer_r) & (dist >= inner_r)

    angle = np.arctan2(yy - cy, xx - cx)
    engraving = (np.sin(angle * 60) > 0).astype(np.float32)
    silver_l = 150 + engraving * 45 - (dist - inner_r) / (outer_r - inner_r) * 18
    silver = np.stack([silver_l + 14, silver_l + 4, silver_l - 6], axis=-1)  # کست آبی

    gem_r = 58
    gem_cx, gem_cy = cx, cy - (outer_r + inner_r) / 2
    gem = np.sqrt((xx - gem_cx) ** 2 + (yy - gem_cy) ** 2) <= gem_r
    gem_shine = 170 + 60 * np.sin((xx + yy) / 9.0)
    gem_color = np.stack([gem_shine * 0.35, gem_shine * 0.25, gem_shine], axis=-1)  # قرمز اشباع

    for m, color in ((ring, silver), (gem, gem_color)):
        img[m] = color[m]

    img_u8 = np.clip(img, 0, 255).astype(np.uint8)
    img_u8 = cv2.GaussianBlur(img_u8, (0, 0), 2.2)

    product = ((ring | gem) * 255).astype(np.uint8)
    product = cv2.GaussianBlur(product, (0, 0), 1.0)
    gem_mask = (gem * 255).astype(np.uint8)
    ring_mask = (ring * 255).astype(np.uint8)
    return img_u8, (product > 127).astype(np.uint8) * 255, gem_mask, ring_mask


def region_sat_hue(bgr, mask):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    sel = mask > 127
    return float(hsv[..., 1][sel].mean()), float(hsv[..., 0][sel].mean())


def main():
    bgr, true_mask, gem_mask_in, ring_mask_in = make_synthetic_ring()
    config = StudioConfig(output_size=1000, margin=0.12, sharpen="always")

    print(f"معیار تاری ورودی: {blur_score(bgr, true_mask):.1f}")

    out = process_image(bgr, config)

    assert out.shape == (1000, 1000, 3), out.shape

    # ۱) کادربندی: compose با ماسک مشخص، فاصله‌ی دقیق از هر طرف
    from silver_studio.segmentation import segment_product
    from silver_studio.compose import compose as compose_fn
    probe = np.zeros((1000, 1000), np.uint8)
    probe[400:800, 300:700] = 255  # 400x400 در مرکزِ دلخواه
    canvas = compose_fn(np.full((1000, 1000, 3), 30, np.uint8), probe, (240, 240, 240), config)
    ys, xs = np.where(cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY) < 200)
    cx_out, cy_out = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    margin_out = min(xs.min(), ys.min(), 999 - xs.max(), 999 - ys.max())
    print(f"کادربندی: مرکز=({cx_out:.0f},{cy_out:.0f}) فاصله‌ی لبه={margin_out}px (هدف: 120px)")
    assert abs(cx_out - 500) <= 2 and abs(cy_out - 500) <= 2, "محصول وسط نیست"
    assert abs(margin_out - 120) <= 3, f"فاصله تا کادر درست نیست: {margin_out}"

    # ۲) رنگ نگین: اشباع و ته‌رنگ قرمز حفظ شود
    gem_in = cv2.erode(gem_mask_in, np.ones((15, 15), np.uint8))
    sat_in, hue_in = region_sat_hue(bgr, gem_in)
    # نگین در خروجی جابه‌جا شده؛ با آستانه‌ی اشباع و ته‌رنگ قرمز (هر دو سر طیف) پیدا می‌شود
    out_hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
    hue_o = out_hsv[..., 0].astype(np.int32)
    sat_o = out_hsv[..., 1]
    gem_out_mask = (((hue_o < 15) | (hue_o > 168)) & (sat_o > 120)).astype(np.uint8) * 255
    gem_out_mask = cv2.erode(gem_out_mask, np.ones((5, 5), np.uint8))
    assert gem_out_mask.sum() > 0, "نگین در خروجی پیدا نشد"
    sat_out, hue_out = region_sat_hue(out, gem_out_mask)
    print(f"نگین: اشباع {sat_in:.0f} -> {sat_out:.0f}, ته‌رنگ {hue_in:.1f} -> {hue_out:.1f}")
    assert abs(sat_out - sat_in) < 30, f"اشباع نگین تغییر کرد: {sat_in:.0f} -> {sat_out:.0f}"
    hue_diff = min(abs(hue_out - hue_in), 180 - abs(hue_out - hue_in))
    assert hue_diff < 12, f"ته‌رنگ نگین عوض شد: {hue_in:.1f} -> {hue_out:.1f}"

    # ۳) نقره: خنثی‌تر و روشن‌تر شده باشد
    ring_in = cv2.erode(ring_mask_in, np.ones((9, 9), np.uint8))
    sat_s_in, _ = region_sat_hue(bgr, ring_in)
    # نقره در خروجی: پیکسل‌های کم‌اشباع روشن داخل کادر مرکزی
    center_crop = out[200:800, 200:800]
    out_lab = cv2.cvtColor(center_crop, cv2.COLOR_BGR2Lab)
    silver_pixels = out_lab[(out_lab[..., 0] > 120) & (out_lab[..., 0] < 235)]
    assert silver_pixels.size
    sat_s_out = float(np.sqrt(((silver_pixels[:, 1] - 128) ** 2 + (silver_pixels[:, 2] - 128) ** 2)).mean())
    print(f"نقره: اشباع {sat_s_in:.0f} -> {sat_s_out:.0f} (کمتر = خنثی‌تر)")
    assert sat_s_out < sat_s_in, "نقره خنثی نشد"

    # ۴) پس‌زمینه: روشن‌تر شده باشد
    lab_in = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
    lab_out = cv2.cvtColor(out, cv2.COLOR_BGR2Lab)
    bg_in = float(lab_in[:80, :80, 0].mean())
    bg_out = float(lab_out[:60, :60, 0].mean())
    print(f"پس‌زمینه: L {bg_in:.0f} -> {bg_out:.0f}")
    assert bg_out > bg_in + 25, "پس‌زمینه به‌اندازه‌ی کافی روشن نشد"

    # ۵) کیفیت: تاری روی پیکسل‌های نقره‌ای کاهش یافته باشد
    def silver_sharpness(bgr, silver_sel):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
        return float(lap[silver_sel].mean())

    # ۵) کیفیت: رفع تاری فقط روی محصول (تست مستقیم مرحله‌ی enhance)
    from silver_studio.enhance import enhance_quality
    silver_in_sel = cv2.erode(ring_mask_in, np.ones((15, 15), np.uint8)) > 0
    enhanced = enhance_quality(bgr, true_mask, config)
    sharp_in = silver_sharpness(bgr, silver_in_sel)
    sharp_out = silver_sharpness(enhanced, silver_in_sel)
    print(f"شارپ‌گی نقره (میانگین |لاپلاسین|): {sharp_in:.1f} -> {sharp_out:.1f}")
    assert sharp_out > sharp_in, "شارپ‌کردن اثر نکرد"

    out_dir = os.path.join(os.path.dirname(__file__), "..", "samples")
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, "synthetic_input.jpg"), bgr)
    cv2.imwrite(os.path.join(out_dir, "synthetic_output.jpg"), out)

    print("\nهمه‌ی تست‌ها موفق بود ✓")


if __name__ == "__main__":
    main()
