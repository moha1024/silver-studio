"""ترتیب کامل پردازش:

1. شناسایی و ماسک کامل محصول
2. روشن‌کردن فقط فضای بیرون محصول (پس‌زمینه‌ی استودیویی)
3. تصحیح رنگ فقط روی قسمت نقره‌ای محصول (نگین‌ها محافظت می‌شوند)
4. رفع تاری / افزایش کیفیت فقط روی محصول (بدون تغییر رنگ نگین)
5. بزرگ/کوچک‌کردن و قرار دادن محصول در مرکز با فاصله‌ی تنظیم‌شده تا کادر
"""

import cv2
import numpy as np

from .config import StudioConfig
from .segmentation import segment_product
from .background import brighten_background, background_fill_color
from .silver import correct_silver
from .enhance import enhance_quality, blur_score
from .compose import compose, crop_to_frame


def process_image(bgr: np.ndarray, config: StudioConfig = None, return_mask: bool = False):
    config = config or StudioConfig()

    mask = segment_product(bgr)

    if config.mode == "crop":
        final = crop_to_frame(bgr, mask, config)
        if return_mask:
            return final, mask
        return final

    stage1 = brighten_background(bgr, mask, config)
    stage2 = correct_silver(stage1, mask, config)
    stage3 = enhance_quality(stage2, mask, config)

    fill = config.background_color or background_fill_color(stage3, mask)
    final = compose(stage3, mask, fill, config)

    if return_mask:
        return final, mask
    return final


def process_file(input_path: str, output_path: str, config: StudioConfig = None) -> dict:
    config = config or StudioConfig()
    bgr = cv2.imread(input_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"تصویر خوانده نشد: {input_path}")

    before = blur_score(bgr)
    final = process_image(bgr, config)

    cv2.imwrite(output_path, final, [cv2.IMWRITE_JPEG_QUALITY, 97])
    after = blur_score(final)
    return {"input": input_path, "output": output_path, "blur_before": before, "blur_after": after}
