from dataclasses import dataclass, field


@dataclass
class StudioConfig:
    """تنظیمات پایپ‌لاین استودیوی نقره.

    mode:
        "studio" = پایپ‌لاین کامل (پس‌زمینه، نقره، کیفیت)؛
        "crop" = فقط شناسایی محصول و کراپ با نسبت و فاصله، بدون تغییر رنگ و کیفیت.
    aspect_ratio:
        نسبت ابعاد کادر در حالت crop (عرض تقسیم بر ارتفاع؛ 1 = مربع، 16/9 و ...).
    margin:
        فاصله‌ی محصول تا لبه‌ی کادر، به‌صورت کسری از ضلع کادر.
        مثال: 0.10 یعنی از هر طرف ۱۰٪ کادر فاصله باشد (محصول ۸۰٪ کادر).
    output_size:
        ابعاد مربع خروجی بر حسب پیکسل.
    bg_brightness:
        میزان روشن‌کردن پس‌زمینه بین 0 و 1 (0 = بدون تغییر، 1 = سفید کامل).
    bg_target_l:
        روشنایی هدف پس‌زمینه در فضای Lab (0..255). 250 حدوداً سفید استودیویی.
    silver_strength:
        شدت تصحیح رنگ نقره بین 0 و 1.
    gem_sat_threshold:
        آستانه‌ی اشباع رنگ (0..255) برای تشخیص نگین‌های رنگی؛
        پیکسل‌های بالای این آستبه داخل ماسک محصول، نگین محسوب و محافظت می‌شوند.
    sharpen:
        حالت بهبود کیفیت: "auto" فقط در صورت تاری فعال می‌شود،
        "always" همیشه، "never" هرگز.
    blur_threshold:
        آستانه‌ی واریانس لاپلاسین؛ کمتر از آن یعنی تصویر تار است.
    """

    mode: str = "studio"
    aspect_ratio: float = 1.0
    output_size: int = 1600
    margin: float = 0.10
    bg_brightness: float = 0.65
    bg_target_l: float = 248.0
    silver_strength: float = 0.85
    silver_sat_max: float = 70.0
    silver_value_min: float = 45.0
    gem_sat_threshold: float = 80.0
    sharpen: str = "auto"
    blur_threshold: float = 120.0
    denoise: bool = True
    shadow_strength: float = 0.25
    background_color: tuple = field(default=None)

    def __post_init__(self):
        if self.mode not in ("studio", "crop"):
            raise ValueError("mode must be 'studio' or 'crop'")
        if self.aspect_ratio <= 0:
            raise ValueError("aspect_ratio must be positive")
        if self.sharpen not in ("auto", "always", "never"):
            raise ValueError("sharpen must be 'auto', 'always' or 'never'")
        for name in ("bg_brightness", "silver_strength", "shadow_strength"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if not 0.0 <= self.margin <= 0.45:
            raise ValueError("margin must be between 0 and 0.45")
