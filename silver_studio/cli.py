import argparse

from .config import StudioConfig
from .pipeline import process_file


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="silver-studio",
        description="استودیوی هوشمند عکس محصول نقره: ماسک، پس‌زمینه، تصحیح رنگ نقره، رفع تاری و کادربندی",
    )
    p.add_argument("input", help="مسیر تصویر ورودی")
    p.add_argument("output", help="مسیر تصویر خروجی (jpg/png)")
    p.add_argument("--mode", choices=["studio", "crop"], default="studio",
                   help="studio = پایپ‌لاین کامل، crop = فقط کراپ بدون تغییر رنگ و کیفیت")
    p.add_argument("--aspect", default="1:1",
                   help="نسبت ابعاد کادر در حالت crop، مثل 1:1 یا 16:9 یا 4:3")
    p.add_argument("--margin", type=float, default=0.10,
                   help="فاصله‌ی محصول تا کادر، کسری از ضلع کادر (پیش‌فرض 0.10 = ۱۰٪ از هر طرف)")
    p.add_argument("--size", type=int, default=1600, help="ضلع کادر خروجی بر حسب پیکسل")
    p.add_argument("--bg-brightness", type=float, default=0.65,
                   help="میزان روشن‌کردن پس‌زمینه 0..1")
    p.add_argument("--bg-target-l", type=float, default=248.0,
                   help="روشنایی هدف پس‌زمینه در Lab (0..255)")
    p.add_argument("--silver-strength", type=float, default=0.85,
                   help="شدت تصحیح رنگ نقره 0..1")
    p.add_argument("--gem-sat-threshold", type=float, default=80.0,
                   help="آستانه‌ی اشباع برای تشخیص نگین رنگی (0..255)")
    p.add_argument("--sharpen", choices=["auto", "always", "never"], default="auto",
                   help="auto = فقط در صورت تاری")
    p.add_argument("--blur-threshold", type=float, default=120.0,
                   help="آستانه‌ی تاری برای حالت auto")
    p.add_argument("--no-denoise", action="store_true", help="غیرفعال‌کردن دونواز")
    p.add_argument("--no-shadow", action="store_true", help="حذف سایه‌ی تماس")
    return p


def config_from_args(args: argparse.ArgumentParser) -> StudioConfig:
    aw, ah = (float(v) for v in args.aspect.split(":"))
    return StudioConfig(
        mode=args.mode,
        aspect_ratio=aw / ah,
        output_size=args.size,
        margin=args.margin,
        bg_brightness=args.bg_brightness,
        bg_target_l=args.bg_target_l,
        silver_strength=args.silver_strength,
        gem_sat_threshold=args.gem_sat_threshold,
        sharpen=args.sharpen,
        blur_threshold=args.blur_threshold,
        denoise=not args.no_denoise,
        shadow_strength=0.0 if args.no_shadow else 0.25,
    )


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    stats = process_file(args.input, args.output, config_from_args(args))
    print(f"خروجی: {stats['output']}")
    print(f"معیار تاری: قبل={stats['blur_before']:.1f} بعد={stats['blur_after']:.1f}")


if __name__ == "__main__":
    main()
