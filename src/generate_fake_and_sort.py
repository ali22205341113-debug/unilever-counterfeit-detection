import random
import shutil
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter
from config import DATA_RAW_DIR, ROOT_DIR, SEED

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def perturb_image(img: Image.Image, rng: random.Random) -> Image.Image:
    out = img.convert("RGB")

    # 1. Slight rotation (-12 to +12 deg)
    angle = rng.uniform(-12.0, 12.0)
    out = out.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(240, 240, 240))

    # 2. Slight zoom / crop & resize back
    w, h = out.size
    crop_ratio = rng.uniform(0.86, 0.96)
    cw, ch = int(w * crop_ratio), int(h * crop_ratio)
    left = rng.randint(0, max(0, w - cw))
    top = rng.randint(0, max(0, h - ch))
    out = out.crop((left, top, left + cw, top + ch)).resize((w, h), Image.Resampling.LANCZOS)

    # 3. Color / brightness / contrast shift
    out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.80, 1.22))
    out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.80, 1.25))
    out = ImageEnhance.Color(out).enhance(rng.uniform(0.75, 1.25))

    # 4. Slight defocus / blur
    if rng.random() < 0.7:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.1)))

    return out


def main(variants_per_real: int = 1) -> None:
    rng = random.Random(SEED)

    real_src_dir = DATA_RAW_DIR / "genuine"
    fake_src_dir = DATA_RAW_DIR / "counterfeit"

    synth_fake_dir = ROOT_DIR / "data" / "synthetic_fake"
    out_real_dir = ROOT_DIR / "data" / "sorted_output" / "real"
    out_fake_dir = ROOT_DIR / "data" / "sorted_output" / "fake"

    for d in [synth_fake_dir, out_real_dir, out_fake_dir]:
        d.mkdir(parents=True, exist_ok=True)

    real_files = sorted(
        [f for f in real_src_dir.iterdir() if f.is_file() and f.suffix.lower() in VALID_EXTS],
        key=lambda p: p.name.lower(),
    )

    synth_count = 0
    for idx, rf in enumerate(real_files, start=1):
        with Image.open(rf) as im:
            base_img = im.convert("RGB")
        for v in range(1, variants_per_real + 1):
            gen_img = perturb_image(base_img, rng)
            gen_name = f"synth_fake_{idx:03d}_v{v}_{rf.stem}.jpg"
            gen_path = synth_fake_dir / gen_name
            gen_img.save(gen_path, format="JPEG", quality=90)
            synth_count += 1

        # Save original real image into sorted_output/real
        shutil.copy2(rf, out_real_dir / rf.name)

    # Copy existing counterfeit images into sorted_output/fake
    existing_fake_count = 0
    if fake_src_dir.exists():
        for cf in sorted(fake_src_dir.iterdir(), key=lambda p: p.name.lower()):
            if cf.is_file() and cf.suffix.lower() in VALID_EXTS:
                shutil.copy2(cf, out_fake_dir / cf.name)
                existing_fake_count += 1

    # Copy synthetic fake images into sorted_output/fake
    for sf in sorted(synth_fake_dir.iterdir(), key=lambda p: p.name.lower()):
        if sf.is_file() and sf.suffix.lower() in VALID_EXTS:
            shutil.copy2(sf, out_fake_dir / sf.name)

    final_real = len([f for f in out_real_dir.iterdir() if f.is_file()])
    final_fake = len([f for f in out_fake_dir.iterdir() if f.is_file()])

    print(f"Generated synthetic fake images in {synth_fake_dir}: {synth_count}")
    print(f"Existing counterfeit copied: {existing_fake_count}")
    print(f"Final sorted_output\\real count: {final_real}")
    print(f"Final sorted_output\\fake count: {final_fake}")


if __name__ == "__main__":
    main(variants_per_real=1)
