from pathlib import Path
from PIL import Image
from config import DATA_RAW_DIR

VALID_EXTS = {'.jpg', '.jpeg', '.png', '.webp'}

def main():
    for cls_dir in sorted(DATA_RAW_DIR.iterdir()):
        if not cls_dir.is_dir():
            continue
        total = valid = 0
        bad = []
        for f in cls_dir.iterdir():
            if f.suffix.lower() not in VALID_EXTS:
                continue
            total += 1
            try:
                with Image.open(f) as im:
                    im.verify()
                valid += 1
            except Exception as e:
                bad.append((f.name, str(e)))
        print(f'{cls_dir.name}: total={total}, valid={valid}, corrupted={len(bad)}')
        for name, err in bad:
            print(f'  [BAD] {name}: {err}')

if __name__ == '__main__':
    main()

