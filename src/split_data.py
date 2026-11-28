import csv
import random
import shutil
from pathlib import Path
from config import DATA_RAW_DIR, DATA_SPLITS_DIR, METRICS_DIR, SEED

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def infer_product(filename: str) -> str:
    low = filename.lower()
    if low.startswith("dove_"):
        return "Dove"
    if low.startswith("closeup_"):
        return "Close_Up"
    if low.startswith("ponds_"):
        return "Ponds"
    if low.startswith("pepsodent_") or low.startswith("pepsoudent_"):
        return "Pepsodent"
    return "Unknown"


def split_class_files(files: list[Path], rng: random.Random) -> dict[str, list[Path]]:
    files_copy = list(files)
    rng.shuffle(files_copy)
    n = len(files_copy)
    n_train = int(round(n * 0.70))
    n_val = int(round(n * 0.15))
    n_train = min(n_train, n)
    n_val = min(n_val, n - n_train)

    return {
        "train": files_copy[:n_train],
        "val": files_copy[n_train : n_train + n_val],
        "test": files_copy[n_train + n_val :],
    }


def main() -> None:
    rng = random.Random(SEED)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_rows = []

    for cls_name in ["genuine", "counterfeit"]:
        cls_dir = DATA_RAW_DIR / cls_name
        if not cls_dir.exists():
            continue

        files = sorted(
            [f for f in cls_dir.iterdir() if f.is_file() and f.suffix.lower() in VALID_EXTS],
            key=lambda p: p.name.lower(),
        )
        splits = split_class_files(files, rng)

        for split_name, split_files in splits.items():
            out_dir = DATA_SPLITS_DIR / split_name / cls_name
            out_dir.mkdir(parents=True, exist_ok=True)
            for src_file in split_files:
                dst_file = out_dir / src_file.name
                shutil.copy2(src_file, dst_file)
                manifest_rows.append(
                    {
                        "filename": src_file.name,
                        "product": infer_product(src_file.name),
                        "label": cls_name,
                        "split": split_name,
                        "split_path": str(dst_file),
                    }
                )

        print(
            f"{cls_name}: total={len(files)} -> "
            f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}"
        )

    manifest_path = METRICS_DIR / "splits_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(
            fp, fieldnames=["filename", "product", "label", "split", "split_path"]
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Saved manifest to: {manifest_path}")


if __name__ == "__main__":
    main()
