from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from config import DATA_SPLITS_DIR, IMG_SIZE, BATCH_SIZE

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
CLASS_TO_IDX = {"counterfeit": 0, "genuine": 1}
IDX_TO_CLASS = {0: "counterfeit", 1: "genuine"}


def get_transforms(split: str):
    if split == "train":
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class UnileverProductDataset(Dataset):
    def __init__(self, split: str, transform=None):
        self.split = split
        self.transform = transform if transform is not None else get_transforms(split)
        self.samples: list[tuple[Path, int]] = []

        for cls_name, label_idx in CLASS_TO_IDX.items():
            cls_dir = DATA_SPLITS_DIR / split / cls_name
            if not cls_dir.exists():
                continue
            for p in sorted(cls_dir.iterdir(), key=lambda x: x.name.lower()):
                if p.is_file() and p.suffix.lower() in VALID_EXTS:
                    self.samples.append((p, label_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label, str(img_path)


def create_dataloaders(batch_size: int = BATCH_SIZE):
    train_ds = UnileverProductDataset("train")
    val_ds = UnileverProductDataset("val")
    test_ds = UnileverProductDataset("test")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader, train_ds


if __name__ == "__main__":
    tr_loader, va_loader, te_loader, tr_ds = create_dataloaders()
    print(f"Train samples: {len(tr_loader.dataset)} | Val: {len(va_loader.dataset)} | Test: {len(te_loader.dataset)}")
    x, y, paths = next(iter(tr_loader))
    print(f"Batch tensor shape: {x.shape}, labels shape: {y.shape}")
