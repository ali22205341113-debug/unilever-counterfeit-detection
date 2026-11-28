import argparse
import csv
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
import timm

from config import CHECKPOINT_DIR, METRICS_DIR, SEED
from dataset import create_dataloaders


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(train_ds, device: torch.device) -> torch.Tensor:
    labels = [lbl for _, lbl in train_ds.samples]
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    for x, y, _ in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)

        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(y.cpu().numpy())

    avg_loss = total_loss / max(len(loader.dataset), 1)
    acc = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    fake_f1 = f1_score(all_targets, all_preds, pos_label=0, average="binary", zero_division=0)
    prec = precision_score(all_targets, all_preds, pos_label=0, average="binary", zero_division=0)
    rec = recall_score(all_targets, all_preds, pos_label=0, average="binary", zero_division=0)
    return avg_loss, acc, macro_f1, fake_f1, prec, rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="resnet50")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    seed_everything(SEED)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Model: {args.model} | Epochs: {args.epochs}")

    train_loader, val_loader, _, train_ds = create_dataloaders()
    class_weights = compute_class_weights(train_ds, device)
    print(f"Class weights [counterfeit, genuine]: {class_weights.cpu().numpy().round(3)}")

    model = timm.create_model(args.model, pretrained=True, num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_macro_f1 = -1.0
    best_ckpt_path = CHECKPOINT_DIR / f"best_{args.model}_classifier.pt"
    history_path = METRICS_DIR / f"{args.model}_train_history.csv"

    with history_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow([
            "epoch", "train_loss", "val_loss", "val_acc",
            "val_macro_f1", "val_fake_f1", "val_fake_prec", "val_fake_rec"
        ])

        for epoch in range(1, args.epochs + 1):
            model.train()
            running_loss = 0.0
            for x, y, _ in train_loader:
                x = x.to(device)
                y = y.to(device)
                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * x.size(0)

            train_loss = running_loss / max(len(train_loader.dataset), 1)
            val_loss, val_acc, val_macro_f1, val_fake_f1, val_prec, val_rec = evaluate_loader(
                model, val_loader, criterion, device
            )

            writer.writerow([
                epoch, round(train_loss, 4), round(val_loss, 4), round(val_acc, 4),
                round(val_macro_f1, 4), round(val_fake_f1, 4), round(val_prec, 4), round(val_rec, 4)
            ])

            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val Macro F1: {val_macro_f1:.4f} | Fake F1: {val_fake_f1:.4f}"
            )

            if val_macro_f1 >= best_macro_f1:
                best_macro_f1 = val_macro_f1
                torch.save({
                    "epoch": epoch,
                    "model_name": args.model,
                    "state_dict": model.state_dict(),
                    "val_macro_f1": val_macro_f1,
                }, best_ckpt_path)

    print(f"Training complete. Best Val Macro F1: {best_macro_f1:.4f}")
    print(f"Best checkpoint saved at: {best_ckpt_path}")


if __name__ == "__main__":
    main()
