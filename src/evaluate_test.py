import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import timm

from config import CHECKPOINT_DIR, METRICS_DIR
from dataset import create_dataloaders, IDX_TO_CLASS


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="resnet50")
    parser.add_argument("--checkpoint", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader, _ = create_dataloaders()

    ckpt_path = Path(args.checkpoint) if args.checkpoint else (CHECKPOINT_DIR / f"best_{args.model}_classifier.pt")
    ckpt = torch.load(ckpt_path, map_location=device)
    model_name = ckpt.get("model_name", args.model)

    model = timm.create_model(model_name, pretrained=False, num_classes=2).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    probs_fake, preds, targets, paths = [], [], [], []
    for x, y, p in test_loader:
        x = x.to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[:, 0].cpu().numpy()  # class 0 = counterfeit
        pred_cls = torch.argmax(logits, dim=1).cpu().numpy()

        probs_fake.extend(probs)
        preds.extend(pred_cls)
        targets.extend(y.numpy())
        paths.extend(p)

    targets_np = np.array(targets)
    preds_np = np.array(preds)
    probs_fake_np = np.array(probs_fake)

    # For ROC-AUC, genuine=1 probability is (1 - prob_fake)
    auc = roc_auc_score(targets_np, 1.0 - probs_fake_np) if len(np.unique(targets_np)) > 1 else float("nan")
    acc = accuracy_score(targets_np, preds_np)
    macro_f1 = f1_score(targets_np, preds_np, average="macro", zero_division=0)
    fake_f1 = f1_score(targets_np, preds_np, pos_label=0, average="binary", zero_division=0)
    fake_prec = precision_score(targets_np, preds_np, pos_label=0, average="binary", zero_division=0)
    fake_rec = recall_score(targets_np, preds_np, pos_label=0, average="binary", zero_division=0)
    cm = confusion_matrix(targets_np, preds_np, labels=[0, 1])  # rows/cols: [counterfeit, genuine]

    print("=== TEST SET EVALUATION ===")
    print(f"Checkpoint : {ckpt_path}")
    print(f"Accuracy   : {acc:.4f}")
    print(f"Macro F1   : {macro_f1:.4f}")
    print(f"Fake F1    : {fake_f1:.4f} (Precision={fake_prec:.4f}, Recall={fake_rec:.4f})")
    print(f"ROC-AUC    : {auc:.4f}")
    print("Confusion Matrix [rows=true, cols=pred] order=[counterfeit, genuine]:")
    print(cm)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = METRICS_DIR / f"{model_name}_test_predictions.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["filepath", "true_label", "pred_label", "prob_counterfeit", "correct"])
        for fp_str, t, pr, pf in zip(paths, targets_np, preds_np, probs_fake_np):
            writer.writerow([fp_str, IDX_TO_CLASS[int(t)], IDX_TO_CLASS[int(pr)], round(float(pf), 4), int(t == pr)])

    print(f"Saved test predictions to: {out_csv}")


if __name__ == "__main__":
    main()
