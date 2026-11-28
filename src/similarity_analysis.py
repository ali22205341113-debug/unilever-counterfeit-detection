import argparse
import csv
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import timm

from config import CHECKPOINT_DIR, METRICS_DIR
from dataset import create_dataloaders, IDX_TO_CLASS


@torch.no_grad()
def extract_embeddings(model, loader, device):
    model.eval()
    feats, labels, paths = [], [], []
    for x, y, p in loader:
        x = x.to(device)
        emb = model.forward_features(x)
        emb = model.forward_head(emb, pre_logits=True)
        emb = F.normalize(emb, dim=1)
        feats.append(emb.cpu().numpy())
        labels.extend(y.numpy())
        paths.extend(p)
    return np.vstack(feats), np.array(labels), paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="resnet50")
    parser.add_argument("--checkpoint", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, _, test_loader, _ = create_dataloaders()

    ckpt_path = Path(args.checkpoint) if args.checkpoint else (CHECKPOINT_DIR / f"best_{args.model}_classifier.pt")
    ckpt = torch.load(ckpt_path, map_location=device)
    model_name = ckpt.get("model_name", args.model)

    model = timm.create_model(model_name, pretrained=False, num_classes=2).to(device)
    model.load_state_dict(ckpt["state_dict"])

    train_emb, train_lbl, train_paths = extract_embeddings(model, train_loader, device)
    test_emb, test_lbl, test_paths = extract_embeddings(model, test_loader, device)

    genuine_mask = train_lbl == 1
    genuine_emb = train_emb[genuine_mask]
    genuine_paths = [p for p, m in zip(train_paths, genuine_mask) if m]

    # Prototype = mean normalized embedding of genuine training images
    proto = genuine_emb.mean(axis=0, keepdims=True)
    proto = proto / np.maximum(np.linalg.norm(proto, axis=1, keepdims=True), 1e-12)

    proto_sims = (test_emb @ proto.T).squeeze(1)
    pair_sims = test_emb @ genuine_emb.T  # shape: [N_test, N_genuine_train]
    max_sims = pair_sims.max(axis=1)
    best_idx = pair_sims.argmax(axis=1)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = METRICS_DIR / f"{model_name}_similarity_scores.csv"

    with out_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow([
            "test_file", "true_label", "proto_cosine_sim",
            "max_genuine_cosine_sim", "nearest_genuine_ref"
        ])
        for i, p_str in enumerate(test_paths):
            writer.writerow([
                p_str,
                IDX_TO_CLASS[int(test_lbl[i])],
                round(float(proto_sims[i]), 4),
                round(float(max_sims[i]), 4),
                genuine_paths[int(best_idx[i])],
            ])

    fake_proto = proto_sims[test_lbl == 0]
    real_proto = proto_sims[test_lbl == 1]
    print("=== VISUAL SIMILARITY ANALYSIS ===")
    print(f"Genuine test mean prototype similarity    : {real_proto.mean():.4f} (min={real_proto.min():.4f})")
    print(f"Counterfeit test mean prototype similarity: {fake_proto.mean():.4f} (max={fake_proto.max():.4f})")
    print(f"Saved similarity report to: {out_csv}")


if __name__ == "__main__":
    main()
