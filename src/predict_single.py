import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import timm

from config import CHECKPOINT_DIR
from dataset import get_transforms, IDX_TO_CLASS, create_dataloaders


@torch.no_grad()
def get_embedding(model, tensor_x, device):
    emb = model.forward_features(tensor_x)
    emb = model.forward_head(emb, pre_logits=True)
    emb = F.normalize(emb, dim=1)
    return emb.cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--model", type=str, default="resnet50")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = CHECKPOINT_DIR / f"best_{args.model}_classifier.pt"
    ckpt = torch.load(ckpt_path, map_location=device)
    model_name = ckpt.get("model_name", args.model)

    model = timm.create_model(model_name, pretrained=False, num_classes=2).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # Build genuine prototype from train split
    train_loader, _, _, _ = create_dataloaders()
    gen_embs = []
    with torch.no_grad():
        for x, y, _ in train_loader:
            mask = (y == 1)
            if mask.any():
                gen_embs.append(get_embedding(model, x[mask].to(device), device))
    gen_embs = np.vstack(gen_embs)
    proto = gen_embs.mean(axis=0, keepdims=True)
    proto = proto / np.maximum(np.linalg.norm(proto, axis=1, keepdims=True), 1e-12)

    tfm = get_transforms("test")
    with Image.open(args.image) as im:
        rgb = im.convert("RGB")
    x_in = tfm(rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x_in)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        pred_idx = int(np.argmax(probs))
        q_emb = get_embedding(model, x_in, device)
        sim = float((q_emb @ proto.T)[0, 0])

    print(f"Image              : {args.image}")
    print(f"Predicted Class    : {IDX_TO_CLASS[pred_idx]}")
    print(f"Prob (counterfeit) : {probs[0]:.4f}")
    print(f"Prob (genuine)     : {probs[1]:.4f}")
    print(f"Prototype CosineSim: {sim:.4f}")


if __name__ == "__main__":
    main()
