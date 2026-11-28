import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import timm

from config import CHECKPOINT_DIR
from dataset import create_dataloaders, IDX_TO_CLASS


def colorize_jet(norm_map: np.ndarray) -> np.ndarray:
    """Convert [0, 1] 2D map into RGB jet-like heatmap without extra dependencies."""
    x = np.clip(norm_map, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def denormalize_img(tensor_chw: torch.Tensor) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    img = tensor_chw.detach().cpu().numpy() * std + mean
    img = np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)
    return np.transpose(img, (1, 2, 0))


class ResNetGradCAM:
    def __init__(self, model):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer = model.layer4[-1]
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inp, out):
        self.activations = out

    def _backward_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]

    def generate(self, x: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.zero_grad()
        logits = self.model(x)
        score = logits[:, class_idx].sum()
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=False)
        cam = F.relu(cam)[0].detach().cpu().numpy()
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="resnet50")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--num-per-class", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader, _ = create_dataloaders()

    ckpt_path = Path(args.checkpoint) if args.checkpoint else (CHECKPOINT_DIR / f"best_{args.model}_classifier.pt")
    ckpt = torch.load(ckpt_path, map_location=device)
    model_name = ckpt.get("model_name", args.model)

    model = timm.create_model(model_name, pretrained=False, num_classes=2).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    gradcam = ResNetGradCAM(model)
    outputs_dir = CHECKPOINT_DIR.parent
    out_dir = outputs_dir / "gradcam"
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_per_cls = {0: 0, 1: 0}
    for x, y, paths in test_loader:
        for i in range(x.size(0)):
            lbl = int(y[i].item())
            if saved_per_cls[lbl] >= args.num_per_class:
                continue

            inp = x[i : i + 1].to(device)
            with torch.no_grad():
                logits = model(inp)
                pred_idx = int(torch.argmax(logits, dim=1).item())

            cam_small = gradcam.generate(inp, pred_idx)
            orig_rgb = denormalize_img(x[i])
            h, w, _ = orig_rgb.shape
            cam_resized = np.array(
                Image.fromarray((cam_small * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR),
                dtype=np.float32,
            ) / 255.0

            heat_rgb = colorize_jet(cam_resized)
            overlay = np.clip(0.55 * orig_rgb + 0.45 * heat_rgb, 0, 255).astype(np.uint8)

            panel = np.concatenate([orig_rgb, heat_rgb, overlay], axis=1)
            stem = Path(paths[i]).stem
            out_name = f"true_{IDX_TO_CLASS[lbl]}__pred_{IDX_TO_CLASS[pred_idx]}__{stem}.png"
            Image.fromarray(panel).save(out_dir / out_name)
            saved_per_cls[lbl] += 1

        if all(v >= args.num_per_class for v in saved_per_cls.values()):
            break

    print(f"Saved Grad-CAM panels to: {out_dir}")


if __name__ == "__main__":
    main()
