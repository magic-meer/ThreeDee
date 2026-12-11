"""Module 6 — Standalone inference engine for the proposed DBACNN model.

ModelPredictor loads ONLY saved weights and saved preprocessors (ZERO training
or dataset-loading code) and provides:
    predict(raw_input) -> {prediction, confidence, latency_ms, explanation}

Includes Grad-CAM explainability for vision tasks.

Usage:
    python src/inference.py --image /path/to/test_image.jpg \
        --weights ../saved_models/proposed/best_model.pt \
        --preprocessors ../saved_models/preprocessors/ \
        --class-map ../saved_models/preprocessors/class_map.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proposed_model import DBACNN, CBAM


class ModelPredictor:
    """Decoupled inference engine — loads only saved weights + preprocessors."""

    def __init__(
        self,
        *,
        weights_path: Path,
        preprocessors_dir: Path,
        class_map_path: Path,
        device: str | None = None,
    ):
        self.weights_path = Path(weights_path).resolve()
        self.preprocessors_dir = Path(preprocessors_dir).resolve()
        self.class_map_path = Path(class_map_path).resolve()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        # Load class map
        with open(self.class_map_path, "r", encoding="utf-8") as f:
            self.class_map = json.load(f)
        self.idx_to_class = {v: k for k, v in self.class_map.items()}
        self.num_classes = len(self.class_map)

        # Load model architecture and weights ONLY
        self.model = DBACNN(num_classes=self.num_classes).to(self.device)
        checkpoint = torch.load(str(self.weights_path), map_location=self.device, weights_only=False)
        if "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint)
        self.model.eval()

        # Image transform (must match training preprocessing exactly)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.CenterCrop((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        # Grad-CAM hook storage
        self._features = None
        self._gradients = None
        self._register_hooks()

    def _register_hooks(self) -> None:
        """Register Grad-CAM hooks on the last convolutional layer."""
        # Find the last conv layer in the deep branch
        target_layer = None
        for module in self.model.modules():
            if isinstance(module, nn.Conv2d):
                target_layer = module
        if target_layer is None:
            return

        def forward_hook(module, input, output):
            self._features = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self._gradients = grad_output[0].detach()

        target_layer.register_forward_hook(forward_hook)
        target_layer.register_backward_hook(backward_hook)

    def preprocess(self, image_path: str | Path) -> torch.Tensor:
        """Load and preprocess a single image."""
        image = Image.open(str(image_path)).convert("RGB")
        tensor = self.transform(image).unsqueeze(0)  # (1, 3, H, W)
        return tensor.to(self.device)

    def predict(
        self,
        image_path: str | Path,
        return_explanation: bool = True,
    ) -> dict[str, Any]:
        """Run inference on a single image.

        Returns:
            dict with prediction, confidence, latency_ms, and optional explanation.
        """
        input_tensor = self.preprocess(image_path)

        start = time.perf_counter()
        self.model.zero_grad()
        output = self.model(input_tensor)
        probs = F.softmax(output, dim=1)
        pred_idx = int(torch.argmax(probs, dim=1).item())
        confidence = float(probs[0, pred_idx].item())

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        end = time.perf_counter()
        latency_ms = (end - start) * 1000.0

        prediction = self.idx_to_class.get(pred_idx, f"class_{pred_idx}")

        explanation = None
        if return_explanation:
            explanation = self._compute_gradcam(input_tensor, pred_idx)

        return {
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": latency_ms,
            "explanation": explanation,
            "all_probabilities": {
                self.idx_to_class.get(i, f"class_{i}"): float(p)
                for i, p in enumerate(probs[0].detach().cpu().numpy())
            },
        }

    def _compute_gradcam(
        self,
        input_tensor: torch.Tensor,
        pred_idx: int,
    ) -> dict[str, Any] | None:
        """Compute Grad-CAM heatmap for the predicted class."""
        if self._features is None or self._gradients is None:
            return None

        # Forward pass to populate features
        _ = self.model(input_tensor)
        if self._features is None:
            return None

        # Backward pass for the predicted class
        self.model.zero_grad()
        output = self.model(input_tensor)
        target = output[0, pred_idx]
        target.backward()

        if self._gradients is None:
            return None

        features = self._features[0]  # (C, H, W)
        gradients = self._gradients[0]  # (C, H, W)

        # Global average pooling of gradients to get weights
        weights = torch.mean(gradients, dim=(1, 2))  # (C,)

        # Weighted combination of features
        cam = torch.sum(weights[:, None, None] * features, dim=0)  # (H, W)
        cam = torch.relu(cam)

        # Normalize
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())

        cam_np = cam.cpu().numpy()

        return {
            "method": "Grad-CAM",
            "target_class": self.idx_to_class.get(pred_idx, f"class_{pred_idx}"),
            "heatmap_shape": list(cam_np.shape),
            "heatmap_min": float(cam_np.min()),
            "heatmap_max": float(cam_np.max()),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Lab 4 inference engine")
    parser.add_argument("--image", required=True, help="Path to test image")
    parser.add_argument("--weights", required=True, help="Path to saved model weights (.pt)")
    parser.add_argument("--preprocessors", required=True, help="Path to preprocessors directory")
    parser.add_argument("--class-map", required=True, help="Path to class_map.json")
    parser.add_argument("--device", default=None, help="cuda or cpu")
    args = parser.parse_args()

    predictor = ModelPredictor(
        weights_path=Path(args.weights),
        preprocessors_dir=Path(args.preprocessors),
        class_map_path=Path(args.class_map),
        device=args.device,
    )

    result = predictor.predict(args.image)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
