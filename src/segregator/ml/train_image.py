"""PyTorch MobileNetV3-Small training and ONNX export for waste image classification."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from segregator.data.collector import SampleRecord


def train_and_export_image_model(
    train_records: list[SampleRecord],
    dataset_dir: str | Path,
    classes: list[str],
    output_onnx_path: str | Path = "models/image_classifier.onnx",
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 1e-3,
    img_size: int = 224,
) -> Path:
    """Train MobileNetV3-Small on collected images and export to ONNX."""
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch and torchvision are required for image training. "
            "Install with: pip install .[train]"
        ) from exc

    ds_dir = Path(dataset_dir)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    images: list[np.ndarray] = []
    labels: list[int] = []
    for rec in train_records:
        if rec.label not in class_to_idx:
            continue
        img = cv2.imread(str(ds_dir / rec.image_path))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (img_size, img_size))
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        images.append(img)
        labels.append(class_to_idx[rec.label])

    if not images:
        raise ValueError("No valid training images found.")

    X_t = torch.from_numpy(np.stack(images))
    y_t = torch.tensor(labels, dtype=torch.long)
    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=True)

    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    model.to("cpu")
    out_path = Path(output_onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, img_size, img_size)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=14,
    )
    return out_path
