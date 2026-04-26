from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms


DEFAULT_CLASS_NAMES = ["defect", "normal"]
DEFAULT_IMAGE_SIZE = 224
MODEL_PATH = Path("models/fabric_defect_model.pt")


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]


def build_model(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Create a small transfer-learning model suitable for demo datasets."""
    weights = None
    if pretrained:
        try:
            weights = models.MobileNet_V3_Small_Weights.DEFAULT
        except AttributeError:
            weights = None

    try:
        model = models.mobilenet_v3_small(weights=weights)
    except TypeError:
        model = models.mobilenet_v3_small(pretrained=pretrained)

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def get_inference_transform(image_size: int = DEFAULT_IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def get_training_transform(image_size: int = DEFAULT_IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(degrees=8),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.08),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def load_model(
    model_path: Union[str, Path] = MODEL_PATH,
    device: Optional[Union[torch.device, str]] = None,
) -> tuple[nn.Module, list[str], int]:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(model_path, map_location=device)
    class_names = checkpoint.get("class_names", DEFAULT_CLASS_NAMES)
    image_size = int(checkpoint.get("image_size", DEFAULT_IMAGE_SIZE))

    model = build_model(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, class_names, image_size


@torch.inference_mode()
def predict_image(
    model: nn.Module,
    image: Image.Image,
    class_names: list[str],
    image_size: int = DEFAULT_IMAGE_SIZE,
    device: Optional[Union[torch.device, str]] = None,
) -> Prediction:
    device = torch.device(device or next(model.parameters()).device)
    transform = get_inference_transform(image_size)
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    probabilities_tensor = torch.softmax(model(tensor), dim=1).squeeze(0).cpu()

    probabilities = {
        class_name: float(probabilities_tensor[index])
        for index, class_name in enumerate(class_names)
    }
    best_index = int(probabilities_tensor.argmax())

    return Prediction(
        label=class_names[best_index],
        confidence=float(probabilities_tensor[best_index]),
        probabilities=probabilities,
    )


def get_defect_class_indices(class_names: list[str]) -> list[int]:
    explicit_defect_indices = [
        index
        for index, class_name in enumerate(class_names)
        if "defect" in class_name.lower()
    ]
    if explicit_defect_indices:
        return explicit_defect_indices

    non_normal_indices = [
        index
        for index, class_name in enumerate(class_names)
        if "normal" not in class_name.lower()
    ]
    return non_normal_indices or [0]


def get_defect_class_index(class_names: list[str]) -> int:
    return get_defect_class_indices(class_names)[0]
