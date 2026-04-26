from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Optional

import torch
from model import (
    DEFAULT_IMAGE_SIZE,
    MODEL_PATH,
    build_model,
    get_inference_transform,
    get_training_transform,
)
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import ImageFolder


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class MappedImageFolder(Dataset):
    def __init__(
        self,
        root: Path,
        class_to_idx: dict[str, int],
        transform: torch.nn.Module,
    ) -> None:
        self.dataset = ImageFolder(root, transform=transform)
        self.class_to_idx = class_to_idx
        unknown_classes = sorted(set(self.dataset.classes) - set(class_to_idx))
        if unknown_classes:
            raise ValueError(f"Unknown validation classes: {unknown_classes}")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image, local_target = self.dataset[index]
        class_name = self.dataset.classes[local_target]
        return image, self.class_to_idx[class_name]


def count_images(folder: Path) -> int:
    if not folder.exists():
        return 0

    return sum(
        1
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a simple fabric defect classifier.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def split_train_validation(
    train_dir: Path,
    image_size: int,
    val_split: float,
    seed: int,
) -> tuple[Subset, Subset, list[str]]:
    train_dataset = ImageFolder(train_dir, transform=get_training_transform(image_size))
    val_dataset = ImageFolder(train_dir, transform=get_inference_transform(image_size))

    total_images = len(train_dataset)
    if total_images < 2:
        raise ValueError("Add at least two training images before training.")

    indices = list(range(total_images))
    random.Random(seed).shuffle(indices)

    val_count = max(1, int(total_images * val_split))
    train_count = total_images - val_count
    if train_count < 1:
        raise ValueError("Add more images so both train and validation splits are non-empty.")

    val_indices = indices[:val_count]
    train_indices = indices[val_count:]

    return (
        Subset(train_dataset, train_indices),
        Subset(val_dataset, val_indices),
        train_dataset.classes,
    )


def load_datasets(
    data_dir: Path,
    image_size: int,
    val_split: float,
    seed: int,
) -> tuple[torch.utils.data.Dataset, torch.utils.data.Dataset, list[str]]:
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"

    if count_images(train_dir) == 0:
        raise FileNotFoundError(
            "No training images found. Add images under data/train/normal and data/train/defect."
        )

    if count_images(val_dir) > 0:
        train_dataset = ImageFolder(train_dir, transform=get_training_transform(image_size))
        val_dataset = MappedImageFolder(
            val_dir,
            train_dataset.class_to_idx,
            get_inference_transform(image_size),
        )
        return train_dataset, val_dataset, train_dataset.classes

    return split_train_validation(train_dir, image_size, val_split, seed)


def freeze_backbone(model: nn.Module) -> None:
    for parameter in model.features.parameters():
        parameter.requires_grad = False


def run_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[optim.Optimizer] = None,
) -> tuple[float, float]:
    is_training = optimizer is not None
    model.train(is_training)

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for images, labels in data_loader:
        images = images.to(device)
        labels = labels.to(device)

        if is_training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_training):
            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_training:
                loss.backward()
                optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (outputs.argmax(dim=1) == labels).sum().item()
        total_examples += batch_size

    return total_loss / total_examples, total_correct / total_examples


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset, val_dataset, class_names = load_datasets(
        args.data_dir,
        args.image_size,
        args.val_split,
        args.seed,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
    )

    model = build_model(
        num_classes=len(class_names),
        pretrained=not args.no_pretrained,
    ).to(device)

    if args.freeze_backbone:
        freeze_backbone(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
    )

    best_val_accuracy = 0.0
    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Classes: {class_names}")
    print(f"Training images: {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")
    print(f"Device: {device}")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
        )
        val_loss, val_accuracy = run_epoch(
            model,
            val_loader,
            criterion,
            device,
        )

        print(
            f"Epoch {epoch:02d}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_accuracy:.3f} "
            f"val_loss={val_loss:.4f} val_acc={val_accuracy:.3f}"
        )

        if val_accuracy >= best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "image_size": args.image_size,
                    "best_val_accuracy": best_val_accuracy,
                },
                args.output,
            )
            print(f"Saved best model to {args.output}")

    print(f"Best validation accuracy: {best_val_accuracy:.3f}")


if __name__ == "__main__":
    main()
