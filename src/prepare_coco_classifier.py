from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from PIL import Image


SPLIT_MAP = {
    "train": "train",
    "valid": "val",
    "val": "val",
    "test": "test",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a Roboflow COCO export into ImageFolder classifier data."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("Fabric Defect Dataset.v3i.coco"),
        help="Folder containing train/valid/test COCO exports.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/coco_classifier"),
        help="Output folder for train/val/test class folders.",
    )
    parser.add_argument(
        "--crop-boxes",
        action="store_true",
        help="Save bounding-box crops instead of whole images.",
    )
    parser.add_argument(
        "--include-supercategory",
        action="store_true",
        help="Include category id 0, usually the Roboflow project/supercategory.",
    )
    return parser.parse_args()


def safe_class_name(name: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in name).strip("_")


def load_coco(annotation_path: Path) -> dict[str, Any]:
    with annotation_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def group_annotations_by_image(coco: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in coco.get("annotations", []):
        grouped[int(annotation["image_id"])].append(annotation)
    return grouped


def choose_largest_annotation(
    annotations: list[dict[str, Any]],
    category_names: dict[int, str],
    include_supercategory: bool,
) -> Optional[dict[str, Any]]:
    candidates = [
        annotation
        for annotation in annotations
        if include_supercategory or int(annotation["category_id"]) != 0
    ]
    candidates = [
        annotation
        for annotation in candidates
        if int(annotation["category_id"]) in category_names
    ]
    if not candidates:
        return None

    return max(candidates, key=lambda annotation: float(annotation.get("area", 0.0)))


def copy_whole_image(source_image: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_image, destination)


def save_bbox_crop(source_image: Path, destination: Path, bbox: list[float]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    image = Image.open(source_image).convert("RGB")
    x, y, width, height = bbox
    left = max(0, int(round(x)))
    top = max(0, int(round(y)))
    right = min(image.width, int(round(x + width)))
    bottom = min(image.height, int(round(y + height)))
    if right <= left or bottom <= top:
        return

    image.crop((left, top, right, bottom)).save(destination)


def convert_split(
    source_root: Path,
    output_root: Path,
    source_split: str,
    output_split: str,
    crop_boxes: bool,
    include_supercategory: bool,
) -> tuple[int, int]:
    split_dir = source_root / source_split
    annotation_path = split_dir / "_annotations.coco.json"
    if not annotation_path.exists():
        return 0, 0

    coco = load_coco(annotation_path)
    category_names = {
        int(category["id"]): safe_class_name(category["name"])
        for category in coco.get("categories", [])
        if include_supercategory or int(category["id"]) != 0
    }
    annotations_by_image = group_annotations_by_image(coco)

    written = 0
    skipped = 0
    for image_record in coco.get("images", []):
        image_id = int(image_record["id"])
        source_image = split_dir / image_record["file_name"]
        annotation = choose_largest_annotation(
            annotations_by_image.get(image_id, []),
            category_names,
            include_supercategory,
        )

        if annotation is None or not source_image.exists():
            skipped += 1
            continue

        class_name = category_names[int(annotation["category_id"])]
        destination = output_root / output_split / class_name / image_record["file_name"]
        if crop_boxes:
            destination = destination.with_name(f"{destination.stem}_crop{destination.suffix}")
            save_bbox_crop(source_image, destination, annotation["bbox"])
        else:
            copy_whole_image(source_image, destination)
        written += 1

    return written, skipped


def main() -> None:
    args = parse_args()
    total_written = 0
    total_skipped = 0

    for source_split, output_split in SPLIT_MAP.items():
        written, skipped = convert_split(
            args.source,
            args.output,
            source_split,
            output_split,
            args.crop_boxes,
            args.include_supercategory,
        )
        if written or skipped:
            print(
                f"{source_split} -> {output_split}: "
                f"wrote {written} images, skipped {skipped}"
            )
        total_written += written
        total_skipped += skipped

    print(f"Done. Wrote {total_written} images to {args.output}. Skipped {total_skipped}.")
    print(f"Train with: python src/train.py --data-dir {args.output}")


if __name__ == "__main__":
    main()
