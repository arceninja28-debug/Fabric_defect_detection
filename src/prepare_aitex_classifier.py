from __future__ import annotations

import argparse
import random
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image


DEFECT_LABELS = {
    "000": "000_Normal",
    "002": "002_Broken_end",
    "006": "006_Broken_yarn",
    "010": "010_Broken_pick",
    "016": "016_Weft_curling",
    "019": "019_Fuzzyball",
    "022": "022_Cut_selvage",
    "023": "023_Crease",
    "025": "025_Warp_ball",
    "027": "027_Knots",
    "029": "029_Contamination",
    "030": "030_Nep",
    "036": "036_Weft_crack",
}


@dataclass(frozen=True)
class ImageRecord:
    image_path: Path
    class_name: str
    mask_path: Optional[Path] = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the AITEX fabric dataset for image classification."
    )
    parser.add_argument("--source", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=Path("data/aitex_classifier"))
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--defect-context", type=int, default=96)
    parser.add_argument("--normal-patches", type=int, default=4)
    parser.add_argument("--normal-patch-width", type=int, default=512)
    parser.add_argument(
        "--whole-images",
        action="store_true",
        help="Copy whole images instead of defect crops and normal patches.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def parse_defect_code(path: Path) -> str:
    stem = path.stem.replace("_mask", "")
    parts = stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"Unexpected AITEX filename: {path.name}")
    return parts[1].zfill(3)


def collect_images(source: Path) -> dict[str, list[ImageRecord]]:
    by_class: dict[str, list[ImageRecord]] = defaultdict(list)
    image_roots = [source / "Defect_images", source / "NODefect_images"]

    for image_root in image_roots:
        for image_path in sorted(image_root.rglob("*.png")):
            if image_path.stem.endswith("_mask"):
                continue

            code = parse_defect_code(image_path)
            class_name = DEFECT_LABELS.get(code, f"{code}_Unknown")
            mask_path = None
            if code != "000":
                mask_path = source / "Mask_images" / f"{image_path.stem}_mask.png"
                if not mask_path.exists():
                    mask_path = None

            by_class[class_name].append(
                ImageRecord(
                    image_path=image_path,
                    class_name=class_name,
                    mask_path=mask_path,
                )
            )

    return by_class


def split_class_images(
    images: list[ImageRecord],
    val_ratio: float,
    test_ratio: float,
    rng: random.Random,
) -> dict[str, list[ImageRecord]]:
    images = images[:]
    rng.shuffle(images)

    if len(images) == 1:
        return {"train": images, "val": [], "test": []}

    test_count = max(1, round(len(images) * test_ratio)) if len(images) >= 4 else 0
    val_count = max(1, round(len(images) * val_ratio)) if len(images) >= 3 else 0
    train_count = len(images) - val_count - test_count

    if train_count < 1:
        train_count = 1
        if test_count > 0:
            test_count -= 1
        elif val_count > 0:
            val_count -= 1

    train_images = images[:train_count]
    val_images = images[train_count : train_count + val_count]
    test_images = images[train_count + val_count : train_count + val_count + test_count]

    return {"train": train_images, "val": val_images, "test": test_images}


def destination_base_name(source_root: Path, image_path: Path) -> str:
    relative_path = image_path.relative_to(source_root)
    return "__".join(relative_path.with_suffix("").parts)


def expanded_bbox(
    bbox: tuple[int, int, int, int],
    image_size: tuple[int, int],
    context: int,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = bbox
    width, height = image_size
    return (
        max(0, left - context),
        max(0, top - context),
        min(width, right + context),
        min(height, bottom + context),
    )


def save_defect_image(
    record: ImageRecord,
    destination_dir: Path,
    source_root: Path,
    context: int,
    whole_images: bool,
) -> int:
    base_name = destination_base_name(source_root, record.image_path)

    if whole_images or record.mask_path is None:
        shutil.copy2(record.image_path, destination_dir / f"{base_name}.png")
        return 1

    image = Image.open(record.image_path).convert("RGB")
    mask = Image.open(record.mask_path).convert("L")
    bbox = mask.point(lambda pixel: 255 if pixel > 0 else 0).getbbox()
    if bbox is None:
        shutil.copy2(record.image_path, destination_dir / f"{base_name}.png")
        return 1

    crop_box = expanded_bbox(bbox, image.size, context)
    image.crop(crop_box).save(destination_dir / f"{base_name}_crop.png")
    return 1


def save_normal_image(
    record: ImageRecord,
    destination_dir: Path,
    source_root: Path,
    normal_patches: int,
    normal_patch_width: int,
    whole_images: bool,
) -> int:
    base_name = destination_base_name(source_root, record.image_path)

    if whole_images:
        shutil.copy2(record.image_path, destination_dir / f"{base_name}.png")
        return 1

    image = Image.open(record.image_path).convert("RGB")
    if image.width <= normal_patch_width or normal_patches <= 1:
        image.save(destination_dir / f"{base_name}.png")
        return 1

    max_left = image.width - normal_patch_width
    if normal_patches == 2:
        positions = [0, max_left]
    else:
        positions = [
            round(index * max_left / (normal_patches - 1))
            for index in range(normal_patches)
        ]

    for index, left in enumerate(positions):
        crop = image.crop((left, 0, left + normal_patch_width, image.height))
        crop.save(destination_dir / f"{base_name}_patch{index:02d}.png")

    return len(positions)


def write_split(
    output: Path,
    split_name: str,
    class_name: str,
    records: list[ImageRecord],
    source_root: Path,
    defect_context: int,
    normal_patches: int,
    normal_patch_width: int,
    whole_images: bool,
) -> int:
    if not records:
        return 0

    destination_dir = output / split_name / class_name
    destination_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for record in records:
        if record.class_name == DEFECT_LABELS["000"]:
            written += save_normal_image(
                record,
                destination_dir,
                source_root,
                normal_patches,
                normal_patch_width,
                whole_images,
            )
        else:
            written += save_defect_image(
                record,
                destination_dir,
                source_root,
                defect_context,
                whole_images,
            )

    return written


def copy_split(output: Path, split_name: str, class_name: str, images: list[Path]) -> None:
    if not images:
        return

    destination_dir = output / split_name / class_name
    destination_dir.mkdir(parents=True, exist_ok=True)
    for image_path in images:
        shutil.copy2(image_path, destination_dir / image_path.name)


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    by_class = collect_images(args.source)

    if not by_class:
        raise FileNotFoundError(
            f"No AITEX images found under {args.source}/Defect_images or "
            f"{args.source}/NODefect_images."
        )

    if args.output.exists():
        shutil.rmtree(args.output)

    print("AITEX class split:")
    totals = {"train": 0, "val": 0, "test": 0}
    for class_name in sorted(by_class):
        split = split_class_images(
            by_class[class_name],
            args.val_ratio,
            args.test_ratio,
            rng,
        )
        for split_name, images in split.items():
            totals[split_name] += write_split(
                args.output,
                split_name,
                class_name,
                images,
                args.source,
                args.defect_context,
                args.normal_patches,
                args.normal_patch_width,
                args.whole_images,
            )

        print(
            f"  {class_name}: "
            f"train={len(split['train'])}, val={len(split['val'])}, "
            f"test={len(split['test'])}, total={len(by_class[class_name])}"
        )

    print(
        f"Done. Wrote train={totals['train']}, val={totals['val']}, "
        f"test={totals['test']} images to {args.output}."
    )
    print(f"Train with: python src/train.py --data-dir {args.output}")


if __name__ == "__main__":
    main()
