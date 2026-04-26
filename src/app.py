from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from model import (
    MODEL_PATH,
    get_defect_class_indices,
    get_inference_transform,
    load_model,
    predict_image,
)
from PIL import Image


DEFECT_DESCRIPTIONS = {
    "000_Normal": "Defect free",
    "002_Broken_end": "Broken end",
    "006_Broken_yarn": "Broken yarn",
    "010_Broken_pick": "Broken pick",
    "016_Weft_curling": "Weft curling",
    "019_Fuzzyball": "Fuzzyball",
    "022_Cut_selvage": "Cut selvage",
    "023_Crease": "Crease",
    "025_Warp_ball": "Warp ball",
    "027_Knots": "Knots",
    "029_Contamination": "Contamination",
    "030_Nep": "Nep",
    "036_Weft_crack": "Weft crack",
}


def describe_class(class_name: str) -> str:
    return DEFECT_DESCRIPTIONS.get(class_name, class_name.replace("_", " "))


def generate_positions(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]

    positions = list(range(0, length - tile_size + 1, stride))
    last_position = length - tile_size
    if positions[-1] != last_position:
        positions.append(last_position)
    return positions


@st.cache_resource
def load_cached_model(model_path: str) -> tuple[torch.nn.Module, list[str], int]:
    return load_model(model_path)


@torch.inference_mode()
def create_defect_overlay(
    model: torch.nn.Module,
    image: Image.Image,
    class_names: list[str],
    image_size: int,
    tile_size: int,
    stride: int,
    threshold: float,
) -> tuple[Image.Image, list[float], dict[str, float]]:
    image = image.convert("RGB")
    image_array = np.array(image)
    height, width = image_array.shape[:2]
    transform = get_inference_transform(image_size)
    device = next(model.parameters()).device
    defect_indices = get_defect_class_indices(class_names)

    crops: list[torch.Tensor] = []
    coordinates: list[tuple[int, int, int, int]] = []

    for top in generate_positions(height, tile_size, stride):
        for left in generate_positions(width, tile_size, stride):
            bottom = min(top + tile_size, height)
            right = min(left + tile_size, width)
            crop = image.crop((left, top, right, bottom))
            crops.append(transform(crop))
            coordinates.append((left, top, right, bottom))

    if not crops:
        return image, [], {class_name: 0.0 for class_name in class_names}

    heatmap = np.zeros((height, width), dtype=np.float32)
    scores: list[float] = []
    max_class_scores = {class_name: 0.0 for class_name in class_names}
    batch_size = 16

    for start in range(0, len(crops), batch_size):
        batch = torch.stack(crops[start : start + batch_size]).to(device)
        probabilities = torch.softmax(model(batch), dim=1)
        defect_scores = probabilities[:, defect_indices].max(dim=1).values.cpu().numpy()

        max_probabilities = probabilities.max(dim=0).values.cpu().numpy()
        for index, probability in enumerate(max_probabilities):
            class_name = class_names[index]
            max_class_scores[class_name] = max(
                max_class_scores[class_name],
                float(probability),
            )

        for score, (left, top, right, bottom) in zip(
            defect_scores,
            coordinates[start : start + batch_size],
        ):
            score_float = float(score)
            scores.append(score_float)
            heatmap[top:bottom, left:right] = np.maximum(
                heatmap[top:bottom, left:right],
                score_float,
            )

    overlay = image_array.astype(np.float32)
    red_layer = np.zeros_like(overlay)
    red_layer[..., 0] = 255

    alpha = np.clip((heatmap - threshold) / max(1.0 - threshold, 1e-6), 0.0, 1.0)
    alpha = (alpha * 0.55)[..., None]
    overlay = overlay * (1.0 - alpha) + red_layer * alpha
    overlay = overlay.astype(np.uint8)

    suspicious_tiles = [
        (score, coordinate)
        for score, coordinate in zip(scores, coordinates)
        if score >= threshold
    ]
    suspicious_tiles.sort(reverse=True, key=lambda item: item[0])

    for score, (left, top, right, bottom) in suspicious_tiles[:12]:
        thickness = max(2, min(width, height) // 250)
        cv2.rectangle(overlay, (left, top), (right, bottom), (255, 40, 40), thickness)
        cv2.putText(
            overlay,
            f"{score:.2f}",
            (left + 4, max(top + 18, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 40, 40),
            2,
            cv2.LINE_AA,
        )

    return Image.fromarray(overlay), scores, max_class_scores


def show_missing_model_message(model_path: Path) -> None:
    st.warning("Model weights were not found yet.")
    st.markdown(
        f"""
        For the AITEX dataset, prepare folders and train:

        ```bash
        python src/prepare_aitex_classifier.py --source dataset --output data/aitex_classifier
        python src/train.py --data-dir data/aitex_classifier --epochs 12 --batch-size 8
        ```

        For a manual two-class demo, add images under `data/train/normal`
        and `data/train/defect`, then train:

        ```bash
        python src/train.py --epochs 8 --batch-size 8
        ```

        The app expects the saved model at `{model_path}`.
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="Fabric Defect Detection",
        layout="wide",
    )

    st.title("Fabric Defect Detection Demo")
    st.caption(
        "A small transfer-learning model for presentation demos with limited fabric images."
    )

    model_path = MODEL_PATH
    with st.sidebar:
        st.header("Settings")
        custom_model_path = st.text_input("Model path", value=str(model_path))
        tile_size = st.slider("Heatmap tile size", 96, 512, 224, step=32)
        stride = st.slider("Tile stride", 48, 256, 112, step=16)
        threshold = st.slider("Defect highlight threshold", 0.05, 0.95, 0.25, step=0.05)

    model_path = Path(custom_model_path)
    uploaded_file = st.file_uploader(
        "Upload a fabric image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )

    if not model_path.exists():
        show_missing_model_message(model_path)
        return

    model, class_names, image_size = load_cached_model(str(model_path))

    if uploaded_file is None:
        st.info("Upload a fabric image to run the defect detector.")
        return

    image = Image.open(uploaded_file).convert("RGB")
    prediction = predict_image(model, image, class_names, image_size=image_size)
    overlay, tile_scores, tile_class_scores = create_defect_overlay(
        model,
        image,
        class_names,
        image_size,
        tile_size,
        stride,
        threshold,
    )

    left_column, right_column = st.columns(2)
    with left_column:
        st.subheader("Original Image")
        st.image(image, width="stretch")

    with right_column:
        st.subheader("Suspicious Region Overlay")
        st.image(overlay, width="stretch")

    defect_indices = get_defect_class_indices(class_names)
    defect_label = max(
        (class_names[index] for index in defect_indices),
        key=lambda class_name: tile_class_scores[class_name],
    )
    defect_probability = tile_class_scores[defect_label]

    suspicious_count = sum(score >= threshold for score in tile_scores)
    st.subheader("Result Summary")
    st.metric("Classification", describe_class(prediction.label))
    st.metric("Confidence", f"{prediction.confidence * 100:.1f}%")
    st.metric("Top suspicious tile", describe_class(defect_label))
    st.metric("Tile defect probability", f"{defect_probability * 100:.1f}%")
    st.write(f"Highlighted suspicious tiles: **{suspicious_count}**")

    with st.expander("Class probabilities"):
        st.write("Whole-image prediction:")
        for class_name, probability in prediction.probabilities.items():
            st.write(
                f"- `{class_name}` ({describe_class(class_name)}): "
                f"{probability * 100:.1f}%"
            )
        st.write("Best tile scores:")
        for class_name, probability in tile_class_scores.items():
            st.write(
                f"- `{class_name}` ({describe_class(class_name)}): "
                f"{probability * 100:.1f}%"
            )


if __name__ == "__main__":
    main()
