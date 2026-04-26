from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

import torch
from model import MODEL_PATH, get_inference_transform, load_model
from torchvision.datasets import ImageFolder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained fabric classifier.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--data-dir", type=Path, default=Path("data/aitex_classifier/test"))
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, class_names, image_size = load_model(args.model)
    device = next(model.parameters()).device
    dataset = ImageFolder(args.data_dir, transform=get_inference_transform(image_size))

    if not dataset:
        raise FileNotFoundError(f"No evaluation images found in {args.data_dir}")

    local_to_model_target = {
        local_index: class_names.index(class_name)
        for local_index, class_name in enumerate(dataset.classes)
        if class_name in class_names
    }
    missing_classes = sorted(set(dataset.classes) - set(class_names))
    if missing_classes:
        raise ValueError(f"Evaluation data has unknown classes: {missing_classes}")

    class_total: dict[int, int] = defaultdict(int)
    class_correct: dict[int, int] = defaultdict(int)
    confusion = [[0 for _ in class_names] for _ in class_names]
    correct = 0
    latencies: list[float] = []

    first_image, _ = dataset[0]
    with torch.inference_mode():
        for _ in range(5):
            _ = model(first_image.unsqueeze(0).to(device))
        if device.type == "cuda":
            torch.cuda.synchronize()

    start_all = time.perf_counter()
    with torch.inference_mode():
        for image_tensor, local_target in dataset:
            true_target = local_to_model_target[local_target]
            image_tensor = image_tensor.unsqueeze(0).to(device)

            start = time.perf_counter()
            output = model(image_tensor)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append(time.perf_counter() - start)

            predicted_target = int(output.argmax(dim=1).item())
            correct += int(predicted_target == true_target)
            class_total[true_target] += 1
            class_correct[true_target] += int(predicted_target == true_target)
            confusion[true_target][predicted_target] += 1
    end_all = time.perf_counter()

    latencies_ms = sorted(latency * 1000 for latency in latencies)
    mean_latency = sum(latencies_ms) / len(latencies_ms)
    p50_latency = latencies_ms[len(latencies_ms) // 2]
    p95_latency = latencies_ms[max(0, int(len(latencies_ms) * 0.95) - 1)]

    print("MODEL_BENCHMARK")
    print(f"model_path={args.model}")
    print(f"data_dir={args.data_dir}")
    print(f"device={device}")
    print(f"torch_version={torch.__version__}")
    print(f"image_size={image_size}")
    print(f"test_images={len(dataset)}")
    print(f"classes={class_names}")
    print(f"accuracy={correct / len(dataset):.4f}")
    print(f"correct={correct}/{len(dataset)}")
    print(f"mean_latency_ms={mean_latency:.2f}")
    print(f"p50_latency_ms={p50_latency:.2f}")
    print(f"p95_latency_ms={p95_latency:.2f}")
    print(f"throughput_images_per_sec={len(dataset) / (end_all - start_all):.2f}")
    print("per_class_accuracy:")
    for index, class_name in enumerate(class_names):
        total = class_total[index]
        if total == 0:
            print(f"  {class_name}: n/a (0/0)")
        else:
            print(
                f"  {class_name}: {class_correct[index] / total:.4f} "
                f"({class_correct[index]}/{total})"
            )
    print("confusion_matrix_rows=true_cols=pred:")
    print("  header=" + ",".join(class_names))
    for index, row in enumerate(confusion):
        print(f"  {class_names[index]}=" + ",".join(str(value) for value in row))


if __name__ == "__main__":
    main()
