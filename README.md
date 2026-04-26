# Fabric Defect Detection Demo

This is a small presentation-friendly demo for detecting fabric defects from uploaded images. It uses transfer learning and can train either a two-class model:

- `normal`
- `defect`

or a multi-class AITEX-style defect-code model:

- `000_Normal`
- `002_Broken_end`
- `006_Broken_yarn`
- `010_Broken_pick`
- `016_Weft_curling`
- `019_Fuzzyball`
- `022_Cut_selvage`
- `023_Crease`
- `025_Warp_ball`
- `027_Knots`
- `029_Contamination`
- `030_Nep`
- `036_Weft_crack`

The Streamlit app also creates a simple patch-based heatmap so the demo can visually highlight suspicious fabric regions without requiring a full YOLO training pipeline.

## Setup

```bash
python -m venv env
source env/bin/activate
pip install -r requirements.txt
```

## Add Images

Place a few images in this structure:

```text
data/
  train/
    normal/
    defect/
  val/
    normal/
    defect/
```

If you do not have a separate validation set, you can leave `data/val` empty. The training script will split a small validation set from `data/train`.

For a presentation, even 10-20 images per class can be enough to demonstrate the workflow. Use clear examples and crop large fabric photos into smaller patches such as `256x256` or `512x512`.

## Prepare The AITEX Dataset

If you have the AITEX-style dataset in `dataset`, convert it into classifier folders:

```bash
python src/prepare_aitex_classifier.py \
  --source dataset \
  --output data/aitex_classifier
```

This creates:

```text
data/aitex_classifier/
  train/
  val/
  test/
```

Each split contains one folder per defect type. The converter reads labels from filenames like `nnnn_ddd_ff.png`, uses masks to crop defective regions, and creates normal fabric patches from defect-free images. This works better than resizing full `4096x256` strips because many defects are very small.

## Train

```bash
python src/train.py --epochs 8 --batch-size 8
```

For the converted AITEX dataset, use:

```bash
python src/train.py --data-dir data/aitex_classifier --epochs 12 --batch-size 8
```

## Evaluate

```bash
python src/evaluate.py --data-dir data/aitex_classifier/test
```

The best model is saved to:

```text
models/fabric_defect_model.pt
```

If pretrained weights cannot be downloaded on your machine, run:

```bash
python src/train.py --epochs 8 --batch-size 8 --no-pretrained
```

## Run The App

```bash
streamlit run src/app.py
```

Upload a fabric image. The app shows:

- tile-based predicted defect type, or normal vs defect if trained with two classes
- confidence score
- suspicious-region overlay
- a short result summary

## Notes For Better Demo Results

- Keep image backgrounds consistent.
- Crop fabric close-up regions before training.
- Use the same camera or lighting setup for normal and defect examples when possible.
- If the model overfits, add more images or lower the number of epochs.
