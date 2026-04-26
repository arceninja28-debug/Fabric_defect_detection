# Dataset Folder

Add fabric images here before training.

Expected layout:

```text
data/
  train/
    normal/
    defect/
  val/
    normal/
    defect/
```

The `val` folder is optional. If it is empty, `src/train.py` will create a validation split from the training images.

For a small presentation dataset, start with:

- `data/train/normal`: defect-free fabric close-ups
- `data/train/defect`: fabric images with visible weaving defects

Supported image formats include `.jpg`, `.jpeg`, `.png`, `.bmp`, and `.webp`.
