# Data Folder Guide

Place your public dataset inside `data/raw/`.

Recommended dataset structure:

```text
data/raw/chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

Recommended public dataset:
- Chest X-Ray Images (Pneumonia) from Kaggle or mirrored academic sources.

Why this dataset:
- Realistic clinical imaging domain
- Clear binary classification problem
- Easy to explain in interviews
- Strong fit for transfer learning

Do not upload the full dataset to GitHub.
Upload only a few sample images in `images/` if licensing allows.

