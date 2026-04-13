# Dataset Setup

## Recommended Dataset

Use the `Chest X-Ray Images (Pneumonia)` public dataset.

Typical folder structure after extraction:

```text
chest_xray/
├── train/
├── val/
└── test/
```

Copy the extracted folder into:

```text
data/raw/chest_xray/
```

Final structure:

```text
AI-Medical-Image-Analysis/
└── data/
    └── raw/
        └── chest_xray/
            ├── train/
            ├── val/
            └── test/
```

## Why This Dataset Works for Students

- It is easy to understand
- It uses image labels that match a real diagnosis category
- It produces meaningful metrics and visuals
- It is small enough for an entry-level project

## Important Notes

- This project is for learning and portfolio proof only
- The model is not a medical device
- Real-world healthcare systems need clinical validation, regulation, privacy controls, and domain experts

