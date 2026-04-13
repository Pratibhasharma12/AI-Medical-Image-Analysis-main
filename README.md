# AI-Powered Medical Image Analysis System

An industry-oriented student project that simulates how AI can assist doctors by analyzing chest X-ray images and classifying them as `NORMAL` or `PNEUMONIA`.

This project is built using public datasets and virtual simulation, making it ideal for:

- placements
- internships
- off-campus applications
- GitHub proof of work

## 1. Project Overview

Medical image analysis uses AI models to study images such as X-rays, MRIs, or CT scans and identify patterns linked to diseases.

In this project, the AI model:

- loads chest X-ray images
- preprocesses them
- learns disease-related visual patterns using transfer learning
- predicts whether an image indicates pneumonia
- generates evaluation metrics and visual outputs

## 2. Problem Statement

Manual image review by radiologists is essential, but it can be time-consuming and error-prone when case volumes are high.

This project simulates an AI-assisted workflow that can:

- flag suspicious scans faster
- support first-level screening
- reduce repetitive review effort
- provide visual proof and metrics for model behavior

## 3. Why This Project Matters

### Simple Explanation

Hospitals and diagnostic centers handle many images every day. AI can act like an intelligent assistant that quickly checks an image and highlights whether it looks normal or abnormal. It does not replace doctors, but it helps them work faster and more consistently.

### Technical Explanation

This project applies deep learning-based computer vision to binary medical image classification. A pretrained convolutional backbone extracts hierarchical visual features from chest X-ray scans, and a custom classification head predicts the probability of pneumonia. The workflow includes preprocessing, augmentation, model training, validation, evaluation, and inference visualization.

## 4. Industry Relevance

This type of system is relevant in:

- **Hospitals:** triaging scans and prioritizing suspicious cases
- **Diagnostic labs:** speeding up preliminary screening
- **Radiology centers:** assisting reporting workflows
- **Health-tech companies:** building clinical AI support products

## 5. Full Workflow

```text
Public medical image dataset
        ->
Image preprocessing
        ->
Feature extraction with MobileNetV2
        ->
Binary classification model
        ->
Training and validation
        ->
Evaluation on unseen test data
        ->
Prediction on new scan
        ->
Visualization and proof assets
```

## 6. Selected Tech Stack

- Python 3.10 or 3.11 recommended
- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- Pandas

## 7. Dataset

Recommended public dataset:

- Chest X-Ray Images (Pneumonia)

Folder layout expected by the code:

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

See [docs/dataset_setup.md](docs/dataset_setup.md) for details.

## 8. Project Architecture

See [docs/architecture.md](docs/architecture.md).

Core modules:

- `src/data_loader.py` for dataset ingestion
- `src/model.py` for transfer learning model
- `src/train.py` for training pipeline
- `src/evaluate.py` for metrics and reports
- `src/predict.py` for single-image prediction
- `src/visualize.py` for plots

## 9. Installation

### Windows

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Mac/Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 10. Usage

### Save a dataset preview

```bash
python main.py preview --data-dir data/raw/chest_xray
```

### Train the model

```bash
python main.py train --data-dir data/raw/chest_xray
```

### Evaluate the model

```bash
python main.py evaluate --data-dir data/raw/chest_xray --model-path models/pneumonia_mobilenet.keras
```

### Predict on one image

```bash
python main.py predict --image-path data/raw/chest_xray/test/NORMAL/IM-0001-0001.jpeg --model-path models/pneumonia_mobilenet.keras
```

## 11. Expected Outputs

Generated files:

- `outputs/plots/dataset_preview.png`
- `outputs/plots/training_curves.png`
- `outputs/plots/confusion_matrix.png`
- `outputs/plots/prediction_result.png`
- `outputs/reports/training_history.csv`
- `outputs/reports/classification_report.txt`
- `outputs/reports/dataset_summary.json`

## 12. Sample Results Section for GitHub

Add your actual results here after training:

- Test Accuracy: `~85% to 95%` depending on preprocessing and hardware
- Precision: `to be filled after run`
- Recall: `to be filled after run`
- AUC: `to be filled after run`

## 13. Screenshots to Add

Include these inside the `images/` folder and reference them in the README:

- dataset preview
- training curves
- confusion matrix
- prediction output
- GitHub repository preview

Example markdown after you generate them:

```markdown
![Training Curves](images/training_curves.png)
![Confusion Matrix](images/confusion_matrix.png)
![Prediction Demo](images/prediction_demo.png)
```

## 14. Learning Outcomes

By building this project, you will learn:

- medical imaging pipeline basics
- image preprocessing for deep learning
- transfer learning for classification
- model evaluation and reporting
- GitHub project structuring
- how to present AI work professionally

## 15. Disclaimer

This project is for education and portfolio building only. It is not approved for clinical diagnosis or real medical decision-making.
