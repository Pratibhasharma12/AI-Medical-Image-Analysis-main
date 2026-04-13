# Project Architecture

## 1. Problem Focus

This project simulates an industry-style medical imaging workflow where an AI model assists in classifying chest X-ray images as `NORMAL` or `PNEUMONIA`.

It is not a hospital deployment. It is a student proof-of-work system built with public data and virtual simulation.

## 2. Simple Workflow

1. Collect public chest X-ray images
2. Preprocess them into a consistent size
3. Feed them into a transfer learning model
4. Train the model on labeled examples
5. Evaluate performance on unseen test images
6. Predict on a new image and visualize the result

## 3. Text-Based Block Diagram

```text
Public Chest X-Ray Dataset
        |
        v
Data Loading and Validation
        |
        v
Image Preprocessing
(resize, batching, augmentation)
        |
        v
Feature Extraction
(MobileNetV2 pretrained backbone)
        |
        v
Classification Head
(dense layer with sigmoid)
        |
        v
Training and Validation
        |
        v
Evaluation
(accuracy, precision, recall, AUC, confusion matrix)
        |
        v
Prediction and Visualization
```

## 4. Module Explanation

### Input Layer
- Accepts chest X-ray images from the dataset folder.
- Uses two classes: `NORMAL` and `PNEUMONIA`.

### Preprocessing Layer
- Resizes all images to `224 x 224`.
- Batches images for faster training.
- Applies light augmentation to improve generalization.

### Feature Extraction Layer
- Uses `MobileNetV2` pretrained on ImageNet.
- Learns useful visual patterns such as lung texture, opacity, and contrast differences.

### Classification Layer
- Global average pooling reduces feature maps to a compact feature vector.
- Final dense sigmoid layer predicts pneumonia probability.

### Training Layer
- Optimizes model weights using binary cross-entropy loss.
- Tracks `accuracy`, `precision`, `recall`, and `AUC`.

### Evaluation Layer
- Measures performance on the test split.
- Produces confusion matrix and classification report.

### Prediction Layer
- Accepts a new image.
- Returns class label and confidence score.
- Saves a plot to show proof of prediction.

## 5. Data Flow

```text
Image file -> TensorFlow loader -> resize and batch -> augmentation ->
MobileNetV2 backbone -> dense sigmoid classifier -> probability ->
class label -> saved plot/report
```

## 6. Industry Mapping

This maps well to real healthcare AI pipelines:

- PACS or imaging store -> simulated here by folder-based public dataset
- radiologist labeling -> simulated here by dataset labels
- AI inference engine -> implemented here using TensorFlow
- decision support dashboard -> simulated here using plots and reports

