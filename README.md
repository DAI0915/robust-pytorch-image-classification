# Robust PyTorch Image Classification Pipeline

This project implements an end-to-end PyTorch image classification pipeline for the Oxford Flowers 102 dataset. It compares a baseline CNN with a regularized CNN using data augmentation, Batch Normalization, Dropout, and Weight Decay.

## Overview

The goal of this project is to build a complete image classification workflow in PyTorch, including:

- Custom Dataset and DataLoader
- Train / validation / test split
- Data augmentation
- Baseline CNN and Robust CNN
- Training and evaluation loops
- Learning curve visualization
- Confusion matrix and error analysis

## Dataset

This project uses the Oxford Flowers 102 dataset. The dataset is downloaded automatically when running the notebook.

The dataset files are not included in this repository.

## Models

### SimpleCNN

The baseline model consists of three convolutional blocks followed by fully connected layers.

### RobustCNN

The robust model adds regularization techniques such as Batch Normalization, Dropout, Weight Decay, and data augmentation to reduce overfitting.

## Results

| Model | Test Loss | Test Accuracy |
|---|---:|---:|
| SimpleCNN | 2.6580 | 59.69% |
| RobustCNN | 1.5492 | 62.30% |

The RobustCNN achieved slightly higher test accuracy and substantially lower test loss, suggesting better generalization than the baseline model.

## Visualizations

### Training Curves

![Simple Loss Curve](results/simple_loss_curve.png)

![Robust Loss Curve](results/robust_loss_curve.png)

![Validation Accuracy Comparison](results/val_accuracy_comparison.png)

### Confusion Matrix

![Normalized Confusion Matrix](results/normalized_confusion_matrix.png)

The normalized confusion matrix shows that most predictions are concentrated along the diagonal, indicating that the RobustCNN correctly classifies many flower categories. Off-diagonal entries reveal remaining confusion between some visually similar flower classes.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```