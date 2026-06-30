import numpy as np
import torch
import pandas as pd
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import os

def evaluate(test_dataloader, model, device, loss_function):
    """Evaluate a model on the test dataset and return loss and accuracy."""
    model.to(device)
    model.eval()
    running_loss = 0
    num_correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = loss_function(outputs, labels)

            running_loss += loss.item() * len(labels)
            _, predicted = outputs.max(1)
            num_correct += (predicted==labels).sum().item()
            total += len(labels)

        test_loss = running_loss / len(test_dataloader.dataset)
        test_accuracy = 100 * num_correct / total
    
    return test_loss, test_accuracy


def get_predictions(model, dataloader, device):
    """Collect true labels and predicted labels from a model over a dataloader."""
    model.to(device)
    model.eval()

    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = outputs.max(1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

    return np.array(all_labels), np.array(all_predictions)


def get_most_confused_pairs(cm, top_k=10):
    """Return the most frequent off-diagonal class confusions from a confusion matrix."""
    cm_off_diagonal = cm.copy()
    np.fill_diagonal(cm_off_diagonal, 0)

    confused_pairs = []
    num_classes = cm.shape[0]

    for true_label in range(num_classes):
        for pred_label in range(num_classes):
            count = cm_off_diagonal[true_label, pred_label]

            if count > 0:
                confused_pairs.append({
                    "true_label": true_label + 1,
                    "predicted_label": pred_label + 1,
                    "count": int(count)
                })

    confused_pairs = sorted(
        confused_pairs,
        key=lambda x: x["count"],
        reverse=True
    )

    return confused_pairs[:top_k]