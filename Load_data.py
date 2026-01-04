import numpy as np
import pandas as pd
from termcolor import cprint

from Comparative_models.Model1 import CNN_1
from Comparative_models.Model2 import BiLSTM_1
from Comparative_models.Model3 import LSTM_1
from Comparative_models.Model4 import CNN_BiLSTM_1
from Comparative_models.Model5 import ANN_1
from Comparative_models.Model6 import CNN_BiLSTM_LSTM_1
from Comparative_models.Model7 import CNN_KNN_1


def Load_data(DB):
    Feature = np.load(F"data_loader/{DB}/Features.npy")
    label = np.load(f"data_loader/{DB}/Labels.npy")

    return Feature, label


def Load_data2(DB):
    Feature = np.load(F"../data_loader/{DB}/Features.npy")
    label = np.load(f"../data_loader/{DB}/Labels.npy")

    return Feature, label


def train_test_splitter(data, percent, num=500):
    feat, label = Load_data2(data)  # load your features and labels
    unique_classes = np.unique(label)

    selected_indices_per_class = []

    for cls in unique_classes:
        class_indices = np.where(label == cls)[0]
        # Randomly choose `num` samples per class without replacement
        selected_class_indices = np.random.choice(class_indices, num, replace=True)
        selected_indices_per_class.append(selected_class_indices)

    # Concatenate all selected indices from each class
    selected_indices = np.concatenate(selected_indices_per_class)

    # Shuffle the combined indices
    np.random.shuffle(selected_indices)

    # Get balanced features and labels
    balanced_feat = feat[selected_indices]
    balanced_label = label[selected_indices]

    data_size = balanced_feat.shape[0]
    split_point = int(data_size * percent)  # training data size

    # Split into train/test sets
    training_sequence = balanced_feat[:split_point]
    training_labels = balanced_label[:split_point]
    testing_sequence = balanced_feat[split_point:]
    testing_labels = balanced_label[split_point:]

    return training_sequence, testing_sequence, training_labels, testing_labels


def train_test_splitter1(data, percent, num=100):
    feat, label = Load_data(data)  # load your features and labels
    unique_classes = np.unique(label)

    selected_indices_per_class = []

    for cls in unique_classes:
        class_indices = np.where(label == cls)[0]
        # Randomly choose `num` samples per class without replacement
        selected_class_indices = np.random.choice(class_indices, num, replace=True)
        selected_indices_per_class.append(selected_class_indices)

    # Concatenate all selected indices from each class
    selected_indices = np.concatenate(selected_indices_per_class)

    # Shuffle the combined indices
    np.random.shuffle(selected_indices)

    # Get balanced features and labels
    balanced_feat = feat[selected_indices]
    balanced_label = label[selected_indices]

    data_size = balanced_feat.shape[0]
    split_point = int(data_size * percent)  # training data size

    # Split into train/test sets
    training_sequence = balanced_feat[:split_point]
    training_labels = balanced_label[:split_point]
    testing_sequence = balanced_feat[split_point:]
    testing_labels = balanced_label[split_point:]

    return training_sequence, testing_sequence, training_labels, testing_labels


def Regression_splitter1(data, percent, num=10):
    feat, label = Load_data(data)

    # data_index = np.random.uniform(0, len(np.array(label)))

    training_sequence = feat[:10]
    training_labels = label[:10]
    testing_sequence = feat[10:20]
    testing_labels = label[10:20]

    return training_sequence, testing_sequence, training_labels, testing_labels


def models_return_metrics(data, epochs, ok=True, percents=None, force_retrain=False):
    import os

    training_percentages = percents if percents is not None else [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    model_registry = {
        "Model1": CNN_1,
        "Model2": BiLSTM_1,
        "Model3": LSTM_1,
        "Model4": CNN_BiLSTM_1,
        "Model5": ANN_1,
        "Model6": CNN_BiLSTM_LSTM_1,
        "Model7": CNN_KNN_1
    }

    if ok:
        for model_name, model_fn in model_registry.items():
            cprint(f"\n==== Training model: {model_name} ====", color="white", on_color="on_black", force_color=True)
            all_metrics = []

            for percent in training_percentages:
                cprint(f"  → Training {model_name} with {int(percent * 100)}% training data...", color="green",
                       on_color="on_white", force_color=True)

                x_train, x_test, y_train, y_test = train_test_splitter1(data, percent=percent)
                if model_name == "Inceptionv3":

                    metrics = model_fn(x_train, x_test, y_train, y_test, epochs, data)
                else:
                    metrics = model_fn(x_train, x_test, y_train, y_test, epochs)

                all_metrics.append(metrics)

            # Save after all percentages
            save_path = f"Temp/{data}/Comp/{model_name}/all_metrics.npy"
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            np.save(save_path, np.array(all_metrics, dtype=object))

            cprint(f"✔ Saved all metrics for {model_name} to {save_path}", color="red", on_color="on_white",
                   force_color=True)
