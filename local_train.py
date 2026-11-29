from __future__ import annotations

import argparse
import copy
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


PROJECT = Path("/Users/xixi/Downloads/7009/09Assignment 2")
DATASET = PROJECT / "starter_code/xai-series/data/brain_mri"
OUTPUT = Path("/Users/xixi/Documents/Codex/assignment2_work/local_results")
FIGURES = OUTPUT / "figures"
CHECKPOINTS = OUTPUT / "checkpoints"

SEED = 42
IMAGE_SIZE = 255
BATCH_SIZE = 16
EPOCHS = 8
LEARNING_RATE = 1e-5


def seed_everything() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def build_data():
    train_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomRotation(degrees=5),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    evaluation_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    full_train = torchvision.datasets.ImageFolder(DATASET / "training")
    test = torchvision.datasets.ImageFolder(
        DATASET / "testing",
        transform=evaluation_transform,
    )
    if full_train.class_to_idx != test.class_to_idx:
        raise ValueError("Training and testing class mappings differ")

    validation_size = int(0.15 * len(full_train))
    train_size = len(full_train) - validation_size
    train_subset, validation_subset = torch.utils.data.random_split(
        full_train,
        [train_size, validation_size],
        generator=torch.Generator().manual_seed(SEED),
    )
    train_subset.dataset = copy.copy(full_train)
    train_subset.dataset.transform = train_transform
    validation_subset.dataset = copy.copy(full_train)
    validation_subset.dataset.transform = evaluation_transform

    train_loader = torch.utils.data.DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )
    validation_loader = torch.utils.data.DataLoader(
        validation_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    test_loader = torch.utils.data.DataLoader(
        test,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    return full_train, test, train_loader, validation_loader, test_loader


class CNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.vgg16 = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        in_features = self.vgg16.classifier[6].in_features
        self.vgg16.classifier[6] = nn.Linear(in_features, 4)

    def forward(self, inputs):
        return self.vgg16(inputs)


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    losses = 0.0
    targets_all = []
    predictions_all = []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for inputs, targets in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()
            losses += loss.item() * inputs.size(0)
            targets_all.extend(targets.tolist())
            predictions_all.extend(logits.argmax(dim=1).tolist())
    return (
        losses / len(loader.dataset),
        accuracy_score(targets_all, predictions_all),
    )


def smoke_test() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    full_train, test, train_loader, _, _ = build_data()
    images, labels = next(iter(train_loader))
    print("Class mapping:", full_train.class_to_idx)
    print("Training pool:", len(full_train))
    print("Testing:", len(test))
    print("Image batch:", tuple(images.shape))
    print("Label batch:", tuple(labels.shape))
    print("Labels:", labels.tolist())

    model = CNNModel()
    model.zero_grad(set_to_none=True)
    started = time.time()
    logits = model(images)
    forward_seconds = time.time() - started
    if logits.shape != (BATCH_SIZE, 4):
        raise ValueError(f"Unexpected logits shape: {tuple(logits.shape)}")
    loss = nn.CrossEntropyLoss()(logits, labels)
    started = time.time()
    loss.backward()
    backward_seconds = time.time() - started
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    if not gradients or max(float(gradient.norm()) for gradient in gradients) <= 0:
        raise ValueError("Backward pass did not produce gradients")
    print("Logits shape:", tuple(logits.shape))
    print("Loss:", float(loss))
    print("Forward seconds:", round(forward_seconds, 3))
    print("Backward seconds:", round(backward_seconds, 3))
    print("Backward pass: PASSED")
    print("Parameters with gradients:", len(gradients))
    (OUTPUT / "smoke_test.txt").write_text(
        json.dumps(
            {
                "device": "cpu",
                "class_mapping": full_train.class_to_idx,
                "training_pool": len(full_train),
                "testing": len(test),
                "image_shape": list(images.shape),
                "label_shape": list(labels.shape),
                "labels": labels.tolist(),
                "logits_shape": list(logits.shape),
                "loss": float(loss),
                "forward_seconds": forward_seconds,
                "backward_seconds": backward_seconds,
                "backward_passed": True,
                "parameters_with_gradients": len(gradients),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def full_training(freeze_features: bool) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    seed_everything()
    full_train, test, train_loader, validation_loader, test_loader = build_data()
    model = CNNModel()
    if freeze_features:
        for parameter in model.vgg16.features.parameters():
            parameter.requires_grad = False

    optimizer = optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=LEARNING_RATE,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.3,
        patience=1,
    )
    checkpoint = CHECKPOINTS / "vgg16_brain_best.pth"
    best_accuracy = -1.0
    history = []
    started = time.time()

    for epoch in range(EPOCHS):
        epoch_started = time.time()
        train_loss, train_accuracy = run_epoch(model, train_loader, optimizer)
        validation_loss, validation_accuracy = run_epoch(model, validation_loader)
        scheduler.step(validation_accuracy)
        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "elapsed_minutes": (time.time() - started) / 60,
            "epoch_minutes": (time.time() - epoch_started) / 60,
        }
        history.append(row)
        print(json.dumps(row))
        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            torch.save(model.state_dict(), checkpoint)
    pd.DataFrame(history).to_csv(OUTPUT / "training_history.csv", index=False)

    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()
    targets_all = []
    predictions_all = []
    probabilities_all = []
    with torch.no_grad():
        for inputs, targets in test_loader:
            logits = model(inputs)
            probabilities = torch.softmax(logits, dim=1)
            targets_all.extend(targets.tolist())
            predictions_all.extend(logits.argmax(dim=1).tolist())
            probabilities_all.extend(probabilities.tolist())

    accuracy = accuracy_score(targets_all, predictions_all)
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        targets_all,
        predictions_all,
        average="macro",
        zero_division=0,
    )
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        targets_all,
        predictions_all,
        average="weighted",
        zero_division=0,
    )
    metrics = {
        "device": "cpu",
        "test_images": len(targets_all),
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "best_validation_accuracy": best_accuracy,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "image_size": IMAGE_SIZE,
        "seed": SEED,
        "freeze_features": freeze_features,
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame([metrics]).to_csv(OUTPUT / "test_metrics.csv", index=False)

    labels = test.classes
    report = classification_report(
        targets_all,
        predictions_all,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(OUTPUT / "classification_report.csv")
    matrix = confusion_matrix(targets_all, predictions_all)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
        OUTPUT / "confusion_matrix.csv"
    )

    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted label",
        ylabel="True label",
        title="VGG16 Brain MRI Test Confusion Matrix",
    )
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    plt.colorbar(image, ax=axis, label="Image count")
    plt.tight_layout()
    plt.savefig(FIGURES / "confusion_matrix.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame(
        {
            "image_path": [path for path, _ in test.samples],
            "dataset_label": [labels[index] for index in targets_all],
            "prediction": [labels[index] for index in predictions_all],
            "confidence": [max(values) for values in probabilities_all],
        }
    ).to_csv(OUTPUT / "test_predictions.csv", index=False)


def new_layer(layer, function):
    layer = copy.deepcopy(layer)
    try:
        layer.weight = nn.Parameter(function(layer.weight))
    except AttributeError:
        pass
    try:
        layer.bias = nn.Parameter(function(layer.bias))
    except AttributeError:
        pass
    return layer


def dense_to_conv(layers):
    converted = []
    for index, layer in enumerate(layers):
        if isinstance(layer, nn.Linear):
            if index == 0:
                input_features, output_features = 512, layer.weight.shape[0]
                converted_layer = nn.Conv2d(input_features, output_features, 7)
                converted_layer.weight = nn.Parameter(
                    layer.weight.reshape(output_features, input_features, 7, 7)
                )
            else:
                input_features = layer.weight.shape[1]
                output_features = layer.weight.shape[0]
                converted_layer = nn.Conv2d(input_features, output_features, 1)
                converted_layer.weight = nn.Parameter(
                    layer.weight.reshape(output_features, input_features, 1, 1)
                )
            converted_layer.bias = nn.Parameter(layer.bias)
            converted.append(converted_layer)
        else:
            converted.append(layer)
    return converted


def get_linear_layer_indices(model):
    offset = len(model.vgg16._modules["features"]) + 1
    return [
        offset + index
        for index, layer in enumerate(model.vgg16._modules["classifier"])
        if isinstance(layer, nn.Linear)
    ]


def apply_lrp_on_vgg16(model, image):
    image = torch.unsqueeze(image, 0)
    layers = (
        list(model.vgg16._modules["features"])
        + [model.vgg16._modules["avgpool"]]
        + dense_to_conv(list(model.vgg16._modules["classifier"]))
    )
    linear_layer_indices = get_linear_layer_indices(model)
    number_of_layers = len(layers)
    activations = [image] + [None] * number_of_layers

    for layer_index in range(number_of_layers):
        if layer_index in linear_layer_indices and layer_index == 32:
            activations[layer_index] = activations[layer_index].reshape((1, 512, 7, 7))
        activation = layers[layer_index].forward(activations[layer_index])
        if isinstance(layers[layer_index], torch.nn.modules.pooling.AdaptiveAvgPool2d):
            activation = torch.flatten(activation, start_dim=1)
        activations[layer_index + 1] = activation

    output_activation = activations[-1].detach().cpu().numpy()
    selected_index = output_activation.argmax()
    one_hot_output = np.zeros_like(output_activation)
    one_hot_output[0, selected_index] = output_activation[0, selected_index]
    activations[-1] = torch.from_numpy(one_hot_output).float()
    relevances = [None] * number_of_layers + [activations[-1]]

    for layer_index in range(number_of_layers - 1, -1, -1):
        current = layers[layer_index]
        if isinstance(current, torch.nn.MaxPool2d):
            layers[layer_index] = torch.nn.AvgPool2d(2)
            current = layers[layer_index]
        if isinstance(current, (torch.nn.Conv2d, torch.nn.AvgPool2d, torch.nn.Linear)):
            activations[layer_index] = activations[layer_index].data.requires_grad_(True)
            if layer_index <= 16:
                rho = lambda parameter: parameter + 0.25 * parameter.clamp(min=0)
                increment = lambda value: value + 1e-9
            elif 17 <= layer_index <= 30:
                rho = lambda parameter: parameter
                increment = lambda value: (
                    value + 1e-9 + 0.25 * ((value**2).mean() ** 0.5).data
                )
            else:
                rho = lambda parameter: parameter
                increment = lambda value: value + 1e-9
            z = increment(
                new_layer(layers[layer_index], rho).forward(activations[layer_index])
            )
            s = (relevances[layer_index + 1] / z).data
            (z * s).sum().backward()
            c = activations[layer_index].grad
            relevances[layer_index] = (activations[layer_index] * c).data
        else:
            relevances[layer_index] = relevances[layer_index + 1]
    return relevances[0]


class GradCAM:
    def __init__(self, model):
        self.model = model
        self.activations = None
        self.gradients = None
        model.vgg16.features[28].register_forward_hook(self.save_activation)

    def save_activation(self, module, inputs, output):
        self.activations = output.detach()
        output.register_hook(self.save_gradient)

    def save_gradient(self, gradient):
        self.gradients = gradient.detach()

    def generate(self, image, target_index):
        self.model.zero_grad(set_to_none=True)
        image = image.clone().requires_grad_(True)
        logits = self.model(image)
        logits[0, target_index].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        heatmap = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        heatmap = torch.nn.functional.interpolate(
            heatmap,
            size=image.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        heatmap = heatmap.cpu().numpy()
        heatmap -= heatmap.min()
        return heatmap / (heatmap.max() + 1e-9)


def denormalize(image):
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    standard_deviation = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return torch.clamp(image.cpu() * standard_deviation + mean, 0, 1)


def seismic_rgb(values):
    values = np.clip(values, -1, 1)
    rgb = np.ones(values.shape + (3,), dtype=np.float32)
    positive = values >= 0
    negative = ~positive
    rgb[positive, 0] = 1.0
    rgb[positive, 1] = 1.0 - values[positive]
    rgb[positive, 2] = 1.0 - values[positive]
    rgb[negative, 0] = 1.0 + values[negative]
    rgb[negative, 1] = 1.0 + values[negative]
    rgb[negative, 2] = 1.0
    return np.clip(rgb * 255, 0, 255).astype(np.uint8)


def jet_rgb(values):
    values = np.clip(values, 0, 1)
    red = np.clip(1.5 - np.abs(4 * values - 3), 0, 1)
    green = np.clip(1.5 - np.abs(4 * values - 2), 0, 1)
    blue = np.clip(1.5 - np.abs(4 * values - 1), 0, 1)
    return np.clip(
        np.stack([red, green, blue], axis=-1) * 255,
        0,
        255,
    ).astype(np.uint8)


def build_three_panel(
    case_id,
    original,
    relevance,
    cam,
    target,
    prediction,
    probability,
):
    from PIL import Image, ImageDraw, ImageFont

    original_array = (original * 255).astype(np.uint8)
    relevance_array = seismic_rgb(relevance / (np.max(np.abs(relevance)) + 1e-9))
    cam_array = jet_rgb(cam)
    lrp_overlay = (
        0.5 * original_array.astype(np.float32)
        + 0.5 * relevance_array.astype(np.float32)
    ).astype(np.uint8)
    cam_overlay = (
        0.55 * original_array.astype(np.float32)
        + 0.45 * cam_array.astype(np.float32)
    ).astype(np.uint8)

    panel_size = 650
    canvas = Image.new("RGB", (2300, 940), "#F8FAFC")
    title_font = ImageFont.truetype(
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        31,
    )
    label_font = ImageFont.truetype(
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        22,
    )
    canvas_draw = ImageDraw.Draw(canvas)
    title = (
        f"Case {case_id}: dataset label={target}; model prediction={prediction}; "
        f"probability={probability:.3f}; explanation target={prediction}"
    )
    canvas_draw.text((55, 28), title, font=title_font, fill="#111827")

    panels = [
        (50, "A. Original MRI", original_array),
        (825, "B. Signed LRP overlay", lrp_overlay),
        (1600, "C. Grad-CAM overlay", cam_overlay),
    ]
    for left, label, array in panels:
        image = Image.fromarray(array).resize(
            (panel_size, panel_size),
            Image.Resampling.LANCZOS,
        )
        canvas.paste(image, (left, 140))
        canvas_draw.text((left, 100), label, font=label_font, fill="#111827")

    for left, colours, caption in (
        (825, ["#0000FF", "#FFFFFF", "#FF0000"], "negative  <  relevance  >  positive"),
        (1600, ["#000080", "#00FFFF", "#00FF00", "#FFFF00", "#FF0000"], "0  <  Grad-CAM activation  >  1"),
    ):
        bar_width = panel_size // len(colours)
        for index, colour in enumerate(colours):
            canvas_draw.rectangle(
                (
                    left + index * bar_width,
                    815,
                    left + (index + 1) * bar_width,
                    839,
                ),
                fill=colour,
                outline="#6B7280",
            )
        canvas_draw.text((left, 855), caption, font=label_font, fill="#111827")
    return canvas


def generate_explanations() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    full_train, test, _, _, test_loader = build_data()
    model = CNNModel()
    model.load_state_dict(
        torch.load(
            CHECKPOINTS / "vgg16_brain_best.pth",
            map_location="cpu",
        )
    )
    model.eval()

    targets_all = []
    predictions_all = []
    probabilities_all = []
    with torch.no_grad():
        for inputs, targets in test_loader:
            logits = model(inputs)
            probabilities = torch.softmax(logits, dim=1)
            targets_all.extend(targets.tolist())
            predictions_all.extend(logits.argmax(dim=1).tolist())
            probabilities_all.extend(probabilities.tolist())

    correct_indices = [
        index
        for index, (truth, prediction) in enumerate(zip(targets_all, predictions_all))
        if truth == prediction
    ]
    incorrect_indices = [
        index
        for index, (truth, prediction) in enumerate(zip(targets_all, predictions_all))
        if truth != prediction
    ]
    best_correct = max(
        correct_indices,
        key=lambda index: probabilities_all[index][predictions_all[index]],
    )
    if incorrect_indices:
        second_index = min(
            incorrect_indices,
            key=lambda index: probabilities_all[index][predictions_all[index]],
        )
        second_reason = "misclassified"
    else:
        remaining = [index for index in correct_indices if index != best_correct]
        second_index = min(
            remaining,
            key=lambda index: probabilities_all[index][predictions_all[index]],
        )
        second_reason = "low-confidence correct"

    grad_cam = GradCAM(model)
    rows = []
    for case_id, image_index, reason in (
        ("A", best_correct, "high-confidence correct"),
        ("B", second_index, second_reason),
    ):
        print(f"Generating explanations for Case {case_id}...", flush=True)
        image_path, dataset_index = test.samples[image_index]
        image, _ = test[image_index]
        model.zero_grad(set_to_none=True)
        print("Running LRP...", flush=True)
        relevance = apply_lrp_on_vgg16(model, image)
        relevance = relevance.sum(dim=1)[0].detach().cpu().numpy()
        limit = np.percentile(np.abs(relevance), 99)
        relevance = np.clip(relevance, -limit, limit)
        print("Running Grad-CAM...", flush=True)
        cam = grad_cam.generate(image.unsqueeze(0), predictions_all[image_index])
        print("Building comparison figure...", flush=True)
        original = denormalize(image).permute(1, 2, 0).numpy()
        normalised_lrp = relevance / (np.max(np.abs(relevance)) + 1e-9)
        lrp_positive = np.clip(normalised_lrp, 0, None)
        lrp_mask = lrp_positive >= np.percentile(lrp_positive, 90)
        cam_mask = cam >= np.percentile(cam, 90)
        grayscale = original.mean(axis=2)
        background = grayscale < 0.12
        height, width = cam.shape
        yy, xx = np.ogrid[:height, :width]
        lrp_y = float((yy * lrp_mask).sum() / max(lrp_mask.sum(), 1) / height)
        lrp_x = float((xx * lrp_mask).sum() / max(lrp_mask.sum(), 1) / width)
        cam_y = float((yy * cam_mask).sum() / max(cam_mask.sum(), 1) / height)
        cam_x = float((xx * cam_mask).sum() / max(cam_mask.sum(), 1) / width)
        intersection = np.logical_and(lrp_mask, cam_mask).sum()
        union = np.logical_or(lrp_mask, cam_mask).sum()
        map_correlation = float(
            np.corrcoef(lrp_positive.ravel(), cam.ravel())[0, 1]
        )

        label = test.classes[dataset_index]
        prediction = test.classes[predictions_all[image_index]]
        probability = probabilities_all[image_index][predictions_all[image_index]]
        figure = build_three_panel(
            case_id,
            original,
            relevance,
            cam,
            label,
            prediction,
            probability,
        )
        figure.save(FIGURES / f"comparison_case_{case_id}.png")
        print("Saved comparison figure.", flush=True)
        rows.append(
            {
                "case": case_id,
                "image_path": image_path,
                "dataset_label": label,
                "prediction": prediction,
                "probability": probability,
                "selection_reason": reason,
                "figure": f"comparison_case_{case_id}.png",
                "lrp_center_x": lrp_x,
                "lrp_center_y": lrp_y,
                "cam_center_x": cam_x,
                "cam_center_y": cam_y,
                "lrp_background_fraction": float(background[lrp_mask].mean()),
                "cam_background_fraction": float(background[cam_mask].mean()),
                "top_decile_jaccard": float(intersection / max(union, 1)),
                "positive_map_correlation": map_correlation,
            }
        )
    pd.DataFrame(rows).to_csv(OUTPUT / "explanation_cases.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "train", "explain"), required=True)
    parser.add_argument("--freeze-features", action="store_true")
    arguments = parser.parse_args()
    torch.set_num_threads(4)
    seed_everything()
    if arguments.mode == "smoke":
        smoke_test()
    elif arguments.mode == "explain":
        torch.set_num_threads(1)
        generate_explanations()
    else:
        full_training(arguments.freeze_features)
