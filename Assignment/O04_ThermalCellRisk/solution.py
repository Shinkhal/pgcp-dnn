import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score


SEED = 42

FEATURE_COLS = [
    "cell_v_max",
    "temp_delta_c",
    "ir_mohm",
    "c_rate_chg",
    "soc_pct",
    "cool_flow_lpm",
]


def set_seed(seed: int = SEED) -> torch.device:
    """Set NumPy/PyTorch seeds and return execution device."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    return device


def load_and_split_data(
    csv_path: str = "battery_pack_events.csv",
    test_size: float = 0.25,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Load battery telemetry CSV, perform stratified 75/25 split,
    and fit StandardScaler strictly on the training fold.
    """

    df = pd.read_csv(csv_path)
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df["thermal_alert"].to_numpy(dtype=np.float32)

    # TODO 1: Stratified 75/25 split
    # Use test_size=test_size, stratify=y, random_state=seed
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(X,y, test_size=test_size, stratify=y, random_state=seed)


    # TODO 2: Fit StandardScaler only on training data
    # Transform both splits and convert them to float32
    scaler = StandardScaler()
    X_train, X_val = scaler.fit_transform(X_train_raw), scaler.transform(X_val_raw)

    return X_train, X_val, y_train, y_val, scaler


def augment_train_data(
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    replicas: int = 4,
    sigma: float = 0.11,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return original training rows plus `replicas` Gaussian-jittered copies.
    Preserve corresponding labels and use a local random generator.
    """

    # TODO 3: Generate Gaussian noise using local RNG(seed)
    # Mean = 0.0, standard deviation = sigma
    # Noise shape must match X_arr.shape
    # Stack original and augmented features and concatenate labels
    rng = np.random.default_rng(seed)
    X_list = [X_arr]
    y_list = [y_arr]
    for _ in range(replicas):
        noise = rng.normal(loc=0.0, scale=sigma, size=X_arr.shape).astype(np.float32)
        X_list.append(X_arr + noise)
        y_list.append(y_arr)
    return np.vstack(X_list), np.concatenate(y_list)


def build_dataloaders(
    X_train_aug: np.ndarray,
    y_train_aug: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int = 14,
) -> tuple[DataLoader, DataLoader]:
    """Create DataLoaders for augmented training and untouched validation."""

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_train_aug.astype(np.float32)),
            torch.from_numpy(y_train_aug.astype(np.float32)).unsqueeze(1),
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_val.astype(np.float32)),
            torch.from_numpy(y_val.astype(np.float32)).unsqueeze(1),
        ),
        batch_size=len(X_val),
        shuffle=False,
    )

    return train_loader, val_loader


class BatteryRiskNet(nn.Module):
    """Binary classifier (6 -> 32 -> 16 -> 1) returning raw logits."""

    def __init__(self, in_features: int = 6):
        super().__init__()

        # TODO 4: Define the neural network architecture
        # Linear(in_features, 32)
        # Tanh
        # Dropout(0.30)
        # Linear(32, 16)
        # ReLU
        # Dropout(0.20)
        # Linear(16, 1)
        # Return raw logits without Sigmoid

        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.Tanh(),
            nn.Dropout(0.30),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_weight_frobenius_norm(model: nn.Module) -> float:
    """Sum Frobenius norms of all weight tensors, excluding biases."""

    # TODO 7: Compute total Frobenius norm across weight parameters
    sum = 0.0
    for name, param in model.named_parameters():
        if "weight" in name:
            sum += torch.norm(param, p="fro").item()
    return sum


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 350,
    patience: int = 28,
    lr: float = 2.5e-3,
    weight_decay: float = 1.5e-2,
    min_delta: float = 1e-4,
) -> tuple[nn.Module, dict[str, list[float]], float]:
    """
    Train using BCEWithLogitsLoss, Adam with L2 regularization,
    Frobenius norm tracking and early stopping.
    """

    criterion = nn.BCEWithLogitsLoss()

    # TODO 5: Initialize Adam optimizer
    # Use lr=lr and weight_decay=weight_decay
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_loss = float("inf")
    best_state = None
    stale = 0

    history = {
        "train_loss": [],
        "val_loss": [],
        "frob_norm": [],
    }

    for epoch in range(1, epochs + 1):

        model.train()
        train_loss_sum = 0.0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            # TODO 6: Complete the training loop
            # Clear gradients
            # Forward propagation
            # Calculate BCE loss
            # Backward propagation
            # Update model parameters
            # Accumulate weighted training loss
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * xb.size(0)

        train_loss = train_loss_sum / len(train_loader.dataset)

        model.eval()

        with torch.no_grad():
            vx, vy = next(iter(val_loader))
            val_loss = criterion(
                model(vx.to(device)), vy.to(device)
            ).item()

        frob = compute_weight_frobenius_norm(model)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["frob_norm"].append(frob)

        # TODO 8: Implement early stopping
        # Check improvement using min_delta
        # Save best model state using copy.deepcopy()
        # Reset stale counter on improvement
        # Increment stale counter otherwise
        # Stop training when stale >= patience
        if val_loss < best_loss - min_delta:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(f"\nEarly stopping triggered at epoch {epoch}.")
                break

    # Restore best model parameters
    if best_state is not None:
        model.load_state_dict(best_state)

    print(f"Best validation loss: {best_loss:.4f}")

    return model, history, best_loss


def evaluate_and_infer(
    model: nn.Module,
    scaler: StandardScaler,
    X_val: np.ndarray,
    y_val: np.ndarray,
    history: dict[str, list[float]],
    device: torch.device,
    unseen_cell: list[float],
    thresholds: tuple[float, ...] = (0.3, 0.5, 0.7),
) -> None:
    """
    Plot training curves, evaluate validation performance,
    and predict thermal runaway risk for an unseen cell.
    """

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history["train_loss"], label="Train")
    ax1.plot(history["val_loss"], label="Validation")
    ax1.set_title("BCE Loss vs Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()

    ax2.plot(history["frob_norm"], color="purple", label="Frobenius Norm")
    ax2.set_title("Weight Frobenius Norm")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Frobenius Norm")
    ax2.legend()

    plt.tight_layout()
    plt.show()

    model.eval()

    with torch.no_grad():
        val_probs = torch.sigmoid(
            model(torch.from_numpy(X_val).to(device))
        ).cpu().numpy().ravel()

    print(f"ROC-AUC: {roc_auc_score(y_val, val_probs):.4f}")

    # TODO 9: Model evaluation
    # Calculate accuracy for thresholds 0.3, 0.5 and 0.7
    # Generate confusion matrix at threshold 0.5
    # Plot confusion matrix using seaborn
    # Class labels: Nominal (0), Alert (1)
    for thresh in thresholds:
        y_pred = (val_probs >= thresh).astype(int)
        acc = accuracy_score(y_val, y_pred)
        print(f"Threshold {thresh:.2f} -> Accuracy: {acc:.4f}")

    cm = confusion_matrix(y_val, (val_probs >= 0.5).astype(int), labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Nominal", "Alert"],
                yticklabels=["Nominal", "Alert"])
    plt.title("Confusion Matrix (Threshold = 0.5)")
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.tight_layout()
    plt.show()

    # TODO 10: Unseen cell prediction
    # Convert unseen_cell into a 2D NumPy array
    # Standardize using the existing scaler
    # Convert to float32 tensor and move to device
    # Apply model and Sigmoid without gradient tracking
    # Print thermal alert probability and predicted class

    unseen_arr = np.array(unseen_cell, dtype=np.float32).reshape(1, -1)
    unseen_scaled = scaler.transform(unseen_arr)
    with torch.no_grad():
        prob = torch.sigmoid(model(torch.from_numpy(unseen_scaled).to(device))).item()

    print("Unseen cell thermal alert probability:", prob)


def main() -> None:

    device = set_seed(SEED)

    X_train, X_val, y_train, y_val, scaler = load_and_split_data(
        "battery_pack_events.csv"
    )

    X_train_aug, y_train_aug = augment_train_data(
        X_train, y_train, replicas=4, sigma=0.11, seed=SEED
    )

    train_loader, val_loader = build_dataloaders(
        X_train_aug, y_train_aug, X_val, y_val, batch_size=14
    )

    model = BatteryRiskNet(in_features=len(FEATURE_COLS)).to(device)

    model, history, _ = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=350,
        patience=28,
        lr=2.5e-3,
        weight_decay=1.5e-2,
        min_delta=1e-4,
    )

    unseen_cell = [4.24, 14.5, 38.0, 1.4, 88.0, 2.1]

    evaluate_and_infer(
        model=model,
        scaler=scaler,
        X_val=X_val,
        y_val=y_val,
        history=history,
        device=device,
        unseen_cell=unseen_cell,
        thresholds=(0.3, 0.5, 0.7),
    )


if __name__ == "__main__":
    main()