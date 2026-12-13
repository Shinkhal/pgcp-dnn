# ============================================================
# CLOUD SLA BREACH PREDICTION USING PYTORCH
# ============================================================

# Step 1: Import libraries and configure environment

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import copy

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("\n========== STEP 1: ENVIRONMENT SETUP ==========")
print("Using device:", device)


# Step 2: Load and explore the dataset

print("\n========== STEP 2: DATASET LOADING ==========")

df = pd.read_csv("cloud_sla_breaches.csv")
df.info()

print("\nFirst Five Records:")
print(df.head())

# Separate input features and target variable
X = df.drop(columns=["sla_breached"]).to_numpy(dtype=np.float32)
y = df["sla_breached"].to_numpy(dtype=np.float32)

print("\nX shape:", X.shape)
print("y shape:", y.shape)


# Step 3: Split and standardize the dataset

print("\n========== STEP 3: DATA PREPROCESSING ==========")

# Split dataset into 80% training and 20% validation
x_train, x_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

# Fit scaler on training data only to prevent data leakage
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train).astype(np.float32)
x_val = scaler.transform(x_val).astype(np.float32)

print("Training shape   :", x_train.shape)
print("Validation shape :", x_val.shape)
print("Standardization completed.")


# Step 4: Data augmentation using Gaussian noise

print("\n========== STEP 4: DATA AUGMENTATION ==========")


def augment_train_data(X_arr, y_arr, copies=4, noise_std=0.10, seed=SEED):
    rng = np.random.default_rng(seed)

    # Preserve original features and labels
    X_augmented = [X_arr]
    y_augmented = [y_arr]

    for _ in range(copies):
        # Generate Gaussian noise and add it to the original features
        noise = rng.normal(
            loc=0.0, scale=noise_std, size=X_arr.shape
        ).astype(np.float32)

        X_noisy = X_arr + noise
        X_augmented.append(X_noisy)
        y_augmented.append(y_arr)

    # Combine original and augmented samples
    return np.vstack(X_augmented), np.concatenate(y_augmented)


x_train_aug, y_train_aug = augment_train_data(
    x_train, y_train, copies=4, noise_std=0.10, seed=SEED
)

print("Original training samples  :", len(x_train))
print("Augmented training samples :", len(x_train_aug))
print("Validation samples         :", len(x_val))
print("Augmented X shape          :", x_train_aug.shape)
print("Augmented y shape          :", y_train_aug.shape)


# Step 5: Create TensorDataset and DataLoader

print("\n========== STEP 5: DATALOADER CREATION ==========")

# unsqueeze(1) converts labels from (N,) to (N, 1)
train_loader = DataLoader(
    TensorDataset(
        torch.from_numpy(x_train_aug),
        torch.from_numpy(y_train_aug).unsqueeze(1)
    ),
    batch_size=16,
    shuffle=True
)

# Validation data is not augmented or shuffled
val_loader = DataLoader(
    TensorDataset(
        torch.from_numpy(x_val),
        torch.from_numpy(y_val).unsqueeze(1)
    ),
    batch_size=len(x_val),
    shuffle=False
)

print("Batch size         :", 16)
print("Training batches   :", len(train_loader))
print("Validation batches :", len(val_loader))


# Step 6: Build the neural network

print("\n========== STEP 6: MODEL ARCHITECTURE ==========")


class SlaBreachNet(nn.Module):
    def __init__(self, in_features=6):
        super().__init__()

        self.nn = nn.Sequential(
            nn.Linear(in_features, 24),  # First hidden layer
            nn.ReLU(),                   # ReLU activation
            nn.Dropout(0.25),            # Drop 25% of activations
            nn.Linear(24, 12),           # Second hidden layer
            nn.Tanh(),                   # Tanh activation
            nn.Dropout(0.15),            # Drop 15% of activations
            nn.Linear(12, 1)             # Output layer (raw logits)
        )

    def forward(self, x):
        return self.nn(x)


model = SlaBreachNet(in_features=X.shape[1]).to(device)

# BCEWithLogitsLoss internally combines Sigmoid and BCE loss
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

print(model)
print("\nLoss Function : BCEWithLogitsLoss")
print("Optimizer     : Adam")
print("Learning Rate :", 1e-2)


# Step 7: Configure early stopping and training history

print("\n========== STEP 7: MODEL TRAINING ==========")

epochs, patience = 300, 25
best_loss = float("inf")
best_state = None
best_epoch = 0
stale = 0

history = {
    "train_loss": [],
    "val_loss": [],
    "frob_norm": [],
}

print("Maximum Epochs :", epochs)
print("Patience       :", patience)

print(f"\n{'Epoch':<10}{'Train Loss':<15}{'Val Loss':<15}{'Frob Norm':<15}")
print("-" * 55)

for epoch in range(1, epochs + 1):

    # Training mode enables dropout
    model.train()
    train_loss_sum = 0.0

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()          # Clear previous gradients
        logits = model(xb)             # Forward propagation
        loss = criterion(logits, yb)   # Calculate loss
        loss.backward()                # Backward propagation
        optimizer.step()               # Update model parameters

        train_loss_sum += loss.item() * xb.size(0)

    # Average training loss across all samples
    train_loss = train_loss_sum / len(train_loader.dataset)

    # Evaluation mode disables dropout
    model.eval()

    with torch.no_grad():
        vx, vy = next(iter(val_loader))
        val_loss = criterion(model(vx.to(device)), vy.to(device)).item()

    # Sum of Frobenius norms of all weight matrices
    frob = sum(
        torch.norm(param, p="fro").item()
        for name, param in model.named_parameters()
        if "weight" in name
    )

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["frob_norm"].append(frob)

    # Print training progress every 10 epochs
    if epoch == 1 or epoch % 10 == 0:
        print(f"{epoch:<10}{train_loss:<15.6f}{val_loss:<15.6f}{frob:<15.6f}")

    # Early stopping: save model whenever validation loss improves
    if val_loss < best_loss - 1e-4:
        best_loss = val_loss
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = epoch
        stale = 0
    else:
        stale += 1

        if stale >= patience:
            print(f"\nEarly stopping triggered at epoch {epoch}.")
            break

# Restore the best model parameters
if best_state is not None:
    model.load_state_dict(best_state)

print("\n---------- Training Summary ----------")
print("Epochs completed     :", epoch)
print("Best epoch           :", best_epoch)
print(f"Best validation loss : {best_loss:.6f}")


# Step 8: Plot training loss and Frobenius norm

print("\n========== STEP 8: TRAINING VISUALIZATION ==========")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history["train_loss"], label="Train")
ax1.plot(history["val_loss"], label="Val")
ax1.set_title("BCE Loss vs Epoch")
ax1.set_xlabel("Epoch Index")
ax1.set_ylabel("Loss")
ax1.legend()

ax2.plot(history["frob_norm"], color="purple", label="Frobenius Norm")
ax2.set_title("Weight Frobenius Norm")
ax2.set_xlabel("Epoch Index")
ax2.set_ylabel("Frobenius Norm")
ax2.legend()

plt.tight_layout()
plt.show()


# Step 9: Evaluate model and compare thresholds

print("\n========== STEP 9: MODEL EVALUATION ==========")

model.eval()

with torch.no_grad():
    # Convert raw logits into probabilities using Sigmoid
    val_probs = torch.sigmoid(
        model(torch.from_numpy(x_val).to(device))
    ).cpu().numpy().ravel()

print(f"ROC-AUC Score: {roc_auc_score(y_val, val_probs):.4f}")

print("\nThreshold Analysis:")
print(f"{'Threshold':<15}{'Accuracy':<15}")
print("-" * 30)

for thresh in [0.3, 0.5, 0.7]:
    preds = (val_probs >= thresh).astype(int)
    print(f"{thresh:<15.1f}{accuracy_score(y_val, preds):.2%}")


# Step 10: Confusion matrix

print("\n========== STEP 10: CONFUSION MATRIX ==========")

cm = confusion_matrix(y_val, (val_probs >= 0.5).astype(int), labels=[0, 1])

print("Classification Threshold: 0.5")
print(cm)

plt.figure(figsize=(4.5, 3.8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Healthy (0)", "Breach (1)"],
    yticklabels=["Healthy (0)", "Breach (1)"]
)

plt.title("Confusion Matrix (Threshold = 0.5)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()


# Step 11: Predict unseen data

print("\n========== STEP 11: UNSEEN DATA PREDICTION ==========")

unseen_window = np.array(
    [[78.0, 460.0, 2.8, 64.0, 130.0, 0.6]],
    dtype=np.float32
)

# Transform unseen data using the existing scaler
unseen_scaled = scaler.transform(unseen_window).astype(np.float32)

with torch.no_grad():
    breach_prob = torch.sigmoid(
        model(torch.from_numpy(unseen_scaled).to(device))
    ).item()

print("Input Window       :", unseen_window[0])
print(f"Breach Probability : {breach_prob:.2%}")
print(f"Predicted Status   : {'BREACH' if breach_prob >= 0.5 else 'HEALTHY'}")

print("\n================ EXECUTION COMPLETED ================")