import copy
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix


# Step 1: Environment Setup
print("\n========== STEP 1: ENVIRONMENT SETUP ==========")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# Step 2: Dataset Loading
print("\n========== STEP 2: DATASET LOADING ==========")

df = pd.read_csv("grid_sag_events.csv")
df.info()
print(df.head())

# Separate features and target variable
X = df.drop(columns=["sag_event"]).to_numpy(dtype=np.float32)
y = df["sag_event"].to_numpy(dtype=np.float32)

print(f"X shape: {X.shape}, y shape: {y.shape}")


# Step 3: Data Preprocessing
print("\n========== STEP 3: DATA PREPROCESSING ==========")

# Split dataset into 80% training and 20% validation
X_train, x_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

# Standardize features using training statistics
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
x_val_scaled = scaler.transform(x_val).astype(np.float32)

print(f"Training shape: {x_train_scaled.shape}")
print(f"Validation shape: {x_val_scaled.shape}")


# Step 4: Data Augmentation
print("\n========== STEP 4: DATA AUGMENTATION ==========")


def jitter_fold(X_arr, y_arr, replicas=4, sigma=0.09, seed=SEED):
    rng = np.random.default_rng(seed)

    # Preserve original features and labels
    xs = [X_arr]
    ys = [y_arr]

    for _ in range(replicas):
        # Generate Gaussian noise and add to original features
        noise = rng.normal(
            0.0, sigma, size=X_arr.shape
        ).astype(np.float32)

        xs.append(X_arr + noise)
        ys.append(y_arr)

    # Combine original and augmented samples
    return np.vstack(xs), np.concatenate(ys)


X_aug, y_aug = jitter_fold(x_train_scaled, y_train)

print(f"Original training samples: {len(X_train)}")
print(f"Augmented training samples: {len(X_aug)}")
print(f"Augmented X shape: {X_aug.shape}, y shape: {y_aug.shape}")


# Step 5: DataLoader Creation
print("\n========== STEP 5: DATALOADER CREATION ==========")

# unsqueeze(1) changes labels from (N,) to (N, 1)
tr_loader = DataLoader(
    TensorDataset(
        torch.from_numpy(X_aug),
        torch.from_numpy(y_aug).unsqueeze(1)
    ),
    batch_size=12,
    shuffle=True
)

va_loader = DataLoader(
    TensorDataset(
        torch.from_numpy(x_val_scaled),
        torch.from_numpy(y_val).unsqueeze(1)
    ),
    batch_size=len(x_val_scaled),
    shuffle=False
)

print(f"Training batches: {len(tr_loader)}")
print(f"Validation batches: {len(va_loader)}")


# Step 6: Model Definition
print("\n========== STEP 6: MODEL DEFINITION ==========")


class GridSagNet(nn.Module):
    def __init__(self, d_in=6):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(d_in, 36),  # First hidden layer
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(36, 18),    # Second hidden layer
            nn.Tanh(),
            nn.Dropout(0.20),
            nn.Linear(18, 1)      # Output layer returns logits
        )

    def forward(self, x):
        return self.net(x)


model = GridSagNet(X.shape[1]).to(device)

# BCEWithLogitsLoss internally applies Sigmoid
loss_fn = nn.BCEWithLogitsLoss()

# Adam optimizer with L2 regularization
optimizer = torch.optim.Adam(
    model.parameters(), lr=3e-3, weight_decay=2e-2
)

print(model)
print("Loss Function: BCEWithLogitsLoss")
print("Optimizer: Adam")
print("Learning Rate: 0.003")
print("Weight Decay: 0.02")


# Step 7: Model Training and Early Stopping
print("\n========== STEP 7: MODEL TRAINING ==========")

epochs, patience, min_delta = 300, 25, 1e-4

best_val = float("inf")
best_state = None
best_epoch = 0
wait = 0

history = {
    "train_loss": [],
    "val_loss": [],
    "frob_sum": []
}

for epoch in range(1, epochs + 1):

    # Training mode enables dropout
    model.train()
    loss_sum = 0.0

    for xb, yb in tr_loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()       # Clear previous gradients
        logits = model(xb)          # Forward propagation
        loss = loss_fn(logits, yb)  # Calculate loss
        loss.backward()             # Backpropagation
        optimizer.step()            # Update parameters

        loss_sum += loss.item() * xb.size(0)

    avg_loss = loss_sum / len(tr_loader.dataset)

    # Validation mode disables dropout
    model.eval()

    with torch.no_grad():
        vx, vy = next(iter(va_loader))
        vx, vy = vx.to(device), vy.to(device)
        val_loss = loss_fn(model(vx), vy).item()

    # Calculate sum of Frobenius norms of weight matrices
    frob = sum(
        torch.norm(p, p="fro").item()
        for name, p in model.named_parameters()
        if "weight" in name
    )

    # Store metrics for visualization
    history["train_loss"].append(avg_loss)
    history["val_loss"].append(val_loss)
    history["frob_sum"].append(frob)

    if epoch == 1 or epoch % 10 == 0:
        print(
            f"Epoch {epoch:3d}/{epochs} | "
            f"Train Loss: {avg_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Frob Norm: {frob:.4f}"
        )

    # Save best model whenever validation loss improves
    if val_loss < best_val - min_delta:
        best_val = val_loss
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = epoch
        wait = 0
    else:
        wait += 1

        if wait >= patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break

# Restore best model weights after training
if best_state is not None:
    model.load_state_dict(best_state)

print(f"\nBest Validation Loss: {best_val:.4f}")
print(f"Best Epoch: {best_epoch}")


# Step 8: Training Visualization
print("\n========== STEP 8: TRAINING VISUALIZATION ==========")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history["train_loss"], label="Train Loss")
ax1.plot(history["val_loss"], label="Validation Loss")
ax1.set_title("BCE Loss vs Epoch")
ax1.set_xlabel("Epoch Index")
ax1.set_ylabel("Loss")
ax1.legend()

ax2.plot(history["frob_sum"], color="teal", label="Frobenius Norm")
ax2.set_title("Weight Frobenius Norm")
ax2.set_xlabel("Epoch Index")
ax2.set_ylabel("Norm")
ax2.legend()

plt.tight_layout()
plt.show()


# Step 9: Model Evaluation
print("\n========== STEP 9: MODEL EVALUATION ==========")

model.eval()

with torch.no_grad():
    # Convert logits into probabilities using Sigmoid
    probs = torch.sigmoid(
        model(torch.from_numpy(x_val_scaled).to(device))
    ).cpu().numpy().ravel()

print(f"ROC-AUC Score: {roc_auc_score(y_val, probs):.4f}")

# Compare accuracy at different classification thresholds
for t in [0.25, 0.5, 0.75]:
    preds = (probs >= t).astype(int)
    acc = accuracy_score(y_val, preds)
    print(f"Threshold: {t:.2f} | Accuracy: {acc:.2%}")


# Step 10: Confusion Matrix
print("\n========== STEP 10: CONFUSION MATRIX ==========")

final_preds = (probs >= 0.5).astype(int)
cm = confusion_matrix(y_val, final_preds, labels=[0, 1])

print(cm)

plt.figure(figsize=(5, 4))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Normal", "Sag"],
    yticklabels=["Normal", "Sag"]
)

plt.title("Confusion Matrix (Threshold = 0.5)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()


# Step 11: Unseen Data Prediction
print("\n========== STEP 11: UNSEEN DATA PREDICTION ==========")

probe = np.array(
    [[0.91, 6.2, 3.8, 142.0, 0.86, 79.0]],
    dtype=np.float32
)

# Scale unseen input using the existing scaler
probe_scaled = scaler.transform(probe).astype(np.float32)

model.eval()

with torch.no_grad():
    p_sag = torch.sigmoid(
        model(torch.from_numpy(probe_scaled).to(device))
    ).item()

print(f"Sag Probability: {p_sag:.2%}")
print(f"Predicted Class: {int(p_sag >= 0.5)}")
print(f"Predicted Status: {'SAG EVENT' if p_sag >= 0.5 else 'NORMAL'}")

print("\n========== EXECUTION COMPLETED ==========")