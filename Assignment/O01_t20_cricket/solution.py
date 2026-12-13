import copy
import torch
import torch.nn as nn
import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, roc_auc_score

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


print("\n========== STEP 1: ENVIRONMENT SETUP ==========")
print(device)
df = pd.read_csv("t20_match_outcomes.csv")
df.info()
print(df.head())


print("\n========== STEP 2: DATASET LOADING ==========")
X = df.drop(columns=["match_won"]).to_numpy(dtype=np.float32)
y = df["match_won"].to_numpy(dtype=np.float32)
print(f'X shape: {X.shape} , y shape: {y.shape}')

print("\n========== STEP 3: DATA PREPROCESSING ==========")
x_train, x_test, y_train, y_test = train_test_split(X,y, test_size=0.25, random_state=SEED, stratify=y)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

print(f'x_train shape: {x_train_scaled.shape} , y_train shape: {y_train.shape}')


print("\n========== STEP 4: MODEL BUILDING ==========")
def augment_train_data(X_arr, y_arr, copies=4, noise_std=0.10, seed=SEED):
    rng = np.random.default_rng(seed)
    X_augmented = [X_arr]
    y_augmented = [y_arr]
    for _ in range(copies):
        noise = rng.normal(loc=0.0, scale=noise_std, size=X_arr.shape).astype(np.float32)
        X_augmented.append(X_arr + noise)
        y_augmented.append(y_arr)
    return np.vstack(X_augmented), np.concatenate(y_augmented)

x_train_aug, y_train_aug = augment_train_data(x_train_scaled, y_train)
print(f'Augmented x_train shape: {x_train_aug.shape} , Augmented y_train shape: {y_train_aug.shape}, Validation Sample : {x_test_scaled.shape}')


print("\n========== STEP 5: DATA LOADER CREATION ==========")
train_loader = DataLoader(
    TensorDataset(
        torch.from_numpy(x_train_aug),
        torch.from_numpy(y_train_aug).unsqueeze(1)
    ),
    batch_size=16,
    shuffle=True,
)

test_loader = DataLoader(
    TensorDataset(
        torch.from_numpy(x_test_scaled),
        torch.from_numpy(y_test).unsqueeze(1)
    ),
    batch_size=len(x_test_scaled),
    shuffle=False,
)
print(f'Train Loader: {len(train_loader)} batches, Test Loader: {len(test_loader)} batches')

print("\n========== STEP 6: MODEL DEFINITION ==========")

class t20MatchOutcomeModel(nn.Module):
    def __init__(self, input_dim=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(32, 16),
            nn.Tanh(),
            nn.Dropout(0.20),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x)

print("\n========== STEP 7: MODEL TRAINING ==========")

model = t20MatchOutcomeModel(input_dim=6).to(device)
print(model)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(),lr=0.005, weight_decay=1e-2)

epochs, patience = 300, 25

history = {
    "train_loss": [],
    "val_loss": [],
    "frob_norm": [],
}
best_weight = None
best_val_loss = float("inf")
epochs_since_improvement = 0
for epoch in range(epochs):
    model.train()
    running_train_loss = 0.0
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        optimizer.zero_grad()
        logits = model(batch_X)
        loss = criterion(logits, batch_y)

        loss.backward()
        optimizer.step()
        running_train_loss += loss.item() * batch_X.size(0)

    avg_train_loss = running_train_loss / len(train_loader.dataset)

    model.eval()
    with torch.no_grad():
        for val_X, val_y in test_loader:
            val_X, val_y = val_X.to(device), val_y.to(device)
            val_logits = model(val_X)
            avg_val_loss = criterion(val_logits, val_y).item()

    forb = sum(
        torch.norm(p, p='fro').item() for name, p in model.named_parameters() if 'weight' in name
    )
    history['train_loss'].append(avg_train_loss)
    history['val_loss'].append(avg_val_loss)
    history['frob_norm'].append(forb)

    if avg_val_loss < best_val_loss -1e-4:
        best_val_loss = avg_val_loss
        best_weight = copy.deepcopy(model.state_dict())
        epochs_since_improvement = 0
    else:
        epochs_since_improvement += 1
        if epochs_since_improvement >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

if best_weight is not None:
    model.load_state_dict(best_weight)
print(f"Best Validation Loss: {best_val_loss:.4f} at epoch {epoch+1 - epochs_since_improvement}")

print("\n========== STEP 8: MODEL EVALUATION ==========")


# Plot Loss & Frobenius Norm curves
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(history["train_loss"], label="Train Loss (Augmented)")
axes[0].plot(history["val_loss"], label="Validation Loss")
axes[0].set_title("Binary Cross-Entropy Loss vs. Epochs")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()

axes[1].plot(history["frob_norm"], color="purple")
axes[1].set_title("Total Weight Frobenius Norm (L2 Regularization)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Frobenius Norm")
plt.tight_layout()
plt.show()


model.eval()
with torch.no_grad():
    val_tensor = torch.tensor(x_test_scaled).to(device)
    val_probs = torch.sigmoid(model(val_tensor)).cpu().numpy().ravel()


print(f"ROC-AUC Score: {roc_auc_score(y_test, val_probs):.4f}")

for treshold in [0.3, 0.5, 0.7]:
    preds = (val_probs >= treshold).astype(int)
    acc = accuracy_score(y_test, preds)
    print(f"Threshold: {treshold:.1f} | Accuracy: {acc:.2%}")

final_preds = (val_probs >= 0.5).astype(int)
cm = confusion_matrix(y_test, final_preds)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=["Lost", "Won"], yticklabels=["Lost", "Won"])
plt.title("Confusion Matrix (Threshold=0.5)")
plt.xlabel("Predicted Outcome")
plt.ylabel("True Outcome")
plt.show()

unseen_match = np.array([[0.55, 0.45, 0.60, 0.50, 0.40, 0.70]], dtype=np.float32)
unseen_match_scaled = scaler.transform(unseen_match)

with torch.no_grad():
    win_prob = torch.sigmoid(model(torch.tensor(unseen_match_scaled).to(device))).item()
print(f"\nPredicted Probability of Winning for the Unseen Match: {win_prob:.4f}")