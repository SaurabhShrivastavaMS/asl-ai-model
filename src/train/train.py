import os
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, random_split

from ..data.dataset import ASLDataset
from ..models.lstm_model import ASLLSTM


# -----------------------------
# CONFIG
# -----------------------------
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 0.001

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "lstm_v1.pth")


# -----------------------------
# DEVICE
# -----------------------------
device = torch.device("cpu")
print("Using device:", device)


# -----------------------------
# LOAD DATASET
# -----------------------------
dataset = ASLDataset()

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size]
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE
)


# -----------------------------
# MODEL
# -----------------------------
model = ASLLSTM()
model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# -----------------------------
# TRAIN LOOP
# -----------------------------
for epoch in range(EPOCHS):

    model.train()

    running_loss = 0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        # Forward
        outputs = model(X_batch)

        loss = criterion(outputs, y_batch)

        # Backprop
        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)


    # -------------------------
    # VALIDATION
    # -------------------------
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for X_batch, y_batch in val_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            outputs = model(X_batch)

            _, predicted = torch.max(outputs, 1)

            total += y_batch.size(0)

            correct += (predicted == y_batch).sum().item()

    accuracy = 100 * correct / total

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Loss: {avg_loss:.4f} "
        f"Val Acc: {accuracy:.2f}%"
    )


# -----------------------------
# SAVE MODEL
# -----------------------------
os.makedirs(MODEL_DIR, exist_ok=True)

torch.save(
    model.state_dict(),
    MODEL_PATH
)

print(f"\nModel saved to {MODEL_PATH}")