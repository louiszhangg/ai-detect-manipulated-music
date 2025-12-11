import os
import torch
import soundfile as sf
from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchaudio.transforms import MelSpectrogram, AmplitudeToDB
import torchaudio
import csv
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

DATA_DIR = "augmented_data"
SAMPLE_RATE = 16000
CLIP_DURATION = 5  # seconds
NUM_SAMPLES = SAMPLE_RATE * CLIP_DURATION


class MusicDataset(Dataset):
    def __init__(self, root):
        self.paths = []
        self.labels = []

        for label, folder in enumerate(["non-ai", "ai"]):
            full_path = os.path.join(root, folder)
            for f in os.listdir(full_path):
                if f.endswith(".wav"):
                    self.paths.append(os.path.join(full_path, f))
                    self.labels.append(label)

        self.mel = MelSpectrogram(sample_rate=SAMPLE_RATE, n_mels=64)
        self.db = AmplitudeToDB()

        # Precompute valid indices
        self.valid_indices = []
        for i, path in enumerate(self.paths):
            try:
                data, sr = sf.read(path, dtype="float32")
                if data.size > 0:
                    self.valid_indices.append(i)
            except Exception:
                print(f"Skipping invalid file at init: {path}")

    def load_audio(self, path):
        try:
            data, sr = sf.read(path, dtype="float32")
            if data.size == 0:
                raise ValueError("Empty file")

            audio = torch.from_numpy(data.T if data.ndim > 1 else data).float()
            if audio.ndim == 1:
                audio = audio.unsqueeze(0)

            if audio.shape[0] > 1:
                audio = torch.mean(audio, dim=0, keepdim=True)

            if sr != SAMPLE_RATE:
                audio = torchaudio.functional.resample(audio, orig_freq=sr, new_freq=SAMPLE_RATE)

            if audio.shape[1] < NUM_SAMPLES:
                audio = torch.nn.functional.pad(audio, (0, NUM_SAMPLES - audio.shape[1]))
            else:
                audio = audio[:, :NUM_SAMPLES]

            return audio

        except Exception as e:
            print(f"Skipping invalid/corrupt file: {path}, reason: {e}")
            return None

    def __getitem__(self, idx):
        actual_idx = self.valid_indices[idx]
        audio = self.load_audio(self.paths[actual_idx])
        if audio is None:
            # In case load_audio fails mid-training (rare), return a zero tensor
            audio = torch.zeros((1, NUM_SAMPLES), dtype=torch.float32)
        label = torch.tensor(self.labels[actual_idx]).long()

        mel = self.mel(audio)
        mel = self.db(mel)
        return mel, label

    def __len__(self):
        return len(self.valid_indices)


# -----------------------------
# Model (simple, fast CNN)
# -----------------------------
class AudioCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        x = self.net(x)
        x = x.view(x.shape[0], -1)
        return self.fc(x)


# -----------------------------
# Data loaders
# -----------------------------
dataset = MusicDataset(DATA_DIR)

# Build index list
indices = list(range(len(dataset)))
labels = [dataset.labels[i] for i in dataset.valid_indices]

# Train / temp (80 / 20)
train_idx, temp_idx = train_test_split(
    indices,
    test_size=0.2,
    stratify=labels,
    random_state=42
)

# Validation / test (10 / 10)
val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.5,
    stratify=[labels[i] for i in temp_idx],
    random_state=42
)

train_loader = DataLoader(Subset(dataset, train_idx), batch_size=16, shuffle=True)
val_loader   = DataLoader(Subset(dataset, val_idx), batch_size=16, shuffle=False)
test_loader  = DataLoader(Subset(dataset, test_idx), batch_size=16, shuffle=False)

csv_file = "training_stats.csv"
with open(csv_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch", "train_loss", "train_acc", "val_acc", "precision", "recall", "f1"])

# -----------------------------
# Training
# -----------------------------
model = AudioCNN().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
loss_fn = nn.CrossEntropyLoss()

EPOCHS = 12  # ~30–45 minutes on most GPUs

print("Starting training...")
best_val_f1 = 0.0
best_state = None
for epoch in range(EPOCHS):
    # -------- TRAIN --------
    model.train()
    train_loss = 0
    train_correct = 0
    train_total = 0

    for mel, label in train_loader:
        mel = mel.to(DEVICE)
        label = label.to(DEVICE)

        preds = model(mel)
        loss = loss_fn(preds, label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        train_correct += (preds.argmax(dim=1) == label).sum().item()
        train_total += label.size(0)

    train_acc = train_correct / train_total

    # -------- VALIDATION --------
    model.eval()
    val_preds = []
    val_labels = []
    val_loss = 0

    with torch.no_grad():
        for mel, label in val_loader:
            mel = mel.to(DEVICE)
            label = label.to(DEVICE)

            preds = model(mel)
            loss = loss_fn(preds, label)

            val_loss += loss.item()
            val_preds.extend(preds.argmax(dim=1).cpu().numpy())
            val_labels.extend(label.cpu().numpy())

    val_acc = sum(p == l for p, l in zip(val_preds, val_labels)) / len(val_labels)
    precision = precision_score(val_labels, val_preds, zero_division=0)
    recall = recall_score(val_labels, val_preds, zero_division=0)
    f1 = f1_score(val_labels, val_preds, zero_division=0)
    if f1 > best_val_f1:
        best_val_f1 = f1
        best_state = model.state_dict()

    with open(csv_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            epoch + 1,
            train_loss / len(train_loader),
            train_acc,
            val_acc,
            precision,
            recall,
            f1
        ])

    print(
        f"Epoch {epoch+1}/{EPOCHS} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Val Acc: {val_acc:.4f} | "
        f"F1: {f1:.4f}"
    )

# -----------------------------
# Final test evaluation
# -----------------------------
model.load_state_dict(best_state)
print(f"\nLoaded best model (Val F1 = {best_val_f1:.4f})")
model.eval()
test_preds = []
test_labels = []

with torch.no_grad():
    for mel, label in test_loader:
        mel = mel.to(DEVICE)
        label = label.to(DEVICE)

        preds = model(mel)
        test_preds.extend(preds.argmax(dim=1).cpu().numpy())
        test_labels.extend(label.cpu().numpy())

test_acc = sum(p == l for p, l in zip(test_preds, test_labels)) / len(test_labels)
test_precision = precision_score(test_labels, test_preds, zero_division=0)
test_recall = recall_score(test_labels, test_preds, zero_division=0)
test_f1 = f1_score(test_labels, test_preds, zero_division=0)

print("\nFinal TEST results:")
print(f"Accuracy: {test_acc:.4f}")
print(f"Precision: {test_precision:.4f}")
print(f"Recall: {test_recall:.4f}")
print(f"F1: {test_f1:.4f}")

# -----------------------------
# OPTIONAL: Test this on non-augmented data
# -----------------------------
print("\n----------------------------------------")
print("Testing on NON-AUGMENTED data...")
print("----------------------------------------")

# Create a dataset for normalised_data
clean_dataset = MusicDataset("normalised_data")
clean_loader = DataLoader(clean_dataset, batch_size=16, shuffle=False)

clean_preds = []
clean_labels = []

model.eval()
with torch.no_grad():
    for mel, label in clean_loader:
        mel = mel.to(DEVICE)
        label = label.to(DEVICE)

        preds = model(mel)
        clean_preds.extend(preds.argmax(dim=1).cpu().numpy())
        clean_labels.extend(label.cpu().numpy())

clean_acc = sum(p == l for p, l in zip(clean_preds, clean_labels)) / len(clean_labels)
clean_precision = precision_score(clean_labels, clean_preds, zero_division=0)
clean_recall = recall_score(clean_labels, clean_preds, zero_division=0)
clean_f1 = f1_score(clean_labels, clean_preds, zero_division=0)

print("\nResults on NON-AUGMENTED audio:")
print(f"Accuracy:  {clean_acc:.4f}")
print(f"Precision: {clean_precision:.4f}")
print(f"Recall:    {clean_recall:.4f}")
print(f"F1 Score:  {clean_f1:.4f}")

# -----------------------------
# Save model
# -----------------------------
torch.save(model.state_dict(), "ai_music_detector.pth")
print("Model saved!")
