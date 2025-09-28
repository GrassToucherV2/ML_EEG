import openneuro as on
import mne
from mne_bids import BIDSPath, read_raw_bids
from torch.utils.data import DataLoader, TensorDataset, DataLoader
from torch.utils.data import random_split
import matplotlib.pyplot as plt
import numpy as np
import torch
import shallow_cnn

import denoise


''' 
Download training datasets
'''
# on.download(dataset="ds006394", target_dir="data/ds006394")

def create_crops(X, y, crop_size, stride):
    crops = []
    labels = []
    for i in range(len(X)):
        trial = X[i]  # shape: (C, T)
        label = y[i]
        n_times = trial.shape[1]
        if n_times < crop_size:
            # Skip trials that are too short
            continue

        for start in range(0, n_times - crop_size + 1, stride):
            crop = trial[:, start:start + crop_size]
            crops.append(crop)
            labels.append(label)

    if len(crops) == 0:
        raise ValueError(f"No crops generated! crop_size={crop_size}, stride={stride}, trial_len={n_times}")

    crops = torch.tensor(np.stack(crops), dtype=torch.float32).unsqueeze(1)
    labels = torch.tensor(labels, dtype=torch.long)
    return crops, labels


bids_root = "data/ds006394"
all_X = []
all_y = []
for subj in range(1, 34):
    try:
        bids_path = BIDSPath(subject=f"{subj:02d}", task="SiD", datatype="eeg", root=bids_root)
        raw = read_raw_bids(bids_path=bids_path, verbose=False)
        raw.load_data()

        # Preprocessing
        raw.filter(l_freq=1., h_freq=40.)
        events, event_id = mne.events_from_annotations(raw)
        epochs = mne.Epochs(raw, events, event_id, tmin=-0.2, tmax=0.8, preload=True)
        epochs.apply_baseline((-0.2, 0))
        X = epochs.get_data()  # shape: (n_epochs, n_channels, n_times)
        X_denoised = np.array([denoise.wavelet_denoise_epoch(ep) for ep in X])
        y = [list(event_id.values()).index(e) for e in epochs.events[:, 2]]

        all_X.append(X_denoised)
        all_y.extend(y)

        print(f"Loaded subject {subj} with {len(X)} epochs.")

    except Exception as e:
        print(f"Skipped subject {subj}: {e}")

X_all = np.concatenate(all_X, axis=0)  # shape: (total_epochs, n_channels, n_times)
X_t = torch.tensor(X_all, dtype=torch.float32).unsqueeze(1)
y_t = torch.tensor(all_y, dtype=torch.long)

crop_size = 126
stride = 21

# Generate crops and labels
crops, crop_labels = create_crops(X_all, all_y, crop_size, stride)

dataset = TensorDataset(crops, crop_labels)

val_ratio = 0.15
n_total = len(dataset)
n_val = int(n_total * val_ratio)
n_train = n_total - n_val

train_dataset, val_dataset = random_split(dataset, [n_train, n_val])
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

# Simulated EEG input: (batch, 1, channels, time)
batch_size = 64
epochs = 75
losses = []
val_accuracies = []

model = shallow_cnn.ShallowConvNet(
                in_channels=crops.shape[2], 
                input_time_length=crops.shape[3], 
                n_classes=len(event_id))
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
loss_fn = torch.nn.CrossEntropyLoss()

model.train()
for epoch in range(epochs):
    model.train()
    epoch_loss = 0
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        output = model(batch_X)
        loss = loss_fn(output, batch_y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    avg_train_loss = epoch_loss / len(train_loader)

    # Validation
    model.eval()
    val_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            output = model(batch_X)
            val_loss += loss_fn(output, batch_y).item()
            _, predicted = torch.max(output, 1)
            correct += (predicted == batch_y).sum().item()
            total += batch_y.size(0)
    avg_val_loss = val_loss / len(val_loader)
    val_acc = correct / total
    val_accuracies.append(val_acc)

    losses.append(avg_train_loss)
    print(f"Epoch {epoch+1}, Train Loss: {avg_train_loss:.3f}, Val Loss: {avg_val_loss:.3f}, Val Acc: {val_acc:.2%}")

plt.plot(range(1, epochs + 1), val_accuracies, label='Val Accuracy')
plt.xlabel("Epoch")
plt.ylabel("Validation Accuracy")
plt.title("Validation Accuracy over Epochs")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

plt.plot(range(1, epochs + 1), losses, marker='o')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss over Epochs")
plt.grid(True)
plt.tight_layout()
plt.show()
