import openneuro as on
import mne
from mne_bids import BIDSPath, read_raw_bids
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import numpy as np
import torch
import shallow_cnn
from pathlib import Path
import denoise
from mne.preprocessing import ICA, create_eog_epochs, Xdawn


''' 
Download training datasets
'''
# on.download(dataset="ds006394", target_dir="data/ds006394")

def mne_denoise(raw, method="ica"):
    if method == "ica":
        # 1. Band-pass & notch first
        raw.filter(l_freq=1., h_freq=40.)
        raw.notch_filter(50.)
        ica = ICA(n_components=15, random_state=97, max_iter="auto")
        ica.fit(raw)
        # automatically find EOG-like components
        try:
            eog_inds, _ = ica.find_bads_eog(raw)
        except RuntimeError as err:
            if "No EOG channel" in str(err):
                print("No EOG channel found; skipping EOG component exclusion.")
                eog_inds = []
            else:
                raise
        ica.exclude = eog_inds
        print(f"Excluded ICA components: {ica.exclude}")
        raw_clean = raw.copy()
        ica.apply(raw_clean)
        return raw_clean
    
    if method == "wavelet_ica":
        # --- 1. Pre-filtering ---
        raw.filter(l_freq=1., h_freq=40.)
        raw.notch_filter(50.)

        # --- 2. Wavelet denoising before ICA ---
        try:
            denoised_raw = denoise.wavelet_denoise_raw(raw)
            raw._data = denoised_raw.get_data()
        except Exception as e:
            print(f"Wavelet denoising failed: {e}")

        # --- 3. ICA decomposition ---
        ica = ICA(n_components=15, random_state=97, max_iter="auto")
        ica.fit(raw)

        # --- 4. EOG component removal ---
        try:
            eog_inds, _ = ica.find_bads_eog(raw)
        except RuntimeError as err:
            if "No EOG channel" in str(err):
                print("No EOG channel found; skipping EOG component exclusion.")
                eog_inds = []
            else:
                raise
        ica.exclude = eog_inds
        print(f"Excluded ICA components: {ica.exclude}")

        raw_clean = raw.copy()
        ica.apply(raw_clean)
        return raw_clean

    elif method == "ssp":
        raw.filter(l_freq=1., h_freq=40.)
        projs, _ = mne.preprocessing.compute_proj_raw(raw, n_grad=0, n_mag=0, n_eeg=2)
        raw.add_proj(projs)
        raw.apply_proj()
        return raw

    elif method == "xdawn":
        raw.filter(l_freq=1., h_freq=40.)
        events, event_id = mne.events_from_annotations(raw)
        xdawn = Xdawn(n_components=4, correct_overlap='auto')
        xdawn.fit(raw, events, event_id)
        raw_clean = xdawn.apply(raw)
        return raw_clean

    else:
        raise ValueError("method must be 'ica', 'ssp', or 'xdawn'")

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

failed_subjects = []

for subj in range(1, 34):
    subj_data_X = []
    subj_data_y = []

    for task in ["SiD", "SiB"]:
        try:
            bids_path = BIDSPath(subject=f"{subj:02d}", task=task, datatype="eeg", root=bids_root)
            if not Path(bids_path.directory).exists():
                print(f"Subject {subj:02d}, task {task} not found; skipping.")
                continue

            raw = read_raw_bids(bids_path=bids_path, verbose=False)
            raw.load_data()

            # --- Denoising ---
            raw = mne_denoise(raw, method="ica")

            # --- Event extraction ---
            events, event_id = mne.events_from_annotations(raw)
            epochs = mne.Epochs(raw, events, event_id, tmin=-0.2, tmax=0.8, preload=True)
            epochs.apply_baseline((-0.2, 0))

            # --- Data + labels ---
            X = epochs.get_data()  # shape: (n_epochs, n_channels, n_times)
            X = np.array([denoise.wavelet_denoise_epoch(ep) for ep in X])
            X = (X - X.mean(axis=(0, 2), keepdims=True)) / X.std(axis=(0, 2), keepdims=True)
            y = [list(sorted(event_id.values())).index(e) for e in epochs.events[:, 2]]

            subj_data_X.append(X)
            subj_data_y.extend(y)

            print(f"Loaded subject {subj:02d} task {task} with {len(X)} epochs.")

        except Exception as e:
            print(f"Skipped subject {subj:02d} task {task}: {e}")

    # concatenate across tasks for this subject
    if subj_data_X:
        subj_X = np.concatenate(subj_data_X, axis=0)
        all_X.append(subj_X)
        all_y.append(np.array(subj_data_y))
    else:
        failed_subjects.append(subj)

print(f"\nLoaded {len(all_X)} subjects successfully. Skipped: {failed_subjects}")


if not all_X:
    raise RuntimeError(
        "No subjects were successfully loaded, so the training data arrays are empty. "
        "Check the earlier 'Skipped subject' messages for the underlying issue "
        "and verify that the dataset is available at data/ds006394."
    )

X_all = np.concatenate(all_X, axis=0)  # shape: (total_epochs, n_channels, n_times)

crop_size = 126
stride = 42

val_subjects = [28, 29, 30, 31, 32, 33]
train_subjects = [s for s in range(1, 34) if s not in val_subjects]

train_X = np.concatenate([all_X[i-1] for i in train_subjects], axis=0)
train_y = np.concatenate([np.array(all_y[i-1]) for i in train_subjects])
val_X = np.concatenate([all_X[i-1] for i in val_subjects], axis=0)
val_y = np.concatenate([np.array(all_y[i-1]) for i in val_subjects])

train_crops, train_labels = create_crops(train_X, train_y, crop_size, stride)
val_crops, val_labels = create_crops(val_X, val_y, crop_size, stride)

train_loader = DataLoader(TensorDataset(train_crops, train_labels), batch_size=64, shuffle=True)
val_loader = DataLoader(TensorDataset(val_crops, val_labels), batch_size=64, shuffle=False)


# Simulated EEG input: (batch, 1, channels, time)
batch_size = 64
epochs = 75
losses = []
val_accuracies = []
learning_rates = []

model = shallow_cnn.ShallowConvNet(
                in_channels=train_crops.shape[2], 
                input_time_length=train_crops.shape[3], 
                n_classes=len(event_id))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
# scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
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
    # scheduler.step()
    # current_lr = scheduler.get_last_lr()[0]
    # learning_rates.append(current_lr)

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
    # print(f"Epoch {epoch+1}, LR: {current_lr:.3e}, Train Loss: {avg_train_loss:.3f}, Val Loss: {avg_val_loss:.3f}, Val Acc: {val_acc:.2%}")
    print(f"Epoch {epoch+1} Train Loss: {avg_train_loss:.3f}, Val Loss: {avg_val_loss:.3f}, Val Acc: {val_acc:.2%}")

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
