# scripts/extract_features.py (robust)
import librosa
import numpy as np
import os
import pandas as pd
from tqdm import tqdm

dataset_path = "dataset"

# Accept either folder name; map to canonical labels
FOLDER_LABEL_MAP = {
    "healthy": "healthy",
    "covid": "COVID",
    "covid-19": "COVID",
    "symptomatic": "symptomatic"
}
# We'll inspect dataset/ for actual folders to process
available_folders = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
labels = []
for f in available_folders:
    key = f.lower()
    if key in FOLDER_LABEL_MAP:
        labels.append(f)  # keep real folder name (case-preserved)
labels = sorted(labels)
if not labels:
    raise SystemExit("No valid class folders found under dataset/. Expected folders like 'healthy', 'COVID' or 'COVID-19', 'symptomatic'.")

n_mfcc = 40
max_len = 200  # number of frames (time steps). adjust if needed

features = []
feature_labels = []
file_names = []
failed = []

def extract_mfcc(file_path, n_mfcc=n_mfcc, max_len=max_len):
    y, sr = librosa.load(file_path, sr=16000, mono=True)
    if y.size == 0:
        raise ValueError("empty audio")
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    # pad or truncate time axis
    if mfcc.shape[1] < max_len:
        pad_width = max_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0, 0), (0, pad_width)), mode="constant")
    else:
        mfcc = mfcc[:, :max_len]
    return mfcc.T  # shape (max_len, n_mfcc)

# count files for nice progress bar
total_files = 0
for label in labels:
    folder = os.path.join(dataset_path, label)
    total_files += sum(1 for f in os.listdir(folder) if f.lower().endswith(".wav"))

if total_files == 0:
    raise SystemExit("No .wav files found in dataset class folders. Check dataset/ and conversion step.")

pbar = tqdm(total=total_files, desc="Extracting MFCCs", unit="files")

for label in labels:
    folder = os.path.join(dataset_path, label)
    for file in os.listdir(folder):
        if not file.lower().endswith(".wav"):
            continue
        file_path = os.path.join(folder, file)
        try:
            mfcc = extract_mfcc(file_path)
            features.append(mfcc.astype(np.float32))
            # map folder name to canonical label if needed
            canonical = FOLDER_LABEL_MAP.get(label.lower(), label)
            feature_labels.append(canonical)
            file_names.append(os.path.join(label, file))
        except Exception as e:
            failed.append((file_path, str(e)))
            print("Failed to process:", file_path, "->", e)
        pbar.update(1)

pbar.close()

if len(features) == 0:
    raise SystemExit("No features were extracted successfully. Check failures above.")

features = np.stack(features, axis=0)  # shape (N, max_len, n_mfcc)
print("features shape:", features.shape)
print("num labels:", len(feature_labels))
print("failed files:", len(failed))

# save artifacts (features as float32)
np.save("features.npy", features)
pd.DataFrame({"label": feature_labels, "file": file_names}).to_csv("labels.csv", index=False)
print("Saved features.npy and labels.csv")
