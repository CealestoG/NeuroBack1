# organize_dataset.py
import pandas as pd
import os
import shutil

metadata_path = "dataset_raw/metadata_compiled.csv"
audio_path = "dataset_raw"
output_path = "dataset"

labels = ['healthy', 'COVID-19', 'symptomatic']
for label in labels:
    os.makedirs(os.path.join(output_path, label), exist_ok=True)

metadata = pd.read_csv(metadata_path)

copied = 0
for _, row in metadata.iterrows():
    file_name = f"{row['uuid']}.webm"
    label = str(row.get('status')).strip()
    src_file = os.path.join(audio_path, file_name)
    dest_file = os.path.join(output_path, label, file_name)
    if os.path.exists(src_file) and label in labels:
        shutil.copy(src_file, dest_file)
        copied += 1

print(f"Dataset organized successfully! Copied {copied} files.")
