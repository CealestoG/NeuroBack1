# scripts/convert_raw_to_class_wavs.py
import os
import subprocess
import sys
import pandas as pd
from pathlib import Path

RAW_DIR = Path("dataset_raw")
OUT_DIR = Path("dataset")
METADATA = RAW_DIR / "metadata_compiled.csv"

FFMPEG = "ffmpeg"  # must be on PATH

if not METADATA.exists():
    print("ERROR: metadata.csv not found in dataset_raw/")
    sys.exit(1)

# Normalize mapping function -- adapt if your csv uses another column name
def normalize_label(status):
    if not isinstance(status, str):
        return None
    s = status.strip().lower()
    if "healthy" in s:
        return "healthy"
    if "covid" in s:
        return "COVID"
    if "symptom" in s or "symptomatic" in s:
        return "symptomatic"
    # add more mappings if needed (e.g., "positive", "negative")
    return None

def probe_ffmpeg():
    try:
        subprocess.run([FFMPEG, "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return True
    except Exception:
        return False

if not probe_ffmpeg():
    print("ERROR: ffmpeg not found on PATH. Install ffmpeg and restart terminal.")
    sys.exit(1)

df = pd.read_csv(METADATA)

# Make class folders
labels = ["healthy", "COVID", "symptomatic"]
for label in labels:
    (OUT_DIR / label).mkdir(parents=True, exist_ok=True)

missing_files = []
converted = 0
copied = 0
skipped = 0
errors = []

for _, row in df.iterrows():
    uuid = str(row.get("uuid") or "").strip()
    status = row.get("status")
    label = normalize_label(status)
    if not uuid or not label:
        continue

    # candidate file paths (prefer .wav if present)
    wav_in = RAW_DIR / f"{uuid}.wav"
    webm_in = RAW_DIR / f"{uuid}.webm"

    out_path = OUT_DIR / label / f"{uuid}.wav"

    # skip if output already exists and is of reasonable size
    if out_path.exists() and out_path.stat().st_size > 1000:
        skipped += 1
        continue

    try:
        if wav_in.exists():
            # re-encode/resample wav to 16k mono PCM if not already (safe)
            cmd = [
                FFMPEG, "-y",
                "-i", str(wav_in),
                "-ac", "1", "-ar", "16000", "-vn", "-acodec", "pcm_s16le",
                str(out_path)
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            copied += 1
            print(f"Copied/Resampled {wav_in.name} -> {out_path}")
        elif webm_in.exists():
            # convert webm -> wav (mono 16k PCM)
            cmd = [
                FFMPEG, "-y",
                "-err_detect", "ignore_err",
                "-probesize", "50M", "-analyzeduration", "100M",
                "-i", str(webm_in),
                "-ac", "1", "-ar", "16000", "-vn", "-acodec", "pcm_s16le",
                str(out_path)
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            converted += 1
            print(f"Converted {webm_in.name} -> {out_path}")
        else:
            missing_files.append(uuid)
    except subprocess.CalledProcessError as e:
        errors.append((uuid, str(e)))
    except Exception as e:
        errors.append((uuid, str(e)))

print("=== Summary ===")
print("Converted (webm->wav):", converted)
print("Copied/Resampled (wav->wav):", copied)
print("Skipped (already existed):", skipped)
print("Missing files:", len(missing_files))
if missing_files:
    print("First missing ids:", missing_files[:20])
if errors:
    print("Errors for some files (first 10):")
    for uid, msg in errors[:10]:
        print("-", uid, msg)
print("Done.")
