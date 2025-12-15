# scripts/train_model.py (robust)
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import joblib
import os
import sys

def abort(msg):
    print("ERROR:", msg)
    sys.exit(1)

FEAT_PATH = "features.npy"
LABELS_PATH = "labels.csv"
CKPT_DIR = "saved_models"
os.makedirs(CKPT_DIR, exist_ok=True)

# --- Basic checks / loading ---
if not os.path.exists(FEAT_PATH):
    abort(f"{FEAT_PATH} not found. Run scripts/extract_features.py first.")
if not os.path.exists(LABELS_PATH):
    abort(f"{LABELS_PATH} not found. Run scripts/extract_features.py first.")

print("Loading features and labels...")
X = np.load(FEAT_PATH, allow_pickle=False)  # expect shape (N, timesteps, n_mfcc)
labels_df = pd.read_csv(LABELS_PATH)
if "label" not in labels_df.columns:
    abort("labels.csv must contain a 'label' column.")

y = labels_df["label"].values

print("features dtype:", X.dtype, "shape:", X.shape)
print("labels length:", len(y))

if len(X) == 0 or len(y) == 0:
    abort("No data found (features or labels empty).")

if len(X) != len(y):
    print("WARNING: number of feature samples and labels differ.")
    n = min(len(X), len(y))
    print(f"Trimming to the smallest: {n} samples.")
    X = X[:n]
    y = y[:n]

# ensure float32 (TensorFlow prefers float32)
X = X.astype(np.float32)

# Optional: simple feature scaling (mean/std per-feature)
# flatten time axis for mean/std across dataset then restore shape
# (commented out — uncomment if you want global standardization)
# flat = X.reshape(-1, X.shape[-1])
# mean = flat.mean(axis=0)
# std = flat.std(axis=0) + 1e-9
# X = ((X - mean) / std).astype(np.float32)

# Encode labels
le = LabelEncoder()
y_enc = le.fit_transform(y)
num_classes = len(le.classes_)
print("Classes:", le.classes_, "num_classes:", num_classes)

# One-hot
y_oh = tf.keras.utils.to_categorical(y_enc, num_classes=num_classes)

# Train/test split with stratify using the encoded labels
X_train, X_test, y_train, y_test, y_enc_train, y_enc_test = train_test_split(
    X, y_oh, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

print("Train shape:", X_train.shape, "Val shape:", X_test.shape)

# Compute class weights to handle imbalance
class_weights = None
try:
    classes = np.unique(y_enc_train)
    cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_enc_train)
    class_weights = {int(c): float(w) for c, w in zip(classes, cw)}
    print("Class weights:", class_weights)
except Exception as e:
    print("Could not compute class weights:", e)

# --- Build model ---
input_shape = X_train.shape[1:]  # (timesteps, n_mfcc)
print("Building model with input_shape =", input_shape)

tf.keras.backend.clear_session()

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=input_shape),
    tf.keras.layers.GRU(128, return_sequences=True),
    tf.keras.layers.GRU(64),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(num_classes, activation="softmax")
])

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

model.summary()

# --- Callbacks ---
best_path = os.path.join(CKPT_DIR, "cough_classifier_best.h5")
final_path = os.path.join(CKPT_DIR, "cough_classifier_final.h5")
checkpoint = tf.keras.callbacks.ModelCheckpoint(best_path, monitor="val_accuracy",
                                                save_best_only=True, verbose=1)
early = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1)
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1, min_lr=1e-6)

# --- Training ---
BATCH_SIZE = 32
EPOCHS = 30

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[checkpoint, early, reduce_lr],
    class_weight=class_weights,
    verbose=2,
)

# Save final model + label encoder
model.save(final_path)
joblib.dump(le, os.path.join(CKPT_DIR, "label_encoder.pkl"))
print("Training complete. Best model:", best_path)
print("Final model saved to:", final_path)
