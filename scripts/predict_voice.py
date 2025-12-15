# predict_voice.py
import librosa
import numpy as np
import tensorflow as tf
import joblib
import sys
import os

def extract_mfcc(file_path, n_mfcc=40, max_len=200):
    y, sr = librosa.load(file_path, sr=16000)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    if mfcc.shape[1] < max_len:
        pad_width = max_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0,0),(0,pad_width)), mode='constant')
    else:
        mfcc = mfcc[:, :max_len]
    return mfcc.T[np.newaxis, :, :]  # shape (1, max_len, n_mfcc)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_voice.py path/to/file.wav")
        sys.exit(1)

    fp = sys.argv[1]
    model_path = "saved_models/cough_classifier.h5"
    le_path = "saved_models/label_encoder.pkl"
    if not os.path.exists(model_path):
        model_path = "saved_models/cough_classifier_final.h5"

    model = tf.keras.models.load_model(model_path)
    le = joblib.load(le_path)

    x = extract_mfcc(fp)
    pred = model.predict(x)
    label = le.inverse_transform([pred.argmax()])[0]
    print("Predicted label:", label)
