"""
train_model.py
==============
Loads the dataset, builds a TensorFlow/Keras text-classification model,
trains it, evaluates it, and saves everything needed by the Streamlit app.

Run:
    python train_model.py
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, Bidirectional, LSTM, Dense, Dropout, GlobalMaxPooling1D, Conv1D
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ── reproducibility ──────────────────────────────────────────────────────────
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

# ── hyper-parameters ─────────────────────────────────────────────────────────
MAX_WORDS   = 20_000   # vocabulary size
MAX_LEN     = 100      # max tokens per sentence
EMBED_DIM   = 128
LSTM_UNITS  = 128
BATCH_SIZE  = 64
EPOCHS      = 20
DATA_DIR    = "data"
MODEL_DIR   = "model"

os.makedirs(MODEL_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Load data
# ─────────────────────────────────────────────────────────────────────────────
def load_split(filename: str) -> pd.DataFrame:
    rows = []
    with open(filename, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if ";" in line:
                text, label = line.rsplit(";", 1)
                rows.append({"text": text.strip(), "label": label.strip()})
    return pd.DataFrame(rows)

print("Loading data …")
train_df = load_split(os.path.join(DATA_DIR, "train.txt"))
val_df   = load_split(os.path.join(DATA_DIR, "val.txt"))
test_df  = load_split(os.path.join(DATA_DIR, "test.txt"))

print(f"  Train : {len(train_df):,}  |  Val : {len(val_df):,}  |  Test : {len(test_df):,}")
print("  Class distribution (train):")
print(train_df["label"].value_counts().to_string())

# ─────────────────────────────────────────────────────────────────────────────
# 2. Encode labels
# ─────────────────────────────────────────────────────────────────────────────
le = LabelEncoder()
le.fit(train_df["label"])

y_train = le.transform(train_df["label"])
y_val   = le.transform(val_df["label"])
y_test  = le.transform(test_df["label"])

NUM_CLASSES = len(le.classes_)
print(f"\nClasses ({NUM_CLASSES}): {list(le.classes_)}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. Tokenise & pad
# ─────────────────────────────────────────────────────────────────────────────
tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(train_df["text"])

def encode(texts):
    seqs = tokenizer.texts_to_sequences(texts)
    return pad_sequences(seqs, maxlen=MAX_LEN, padding="post", truncating="post")

X_train = encode(train_df["text"])
X_val   = encode(val_df["text"])
X_test  = encode(test_df["text"])

# ─────────────────────────────────────────────────────────────────────────────
# 4. Build model  (Conv1D → BiLSTM → Dense)
# ─────────────────────────────────────────────────────────────────────────────
model = Sequential([
    Embedding(MAX_WORDS, EMBED_DIM, input_length=MAX_LEN),
    Conv1D(128, 5, activation="relu", padding="same"),
    Bidirectional(LSTM(LSTM_UNITS, return_sequences=True)),
    GlobalMaxPooling1D(),
    Dense(128, activation="relu"),
    Dropout(0.4),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(NUM_CLASSES, activation="softmax"),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# ─────────────────────────────────────────────────────────────────────────────
# 5. Train
# ─────────────────────────────────────────────────────────────────────────────
callbacks = [
    EarlyStopping(patience=3, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(factor=0.5, patience=2, verbose=1),
]

print("\nTraining …")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    callbacks=callbacks,
)

# ─────────────────────────────────────────────────────────────────────────────
# 6. Evaluate on test set
# ─────────────────────────────────────────────────────────────────────────────
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest accuracy : {test_acc:.4f}   |   Test loss : {test_loss:.4f}")

y_pred = np.argmax(model.predict(X_test), axis=1)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# ─────────────────────────────────────────────────────────────────────────────
# 7. Save artefacts
# ─────────────────────────────────────────────────────────────────────────────
model.save(os.path.join(MODEL_DIR, "emotion_model.h5"))

with open(os.path.join(MODEL_DIR, "tokenizer.pkl"), "wb") as f:
    pickle.dump(tokenizer, f)

with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "wb") as f:
    pickle.dump(le, f)

print(f"\nModel and artefacts saved to '{MODEL_DIR}/'")

# ─────────────────────────────────────────────────────────────────────────────
# 8. Plot training curves & confusion matrix
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy
axes[0].plot(history.history["accuracy"],     label="Train Acc")
axes[0].plot(history.history["val_accuracy"], label="Val Acc")
axes[0].set_title("Accuracy over Epochs")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Loss
axes[1].plot(history.history["loss"],     label="Train Loss")
axes[1].plot(history.history["val_loss"], label="Val Loss")
axes[1].set_title("Loss over Epochs")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "training_curves.png"), dpi=150)
plt.close()

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=le.classes_, yticklabels=le.classes_,
)
plt.title("Confusion Matrix (Test Set)")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "confusion_matrix.png"), dpi=150)
plt.close()

print("Plots saved to model/training_curves.png and model/confusion_matrix.png")
print("\nDone! Run the app with:  streamlit run app.py")
