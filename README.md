# 🎭 Text Emotion Detection

A deep-learning project that classifies text into **6 emotions**:
`joy · sadness · anger · fear · love · surprise`

Built with **TensorFlow 2**, **Keras**, and **Streamlit**.

---

## 📁 Project Structure

```
emotion_detection/
├── data/
│   ├── train.txt          ← place your Kaggle files here
│   ├── val.txt
│   └── test.txt
├── model/                 ← auto-created after training
│   ├── emotion_model.h5
│   ├── tokenizer.pkl
│   ├── label_encoder.pkl
│   ├── training_curves.png
│   └── confusion_matrix.png
├── train_model.py         ← Step 1: train & save
├── app.py                 ← Step 2: run the Streamlit UI
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

### 1. Create & activate a virtual environment (recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Place the dataset files

Copy `train.txt`, `val.txt`, and `test.txt` (downloaded from Kaggle) into the `data/` folder.

Each file uses the format:
```
text sentence here;emotion_label
```

---

## 🚀 Run

### Step 1 — Train the model

```bash
python train_model.py
```

This will:
- Load and preprocess the data
- Build a **Conv1D → Bidirectional LSTM → Dense** model
- Train with Early Stopping & LR Reduction
- Save the model + tokenizer + label encoder to `model/`
- Print a classification report and save plots

### Step 2 — Launch the Streamlit app

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## 🧠 Model Architecture

```
Embedding(20000, 128)
    ↓
Conv1D(128, kernel=5, relu)
    ↓
Bidirectional LSTM(128, return_sequences=True)
    ↓
GlobalMaxPooling1D
    ↓
Dense(128, relu) + Dropout(0.4)
    ↓
Dense(64, relu)  + Dropout(0.3)
    ↓
Dense(6, softmax)   ← one node per emotion
```

| Hyper-parameter | Value  |
|----------------|--------|
| Vocabulary     | 20,000 |
| Max length     | 100    |
| Embedding dim  | 128    |
| LSTM units     | 128    |
| Batch size     | 64     |
| Max epochs     | 20     |
| Optimizer      | Adam   |
| Loss           | Sparse Categorical Cross-entropy |

---

## 🖥️ App Features

| Feature | Description |
|---------|-------------|
| **Single prediction** | Type any sentence and get the detected emotion with confidence score |
| **Probability breakdown** | Visual progress bars for all 6 emotions |
| **Batch analysis** | Paste multiple lines in the sidebar to analyse all at once |
| **Quick examples** | One-click example sentences for each emotion |

---

## 📊 Expected Results

Typical test-set accuracy: **~90–93%**

Classes with lower representation (`surprise`, `love`) may have slightly lower F1 scores.
