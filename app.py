"""
app.py
======
Streamlit front-end for the Text Emotion Detection model.

Run:
    streamlit run app.py
"""

import os
import pickle
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ── page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Text Emotion Detector",
    page_icon="🎭",
    layout="centered",
)

# ── constants ─────────────────────────────────────────────────────────────────
MAX_LEN   = 100
MODEL_DIR = "model"

EMOTION_META = {
    "joy":      {"emoji": "😄", "color": "#FFD700"},
    "sadness":  {"emoji": "😢", "color": "#6495ED"},
    "anger":    {"emoji": "😠", "color": "#FF4500"},
    "fear":     {"emoji": "😨", "color": "#9370DB"},
    "love":     {"emoji": "❤️",  "color": "#FF69B4"},
    "surprise": {"emoji": "😲", "color": "#32CD32"},
}

# ── load artefacts (cached) ───────────────────────────────────────────────────
@st.cache_resource
def load_artefacts():
    model = tf.keras.models.load_model(os.path.join(MODEL_DIR, "emotion_model.h5"))
    with open(os.path.join(MODEL_DIR, "tokenizer.pkl"), "rb") as f:
        tokenizer = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
        le = pickle.load(f)
    return model, tokenizer, le

# ── predict ───────────────────────────────────────────────────────────────────
def predict_emotion(text: str, model, tokenizer, le):
    seq     = tokenizer.texts_to_sequences([text])
    padded  = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")
    probs   = model.predict(padded, verbose=0)[0]
    idx     = int(np.argmax(probs))
    emotion = le.classes_[idx]
    conf    = float(probs[idx])
    all_scores = {le.classes_[i]: float(probs[i]) for i in range(len(le.classes_))}
    return emotion, conf, all_scores

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        text-align: center;
        font-size: 2.6rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        text-align: center;
        color: #888;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .result-card {
        border-radius: 16px;
        padding: 1.6rem 2rem;
        text-align: center;
        margin: 1.2rem 0;
    }
    .result-emotion {
        font-size: 2.2rem;
        font-weight: 700;
    }
    .result-conf {
        font-size: 1rem;
        opacity: 0.85;
        margin-top: 0.3rem;
    }
    .bar-label {
        font-size: 0.85rem;
    }
    .stTextArea textarea {
        font-size: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ── header ───────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🎭 Text Emotion Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Powered by a Bidirectional LSTM · TensorFlow + Streamlit</div>', unsafe_allow_html=True)
st.divider()

# ── check model exists ───────────────────────────────────────────────────────
model_path = os.path.join(MODEL_DIR, "emotion_model.h5")
if not os.path.exists(model_path):
    st.error(
        "⚠️ Model not found! Please run `python train_model.py` first "
        "to train and save the model."
    )
    st.stop()

model, tokenizer, le = load_artefacts()

# ── sidebar: batch analysis ───────────────────────────────────────────────────
with st.sidebar:
    st.header("📋 Batch Analysis")
    st.write("Paste multiple sentences (one per line) for bulk prediction.")
    bulk_text = st.text_area("Enter sentences:", height=200, placeholder="I feel happy today!\nThis situation scares me.\nI love spending time with you.")
    run_bulk = st.button("Analyse All", use_container_width=True)

    if run_bulk and bulk_text.strip():
        lines = [l.strip() for l in bulk_text.strip().splitlines() if l.strip()]
        st.subheader("Results")
        for line in lines:
            emo, conf, _ = predict_emotion(line, model, tokenizer, le)
            meta = EMOTION_META.get(emo, {"emoji": "❓", "color": "#999"})
            st.markdown(
                f"**{meta['emoji']} {emo.capitalize()}** ({conf:.0%})  \n"
                f"<small style='color:#888'>{line[:60]}{'…' if len(line)>60 else ''}</small>",
                unsafe_allow_html=True,
            )
            st.markdown("---")

    st.divider()
    st.caption("Dataset: Emotions · Kaggle  \nModel: Conv1D → BiLSTM → Dense")

# ── main input ────────────────────────────────────────────────────────────────
user_input = st.text_area(
    "✍️ Enter a sentence to analyse:",
    height=130,
    placeholder='e.g. "I am so excited about the trip tomorrow!"',
)

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_btn = st.button("🔍 Detect Emotion", use_container_width=True, type="primary")

# ── prediction output ─────────────────────────────────────────────────────────
if predict_btn:
    if not user_input.strip():
        st.warning("Please enter some text before clicking Detect.")
    else:
        with st.spinner("Analysing …"):
            emotion, confidence, all_scores = predict_emotion(
                user_input, model, tokenizer, le
            )

        meta  = EMOTION_META.get(emotion, {"emoji": "❓", "color": "#444444"})
        emoji = meta["emoji"]
        color = meta["color"]

        # ── result card ──
        st.markdown(
            f"""
            <div class="result-card" style="background:{color}22; border:2px solid {color};">
                <div style="font-size:3.5rem">{emoji}</div>
                <div class="result-emotion" style="color:{color}">
                    {emotion.upper()}
                </div>
                <div class="result-conf">Confidence: {confidence:.1%}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── probability bars ──
        st.subheader("📊 Probability Breakdown")
        sorted_scores = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)
        for emo, score in sorted_scores:
            m = EMOTION_META.get(emo, {"emoji": "❓", "color": "#999"})
            label = f"{m['emoji']} {emo.capitalize()}"
            st.markdown(f"<span class='bar-label'>{label}</span>", unsafe_allow_html=True)
            st.progress(score, text=f"{score:.1%}")

# ── example buttons ───────────────────────────────────────────────────────────
st.divider()
st.subheader("💡 Try an example")
examples = {
    "😄 Joy":      "I just got promoted and couldn't be happier right now!",
    "😢 Sadness":  "I miss her so much, everything reminds me of the times we shared.",
    "😠 Anger":    "I can't believe they lied to me after everything I did for them.",
    "😨 Fear":     "I am terrified of what might happen if things keep going this way.",
    "❤️ Love":     "She makes every moment feel like the best day of my life.",
    "😲 Surprise": "I had no idea they were planning a party — I was completely shocked!",
}

cols = st.columns(3)
for i, (label, sentence) in enumerate(examples.items()):
    with cols[i % 3]:
        if st.button(label, use_container_width=True):
            emo, conf, all_scores = predict_emotion(sentence, model, tokenizer, le)
            meta = EMOTION_META.get(emo, {"emoji": "❓", "color": "#444"})
            st.info(f"**Text:** {sentence}\n\n**→ {meta['emoji']} {emo.capitalize()}** ({conf:.1%})")

# ── footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption("Built with TensorFlow 2 · Streamlit · Bidirectional LSTM architecture")
