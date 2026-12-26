"""Step 9 dashboard, page 1: live emotion prediction with both models side by side.

Upload a speech clip (or pick a RAVDESS test clip). It is cleaned exactly like the
training clips (Step 2) and scored by the Part 1 MFCC-CNN and the Part 2 wav2vec2.

Run from the project folder:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from predict import MODELS, EmotionPredictor  # noqa: E402

TITLES = {"cnn": "Part 1: MFCC-CNN", "wav2vec2": "Part 2: wav2vec2"}
COLORS = {"cnn": "#257de0", "wav2vec2": "#f47230"}   # same colours as the Step 8 charts
UPLOAD_TYPES = ["wav", "flac", "ogg", "mp3"]

st.set_page_config(page_title="Speech Emotion Recognition", layout="wide")


@st.cache_resource(show_spinner="Loading both models...")
def get_predictor() -> EmotionPredictor:
    return EmotionPredictor()


@st.cache_data
def test_clips() -> pd.DataFrame:
    """Original RAVDESS files of the test actors 21-24 (never used for training)."""
    with sqlite3.connect(PROJECT_ROOT / "ser.db") as conn:
        df = pd.read_sql_query(
            """SELECT c.file_path, c.file_name, c.actor, c.gender, c.emotion, c.intensity, c.statement
               FROM clips c JOIN splits s USING (clip_id) WHERE s.split = 'test'
               ORDER BY c.actor, c.emotion_code, c.intensity_code, c.statement_code, c.repetition""", conn)
    conn.close()
    df["name"] = (df["file_name"] + "  ·  actor " + df["actor"].astype(str) + " (" + df["gender"] + "), "
                  + df["emotion"] + ", " + df["intensity"])
    return df


@st.cache_data
def test_scores() -> dict[str, dict]:
    path = PROJECT_ROOT / "reports" / "results" / "model_comparison.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path).set_index("model")
    return {m: df.loc[m].to_dict() for m in df.index}


def prob_chart(probs: np.ndarray, labels: list[str], model: str) -> alt.Chart:
    df = pd.DataFrame({"emotion": labels, "probability": probs})
    top = df["probability"].idxmax()
    df["label"] = ["" if i != top else f"{p:.0%}" for i, p in enumerate(df["probability"])]
    base = alt.Chart(df).encode(
        y=alt.Y("emotion:N", sort=labels, title=None, axis=alt.Axis(labelFontSize=13)),
        x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), title="probability",
                axis=alt.Axis(format="%", grid=True, gridColor="#e7e7e7", tickCount=5)),
        tooltip=[alt.Tooltip("emotion:N"), alt.Tooltip("probability:Q", format=".1%")])
    bars = base.mark_bar(color=COLORS[model], cornerRadiusEnd=4, height={"band": 0.7})
    text = base.mark_text(align="left", dx=4, fontSize=13, color="#191919").encode(text="label:N")
    return (bars + text).properties(height=290)


st.title("Speech emotion recognition")
st.write("Upload a short English speech clip. It is cleaned the same way as the training clips "
         "(16 kHz mono, light noise removal, silence trimmed, volume normalised, 3 seconds), "
         "then both models predict one of 8 emotions.")

try:
    predictor = get_predictor()
except FileNotFoundError as e:
    st.error(f"Cannot load the models: {e}")
    st.stop()
labels = predictor.labels

source = st.radio("Audio source", ["Upload a file", "Pick a RAVDESS test clip (actors 21-24)"], horizontal=True)
audio_path, true_emotion, temp_file = None, None, None
if source == "Upload a file":
    up = st.file_uploader("Speech clip", type=UPLOAD_TYPES,
                          help="Best results: one sentence of clear English speech, 1-3 seconds.")
    if up is not None:
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix)
        temp_file.write(up.getvalue())
        temp_file.close()
        audio_path = Path(temp_file.name)
        st.audio(up.getvalue())
else:
    clips = test_clips()
    pick = st.selectbox("Test clip (these actors were never used for training)", clips["name"], index=None,
                        placeholder="Choose a clip...")
    if pick is not None:
        row = clips[clips["name"] == pick].iloc[0]
        audio_path, true_emotion = PROJECT_ROOT / row["file_path"], row["emotion"]
        st.audio(str(audio_path))

if audio_path is not None:
    try:
        with st.spinner("Cleaning and predicting..."):
            clip = predictor.clean(audio_path)
            probs = predictor.predict(clip)
    except Exception as e:  # unreadable or empty file
        st.error(f"Could not read this audio file ({type(e).__name__}: {e}).")
        st.stop()
    finally:
        if temp_file is not None:
            Path(temp_file.name).unlink(missing_ok=True)

    s = clip.stats
    with st.expander("Cleaned clip (what the models hear)"):
        st.audio(clip.wave, sample_rate=clip.sample_rate)
        st.caption(f"Original length {s['orig_duration_s']:.2f} s, speech after trimming silence "
                   f"{s['trimmed_duration_s']:.2f} s.")
    if s["cut_s"] > 0:
        st.warning(f"The speech is longer than 3 seconds, so the last {s['cut_s']:.2f} s were cut off.")
    if s["trimmed_duration_s"] < 0.5:
        st.warning("Very little speech was found in this clip, so the prediction may not mean much.")

    preds = {m: labels[int(probs[m].argmax())] for m in MODELS}
    if true_emotion is not None:
        st.markdown(f"**True emotion:** {true_emotion}")
    if preds["cnn"] == preds["wav2vec2"]:
        st.success(f"Both models agree: **{preds['cnn']}**")
    else:
        st.info(f"The models disagree: MFCC-CNN says **{preds['cnn']}**, wav2vec2 says **{preds['wav2vec2']}**. "
                "wav2vec2 is the more accurate model on the test actors.")

    scores = test_scores()
    cols = st.columns(2, gap="large")
    for col, m in zip(cols, MODELS):
        with col:
            st.subheader(TITLES[m])
            k = int(probs[m].argmax())
            verdict = ""
            if true_emotion is not None:
                verdict = "  ✅ correct" if labels[k] == true_emotion else "  ❌ wrong"
            st.metric("Predicted emotion", labels[k], f"{probs[m][k]:.0%} confident", delta_color="off")
            if verdict:
                st.markdown(verdict)
            st.altair_chart(prob_chart(probs[m], labels, m), width="stretch")
            if m in scores:
                sc = scores[m]
                st.caption(f"On the test actors: accuracy {sc['accuracy_mean']:.3f}, macro F1 "
                           f"{sc['macro_f1_mean']:.3f} (mean of {int(sc['runs'])} training runs).")

    with st.expander("All probabilities as a table"):
        st.dataframe(pd.DataFrame({TITLES[m]: probs[m] for m in MODELS}, index=labels)
                     .style.format("{:.1%}"), width="stretch")

st.divider()
st.caption("Both models were trained on RAVDESS: acted English speech from 24 actors. Real, everyday "
           "emotions are usually softer, so predictions on other recordings are less reliable. "
           "Calm and neutral sound very similar and are often confused.")
