# Speech Emotion Recognition (SER) using Deep Learning

This project listens to a short English speech clip and predicts one of **8 emotions**:
neutral, calm, happy, sad, angry, fearful, disgust, surprised.

**Dataset:** RAVDESS. It has 1,440 clips from 24 actors (12 male, 12 female).
**Main reference:** Akinpelu & Viriri, *Deep Learning Framework for Speech Emotion Classification: A Survey*, IEEE Access, 2024 (in `research-papers/`).

---

## Progress

**Last updated:** 2026-12-09. **Done:** Steps 1–2. **Next:** Step 3 (split by actor).

| Step | Status | Code | Output |
|---|---|---|---|
| 1. Read the data | ✅ Done | `src/ingest.py` | `ser.db` → table `clips` |
| 2. Explore and clean | ✅ Done | `src/preprocess.py`, `src/eda.py` | `processed/clean/`, `ser.db` → table `clean_clips`, `reports/figures/01–05` |
| 3. Split by actor | ⏳ Next | | |
| 4. Augment | Not started | | |
| 5. Extract features | Not started | | |
| 6. SVM baseline | Not started | | |
| 7. CNN-BiLSTM | Not started | | |
| 8. wav2vec2 | Not started | | |
| 9. Fusion | Not started | | |
| 10. Evaluate | Not started | | |
| 11. Dashboard | Not started | | |

**Environment:** Local `.venv` with Python 3.14.3. Installed so far: soundfile, PyYAML, numpy (2.5), pandas, librosa (1.0), noisereduce, matplotlib, seaborn. PyTorch, Transformers, scikit-learn, pyarrow, audiomentations and Streamlit are **not installed yet**; add each when its step starts. Check PyTorch support for Python 3.14 when Step 7 starts. All settings live in `config.yaml`.

**Working method:** One step at a time. Each step is reviewed before the next one starts.

### Step 1 results
- 1,440 clips, all valid (readable, 48 kHz, non-empty, actor in the file name matches the folder).
- 24 actors: 720 male clips, 720 female clips. 192 clips per emotion, 96 for neutral.
- Original length 2.94–5.27 s (mean 3.70 s).
- 5 clips are stereo; the rest are mono. Step 2 converts all clips to mono. Stereo clips: Actor_01 (2), Actor_05 (1), Actor_20 (2).

**`clips` table:** file_path, file_name, modality, vocal_channel, emotion_code, emotion, intensity_code, intensity, statement_code, statement, repetition, actor, gender, sample_rate, channels, num_samples, duration_s, audio_subtype, is_valid, error.

### Step 2 results
- Cleaning order: load at 16 kHz mono → light noise reduction (stationary, prop_decrease 0.5) → trim silence (top_db 30) → peak normalise (0.95) → pad/cut to 3.0 s (pad zeros at the end; if too long, keep the start).
- Cleaned clips are saved as float32 WAV in `processed/clean/Actor_XX/` (same file names as `dataset/`). The original `dataset/` is never changed.
- Speech length after trimming: median 1.76 s, 95th percentile 2.59 s, max 4.19 s.
- **3 s fixed length confirmed:** only 17 clips (1.2%) are longer and lose speech (0.23 s on average). At 3.5 s, 99.9% of clips would be kept in full, which is only a small gain.
- Longest speech: disgust (median 2.03 s) and calm. Shortest: surprised and neutral (about 1.6 s).
- Original loudness varies a lot by actor (median RMS from −52.9 dB for actor 9 to −34.9 dB for actor 10), so volume normalisation is needed.

**`clean_clips` table** (joins to `clips` on clip_id): clean_path, orig_duration_s, trimmed_duration_s, lead_silence_s, trail_silence_s, orig_peak, orig_rms_db, clean_rms_db, cut_s, pad_s.

**Charts** (`reports/figures/`): 01 class balance, 02 clip lengths before/after trimming, 03 speech length per emotion, 04 loudness per actor, 05 loudness per emotion after normalisation.

---

## How it works

```
Audio → Clean → Augment → Features ─→ CNN-BiLSTM ─┐
                    │                             ├─→ Fusion → Emotion → Dashboard
                    └───────────────→ wav2vec2 ───┘
```

| Branch | Input | What it learns |
|---|---|---|
| **CNN-BiLSTM** | Hand-crafted audio features | *How* the voice sounds: pitch, loudness, tone |
| **wav2vec2** | Raw audio | Deep voice patterns learned from large amounts of speech |

Each part of the model has one job:

| Part | Role |
|---|---|
| **CNN** | Local audio patterns (short bursts across nearby frames) |
| **BiLSTM** | Temporal patterns (how the voice changes over the clip) |
| **Transformer** (wav2vec2) | Long-range relationships across the whole clip |

- **Core model:** CNN-BiLSTM + wav2vec2. All main results come from this.

---

## Step-by-step pipeline

### Step 1: Read the data
- Read every `.wav` file in `dataset/`.
- Get the labels from the file name. Example: `03-01-05-02-01-02-14.wav` means emotion 05 (angry), intensity 02 (strong), actor 14.
- Save the clip list in a SQLite database (`ser.db`).

### Step 2: Explore and clean
- Check class balance, clip lengths and volume.
- Convert each clip to 16 kHz mono.
- Remove the silence at the start and end.
- Normalise the volume.
- Reduce background noise lightly (`noisereduce`). Strong noise removal can distort the voice.
- Pad or cut each clip to 3 seconds.

### Step 3: Split by actor
| Split | Actors | Clips |
|---|---|---|
| Train | 01–18 | 1,080 |
| Validation | 19–20 | 120 |
| Test | 21–24 | 240 |

Split by **actor**, not by clip. Then the model is tested only on voices it has never heard, and the score is honest.

### Step 4: Augment (training clips only)
Make extra training clips by adding noise, shifting the pitch (±2 semitones) and changing the speed (0.9× to 1.1×). Never augment validation or test clips.

### Step 5: Extract features
Cut the audio into 25 ms frames with a 10 ms hop, then apply the Fourier transform (STFT). From each frame, take **143 features**:

| Feature | Count | Meaning |
|---|---|---|
| MFCC + Δ + ΔΔ | 120 | Voice quality and how it changes |
| Chroma | 12 | Tone pattern |
| Spectral contrast | 7 | Clear or breathy voice |
| Pitch (F0) | 1 | How high or low the voice is |
| Zero crossing rate | 1 | Noisiness |
| RMS energy | 1 | Loudness |

Save the features in **Parquet** files so this slow step runs only once.

### Step 6: Baseline model
Train a simple **SVM** on summary statistics of each clip. The deep learning models must beat it.

### Step 7: CNN-BiLSTM branch
1. **CNN:** 1D convolution layers slide over the 143 features frame by frame and pick up local patterns (short bursts of pitch or energy).
2. **BiLSTM:** a 2-layer bidirectional LSTM reads the CNN output and learns how these patterns change over time.
3. **Attention:** shows which part of the clip mattered most.

Also train a plain BiLSTM (without the CNN) to check that the CNN actually helps.

### Step 8: wav2vec2 branch
`facebook/wav2vec2-base` reads the raw 16 kHz audio and gives a voice embedding. A small classifier head on top predicts the emotion. Fine-tune it on Google Colab (free GPU).

### Step 9: Fusion
Combine the two branches. Build in this order:
1. **Late fusion:** average the predictions of each branch (the core model)
2. **Early fusion:** join the embeddings, then classify
3. **Gated fusion:** the model learns which branch to trust for each clip

Test each branch alone, then both together (ablation).

### Step 10: Evaluate
- Test every model on actors 21–24.
- **Main metric:** macro F1, which treats all 8 emotions equally.
- Also report accuracy, a confusion matrix and per-class scores.
- Extra check: test on the **TESS** dataset (new voices, never used for training).

### Step 11: Dashboard
A **Streamlit** web app with these pages: dataset explorer, feature viewer, model results, and live prediction (upload or record a clip).

---

## Results (to be filled in)

| Model | Accuracy | Macro F1 | TESS Accuracy |
|---|---|---|---|
| SVM (baseline) | | | |
| BiLSTM (no CNN) | | | |
| CNN-BiLSTM | | | |
| wav2vec2 | | | |
| **CNN-BiLSTM + wav2vec2 (core)** | | | |

---

## Timeline (12 weeks)

| Weeks | Work |
|---|---|
| 1–2 | Setup, read the data, explore it, download TESS |
| 3–4 | Cleaning, split, augmentation, features |
| 5 | SVM baseline → **first result** |
| 6–7 | CNN-BiLSTM (and plain BiLSTM for comparison) |
| 8–9 | wav2vec2 |
| 9–10 | Late fusion, ablation, TESS test → **core project done** |
| 10 | Early and gated fusion |
| 11–12 | Dashboard, report, slides |

If time runs short, drop these first: gated fusion, early fusion, TESS.

---

## Known limitations
- RAVDESS is acted speech. Real emotions are subtler.
- The training set is small (1,080 clips), so the models can overfit.
- Calm and neutral sound very similar.

---

## Tools

| Purpose | Tool |
|---|---|
| Language | Python 3.10+ |
| Audio | librosa, soundfile, audiomentations, noisereduce |
| Data | NumPy, pandas |
| Configuration | PyYAML (`config.yaml`) |
| Storage | Parquet (PyArrow), SQLite |
| Machine learning | scikit-learn, PyTorch |
| Pretrained model | Hugging Face Transformers (wav2vec2) |
| Charts | matplotlib, seaborn, plotly |
| Dashboard | Streamlit |
| GPU | Google Colab (free T4) |

---

## Project folders

```
├── dataset/            RAVDESS audio (never modified)
├── research-papers/
├── notebooks/          EDA and experiments
├── src/                pipeline code
├── processed/clean/    cleaned 16 kHz mono clips (generated)
├── reports/figures/    EDA and result charts (generated)
├── features/           Parquet files (generated)
├── models/             saved models (generated)
├── dashboard/app.py    Streamlit app
├── config.yaml         all settings
└── requirements.txt
```

---

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python src/ingest.py                  # Step 1
python src/preprocess.py              # Steps 2–4
python src/eda.py                     # Step 2 charts (after preprocess)
python src/features.py                # Step 5
python src/train.py --model svm       # Step 6
python src/train.py --model lstm      # Step 7 (plain BiLSTM)
python src/train.py --model cnn_lstm  # Step 7 (CNN-BiLSTM)
python src/train.py --model wav2vec2  # Step 8 (use Colab)
python src/train.py --model fusion    # Step 9
python src/evaluate.py                # Step 10
streamlit run dashboard/app.py        # Step 11
```
