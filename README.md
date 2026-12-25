# Speech Emotion Recognition (SER) using Deep Learning

This project listens to a short English speech clip and predicts one of **8 emotions**:
neutral, calm, happy, sad, angry, fearful, disgust, surprised.

**Dataset:** RAVDESS. It has 1,440 clips from 24 actors (12 male, 12 female).
**Main reference:** Akinpelu & Viriri, *Deep Learning Framework for Speech Emotion Classification: A Survey*, IEEE Access, 2024.
**Requirements:** `SRS_Human_Emotion_Recognition_SER.docx` (version 1.1). This README follows it.

---

## Progress

**Last updated:** 2026-12-25. **Done:** Steps 1–6. **Next:** Step 7 (Part 2: wav2vec2).

| Step | Status | Code | Output |
|---|---|---|---|
| 1. Read the data | ✅ Done | `src/ingest.py` | `ser.db` → table `clips` |
| 2. Explore and clean | ✅ Done | `src/preprocess.py`, `src/eda.py` | `processed/clean/`, `ser.db` → table `clean_clips`, `reports/figures/01–05` |
| 3. Split by actor | ✅ Done | `src/split.py` | `ser.db` → table `splits`, `split` column in `clean_data/metadata.csv` |
| 4. Augment | ✅ Done | `src/augment.py` | `processed/augmented/`, `ser.db` → table `augmented_clips` |
| 5. Extract MFCC features | ✅ Done | `src/features.py` | `features/train.parquet`, `val.parquet`, `test.parquet`, `scaler.json` |
| 6. **Part 1:** MFCC-CNN | ✅ Done | `src/train.py --model cnn` | `models/cnn.pt`, `cnn_history.csv`, `cnn_results.json`, `ser.db` → table `predictions`, `reports/figures/06–07` |
| 7. **Part 2:** wav2vec2 fine-tuning | ⏳ Next | | |
| 8. Evaluate and compare | Not started | | |
| 9. Dashboard | Not started | | |

**Environment:** Local `.venv` with Python 3.14.3. Installed so far (pinned in `requirements.txt`): soundfile, PyYAML, numpy (2.5), pandas, librosa (1.0), noisereduce, matplotlib, seaborn, scikit-learn, pyarrow (26.0.1, Step 5), PyTorch 2.11.0 with CUDA 12.8 (Step 6; trains on the local RTX 4060 Laptop GPU). Transformers and Streamlit are **not installed yet**; add each when its step starts. All settings live in `config.yaml`.

**Working method:** One step at a time. Each step is reviewed before the next one starts.

**Shared clean data:** `clean_data/` holds a copy of the 1,440 cleaned clips with `metadata.csv` and a `README.txt`, ready to hand over for feature extraction. The audio is too large for GitHub, so it is shared separately (for example on Google Drive).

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

### Step 3 results
- Actor lists are in `config.yaml` (`split:`). The script stops if an actor is missing, in two splits, or if a split is not gender balanced.
- Train: actors 01–18, 1,080 clips (540 male / 540 female). Validation: actors 19–20, 120 clips (60 / 60). Test: actors 21–24, 240 clips (120 / 120).
- Every split has the same emotion mix: 8 clips per emotion per actor (4 for neutral).

**`splits` table** (joins to `clips` and `clean_clips` on clip_id): clip_id, actor, split (`train` / `val` / `test`).

### Step 4 results
- Only the 1,080 training clips are augmented; the script reads the `splits` table and refuses val/test clips.
- One new clip of each type per training clip: **noise** (white noise, SNR 15–30 dB relative to the speech), **pitch** (±0.5–2 semitones), **speed** (rate 0.90–1.10, pitch kept). Settings are in `config.yaml` (`augment:`); random values use `seed: 42`.
- Each new clip is made 3.0 s again and peak-normalised to 0.95, like the clean clips. Checked: all 3,240 files are 3.0 s at 16 kHz, with no silent or broken audio.
- Done with librosa and NumPy (already installed), so `audiomentations` is not needed.
- **Training set for Step 5:** 1,080 clean + 3,240 augmented = 4,320 clips. Validation (120) and test (240) stay clean only.
- Saved as float32 WAV in `processed/augmented/Actor_XX/<name>_<type>.wav`.

**`augmented_clips` table** (joins to `clips` on clip_id): aug_id, clip_id, aug_type (`noise` / `pitch` / `speed`), param (SNR dB / semitones / rate), aug_path.

### Step 5 results
- Settings (in `config.yaml`, `features:`): 25 ms window (400 samples), 10 ms hop (160 samples), FFT size 512, 64 mel filters, 40 MFCC + Δ + ΔΔ (delta width 9).
- Each clip gives a **301 × 120** matrix (301 frames for 3 s; 120 values per frame). All 4,680 clips gave the same shape, with no NaN or infinite values.
- Scaling: each of the 120 values is scaled to mean 0, std 1 using the **training clips only** (clean + augmented, 4,320 clips). Val and test use the same numbers. After scaling, val/test have std 1.12 / 1.10: they are new voices and not augmented, so this small difference is expected.
- Files in `features/` (Parquet, zstd compressed):

| File | Clips | Size |
|---|---|---|
| `train.parquet` | 4,320 (1,080 clean + 1,080 each of noise / pitch / speed) | 416 MB |
| `val.parquet` | 120 (clean) | 11 MB |
| `test.parquet` | 240 (clean) | 21 MB |
| `scaler.json` | training mean/std for the 120 values, plus the settings | small |

- Columns: clip_id, aug_type (`none` for clean clips), actor, gender, emotion, label (0–7 = emotion_code − 1), split, features (301 × 120 float32, stored flat; the shape is saved in the file metadata as `feature_shape`).
- To load: `X = np.asarray(table.column("features").combine_chunks().flatten()).reshape(len(table), 301, 120)`.
- `scaler.json` is also used by the dashboard to process a new clip the same way.

### Step 6 results
- Input: each clip is a 3-channel image (MFCC, Δ, ΔΔ), 40 coefficients × 301 frames.
- Model (settings in `config.yaml`, `cnn:`): 4 conv blocks (32, 64, 128, 128 filters; conv 3×3 → batch norm → ReLU → max pool 2×2 → dropout 0.2), global average pooling, dense 128 with dropout 0.5, 8 outputs. 258,728 parameters.
- Training: Adam (lr 0.001, weight decay 0.0001), batch 32, cross-entropy. The learning rate is halved when validation loss stops improving. Early stopping on validation macro F1 (patience 15). Seed 42.
- Run: 32 epochs in 1 minute on the GPU. Best epoch 17 (validation macro F1 0.732). Training accuracy reached 0.875 and kept rising, so the model overfits.
- **Test (actors 21–24, 240 clips, run once): accuracy 0.608, macro F1 0.571.**

| Emotion | Precision | Recall | F1 |
|---|---|---|---|
| neutral | 0.296 | 0.500 | 0.372 |
| calm | 0.566 | 0.938 | 0.706 |
| happy | 0.375 | 0.188 | 0.250 |
| sad | 0.421 | 0.250 | 0.314 |
| angry | 0.722 | 0.812 | 0.765 |
| fearful | 0.812 | 0.406 | 0.542 |
| disgust | 0.926 | 0.781 | 0.847 |
| surprised | 0.652 | 0.938 | 0.769 |

- Best: disgust, surprised, angry, calm. Worst: happy, sad, neutral. Many clips are predicted as calm or neutral (calm recall 0.94 but precision 0.57). Biggest mix-ups: sad → calm (14 of 32), happy → surprised / neutral (8 and 7), fearful → happy / sad (7 each).
- **The validation score is noisy.** It uses only 2 actors (120 clips), and validation F1 jumps between 0.39 and 0.73 from one epoch to the next. So the best epoch depends partly on luck, and the validation score (0.73) is much higher than the test score (0.57).
- `predictions` table (joins to `clips` on clip_id): model, clip_id, split, label, pred, p_0–p_7 (probability per emotion). Step 8 reads it to compare the models.
- Charts: `06_cnn_training.png` (loss, accuracy, F1 per epoch), `07_cnn_confusion.png` (test confusion matrix).

---

## How it works

The project has **two parts**. Both use the same cleaned clips and the same split by actor, so their results can be compared fairly.

```
                         ┌─→ Augment → MFCC features → CNN ─────────┐   Part 1
Audio → Clean → Split ───┤                                          ├─→ Evaluate & compare → Dashboard
                         └─→ wav2vec2 fine-tuning (raw audio) ──────┘   Part 2
```

| Part | Input | Model | Goal |
|---|---|---|---|
| **Part 1: MFCC-CNN** | MFCC features (hand-crafted) | CNN | First, reliable accuracy with the classic deep learning approach |
| **Part 2: advanced SER** | Raw 16 kHz audio | wav2vec2 fine-tuned, 8 classes | Better accuracy from a pretrained Transformer |

The Part 1 result is the reference: Part 2 shows how much a pretrained model improves on hand-crafted features. The better model is used for live prediction on the dashboard.

---

## Step-by-step pipeline

### Step 1: Read the data
- Read every `.wav` file in `dataset/`.
- Get the labels from the file name. Example: `03-01-05-02-01-02-14.wav` means emotion 05 (angry), intensity 02 (strong), actor 14.
- Check each file: it opens, it is 48 kHz, it is not empty, and the actor in the file name matches the folder.
- Save the clip list in a SQLite database (`ser.db`).

### Step 2: Explore and clean
- Check class balance, clip lengths and volume.
- Convert each clip to 16 kHz mono.
- Reduce background noise lightly (`noisereduce`). Strong noise removal can distort the voice.
- Remove the silence at the start and end.
- Normalise the volume.
- Pad or cut each clip to 3 seconds.

### Step 3: Split by actor
| Split | Actors | Clips |
|---|---|---|
| Train | 01–18 | 1,080 |
| Validation | 19–20 | 120 |
| Test | 21–24 | 240 |

Split by **actor**, not by clip. Then the model is tested only on voices it has never heard, and the score is honest. Every split is gender balanced.

### Step 4: Augment (training clips only)
Make extra training clips by adding noise, shifting the pitch (±2 semitones) and changing the speed (0.9× to 1.1×). Never augment validation or test clips.
Augmentation happens before feature extraction, so Step 5 extracts features once from the clean and augmented WAV files together.

### Step 5: Extract MFCC features (for Part 1)
Cut the audio into 25 ms frames with a 10 ms hop, then apply the Fourier transform (STFT). From each frame, take **40 MFCC + Δ + ΔΔ = 120 values**. A 3 s clip gives about 300 frames.

Scale the features using training-set statistics only. Save them in **Parquet** files so this slow step runs only once.

### Step 6: Part 1: MFCC-CNN
1. **CNN:** convolution and pooling layers read the MFCC frames of a clip and learn local patterns across time and frequency.
2. **Classifier:** fully connected layers with dropout and a softmax output predict one of the 8 emotions.
3. Train on actors 01–18, and use actors 19–20 for early stopping and tuning.
4. **Check the accuracy** (and macro F1) on the test actors 21–24. This is the Part 1 result.

### Step 7: Part 2: wav2vec2 fine-tuning (advanced SER)
`facebook/wav2vec2-base` reads the raw 16 kHz audio (no hand-crafted features). A small classification head on top predicts the **8 emotion classes**. Fine-tune it on Google Colab (free GPU). Save the checkpoint and the predicted probabilities.

### Step 8: Evaluate and compare
- Test both models once on actors 21–24.
- **Main metric:** macro F1, which treats all 8 emotions equally.
- Also report accuracy, precision, recall, a confusion matrix and per-class scores.
- Compare Part 1 and Part 2 in one results table.
- Optional extra check: test on the **TESS** dataset (new voices, never used for training; only the 7 emotions it shares with RAVDESS).

### Step 9: Dashboard
A **Streamlit** web app with these pages: dataset explorer, feature viewer, model results, and live prediction (upload or record a clip) using the better model.

---

## Results (to be filled in)

| Model | Accuracy | Macro F1 | TESS Accuracy |
|---|---|---|---|
| Part 1: MFCC-CNN | 0.608 | 0.571 | |
| Part 2: wav2vec2 (fine-tuned) | | | |

---

## Timeline (12 weeks)

| Weeks | Work |
|---|---|
| 1–2 | Setup, read the data, explore it, download TESS |
| 3–4 | Cleaning, split, augmentation, MFCC features |
| 5–6 | **Part 1:** MFCC-CNN → **first accuracy result** |
| 7–9 | **Part 2:** wav2vec2 fine-tuning on Colab |
| 10 | Evaluate and compare both parts, TESS test → **core project done** |
| 11–12 | Dashboard, report, slides |

If time runs short, drop the TESS test first.

---

## Known limitations
- RAVDESS is acted speech. Real emotions are subtler.
- The training set is small (1,080 clips), so the models can overfit.
- Calm and neutral sound very similar.

---

## Tools

| Purpose | Tool |
|---|---|
| Language | Python 3 (venv uses 3.14; fall back to 3.12 if PyTorch needs it), SQL |
| Audio | librosa (also used for augmentation), soundfile, noisereduce |
| Data | NumPy, pandas |
| Configuration | PyYAML (`config.yaml`) |
| Storage | Parquet (PyArrow), SQLite |
| Machine learning | PyTorch (CNN, fine-tuning), scikit-learn (scaling, metrics) |
| Pretrained model | Hugging Face Transformers (wav2vec2) |
| Charts | matplotlib, seaborn, plotly |
| Dashboard | Streamlit |
| GPU | Google Colab (free T4) |

---

## Project folders

```
├── dataset/            RAVDESS audio (never modified; not in Git)
├── research-papers/
├── notebooks/          EDA and experiments
├── src/                pipeline code
├── processed/clean/    cleaned 16 kHz mono clips (generated)
├── clean_data/         shareable copy of the clean clips + metadata.csv
├── reports/figures/    EDA and result charts (generated)
├── features/           MFCC Parquet files (generated)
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
python src/preprocess.py              # Step 2 (cleaning)
python src/eda.py                     # Step 2 charts (after preprocess)
python src/split.py                   # Step 3
python src/augment.py                 # Step 4
python src/features.py                # Step 5 (MFCC)
python src/train.py --model cnn       # Step 6 (Part 1)
python src/train.py --model wav2vec2  # Step 7 (Part 2, use Colab)
python src/evaluate.py                # Step 8
streamlit run dashboard/app.py        # Step 9
```
`train.py --model cnn` works. Scripts for Steps 7–9 do not exist yet; the names above are the plan.
