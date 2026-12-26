# Speech Emotion Recognition (SER) using Deep Learning

This project listens to a short English speech clip and predicts one of **8 emotions**:
neutral, calm, happy, sad, angry, fearful, disgust, surprised.

**Dataset:** RAVDESS. It has 1,440 clips from 24 actors (12 male, 12 female).
**Main reference:** Akinpelu & Viriri, *Deep Learning Framework for Speech Emotion Classification: A Survey*, IEEE Access, 2024.
**Requirements:** `SRS_Human_Emotion_Recognition_SER.docx` (version 1.1). This README follows it.

---

## Progress

**Last updated:** 2026-12-26. **Done:** Steps 1–8 (TESS check not done). **Next:** Step 9 (dashboard).

| Step | Status | Code | Output |
|---|---|---|---|
| 1. Read the data | ✅ Done | `src/ingest.py` | `ser.db` → table `clips` |
| 2. Explore and clean | ✅ Done | `src/preprocess.py`, `src/eda.py` | `processed/clean/`, `ser.db` → table `clean_clips`, `reports/figures/01–05` |
| 3. Split by actor | ✅ Done | `src/split.py` | `ser.db` → table `splits`, `split` column in `clean_data/metadata.csv` |
| 4. Augment | ✅ Done | `src/augment.py` | `processed/augmented/`, `ser.db` → table `augmented_clips` |
| 5. Extract MFCC features | ✅ Done | `src/features.py` | `features/train.parquet`, `val.parquet`, `test.parquet`, `scaler.json` |
| 6. **Part 1:** MFCC-CNN | ✅ Done | `src/train.py --model cnn` | `models/cnn.pt`, `cnn_history.csv`, `cnn_results.json`, `ser.db` → table `predictions`, `reports/figures/06–07` |
| 7. **Part 2:** wav2vec2 fine-tuning | ✅ Done | `src/train.py --model wav2vec2` | `models/wav2vec2.pt`, `wav2vec2_history.csv`, `wav2vec2_results.json`, `ser.db` → table `predictions`, `reports/figures/08–09` |
| 8. Evaluate and compare | ✅ Done (TESS optional, not done) | `src/train.py --seed N`, `src/evaluate.py` | `reports/results/*.csv`, `comparison.json`, `reports/figures/10–12` |
| 9. Dashboard | 🔄 In progress: live prediction page done | `dashboard/app.py`, `src/predict.py` | Streamlit app |

**Environment:** Local `.venv` with Python 3.14.3. Installed so far (pinned in `requirements.txt`): soundfile, PyYAML, numpy (2.5), pandas, librosa (1.0), noisereduce, matplotlib, seaborn, scikit-learn, pyarrow (26.0.1, Step 5), PyTorch 2.11.0 with CUDA 12.8 (Step 6; trains on the local RTX 4060 Laptop GPU), torchaudio 2.11.0 (Step 7; provides the pretrained wav2vec2-base, so the Hugging Face `transformers` library is not needed). Streamlit 1.69.0 (Step 9, dashboard). All settings live in `config.yaml`.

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
- **Runs are not exactly repeatable on the GPU.** A second run with the same seed (done on 2026-12-26 to check the Step 7 code changes, saved outside the project) gave test accuracy 0.675 and macro F1 0.648 (best epoch 39). The difference starts in epoch 1 (cuDNN maths is not deterministic) and grows because the validation score is noisy. So one CNN run is only a rough estimate; the official result above is the first run.

### Step 7 results
- Model: pretrained **wav2vec2-base** from torchaudio (`torchaudio.pipelines.WAV2VEC2_BASE`, trained on 960 h of LibriSpeech, no labels). No `transformers` library is used. Weights (360 MB) download once into the torch cache.
- Input: the raw 3 s clean clips (48,000 samples at 16 kHz), read from `processed/clean/` via the `splits` and `clean_clips` tables. No MFCC features. Training uses the **1,080 clean clips only** (`use_augmented: false` in `config.yaml`); val and test are the same 120 / 240 clips as the CNN.
- Head: average the last Transformer layer over time (149 frames) → dropout 0.3 → dense 256 → ReLU → dropout 0.3 → 8 outputs. The CNN front end of wav2vec2 stays frozen; the 12 Transformer layers and the head are trained (90.4M of 94.6M parameters).
- Training (settings in `config.yaml`, `wav2vec2:`): AdamW (encoder lr 3e-5, head lr 1e-3, weight decay 0.01), batch 8, linear warm-up over the first 10 % of steps then linear decay, gradient clipping 1.0, bf16 mixed precision, cross-entropy. Early stopping on validation macro F1 (patience 6). Seed 42.
- Run on the local RTX 4060 (Colab not needed; peak memory about 2 GB at batch 8): 14 epochs in 3.1 minutes. Best epoch 8 (validation macro F1 0.753). Training accuracy reached 0.99, so the model overfits strongly after epoch 8.
- **Test (actors 21-24, 240 clips, run once): accuracy 0.733, macro F1 0.717.** This is 0.146 macro F1 above the official CNN run (0.571) and 0.069 above the CNN re-run (0.648).

| Emotion | Precision | Recall | F1 |
|---|---|---|---|
| neutral | 0.667 | 0.500 | 0.571 |
| calm | 0.696 | 1.000 | 0.821 |
| happy | 0.531 | 0.531 | 0.531 |
| sad | 0.724 | 0.656 | 0.689 |
| angry | 0.905 | 0.594 | 0.717 |
| fearful | 1.000 | 0.625 | 0.769 |
| disgust | 0.794 | 0.844 | 0.818 |
| surprised | 0.696 | 1.000 | 0.821 |

- Better than the CNN on 7 of 8 emotions (not on disgust). The biggest gains are sad (0.31 → 0.69), happy (0.25 → 0.53) and neutral (0.37 → 0.57).
- Remaining mix-ups: happy → surprised (9 of 32), angry → happy (8), neutral → calm (6), sad → calm (6) and sad → disgust (5). Calm and surprised get every clip right (recall 1.0) but also attract other emotions.
- The validation score is still noisy (2 actors): validation F1 moved between 0.55 and 0.75 after epoch 3.
- Charts: `08_wav2vec2_training.png`, `09_wav2vec2_confusion.png`. Test predictions are in the `predictions` table with `model = 'wav2vec2'`.

### Step 8 results
- **Why several runs:** one GPU run is not exactly repeatable, and with only 2 validation actors the chosen epoch changes a lot (see Step 6). So each model was trained **3 times** with seeds 42 (the official run), 1 and 2 (`python src/train.py --model <m> --seed N`; settings in `config.yaml`, `evaluate:`). Extra runs save only their results and predictions (`model = 'cnn_seed1'` etc.), not a checkpoint or charts. All 6 runs are scored on the same 240 test clips.
- `src/evaluate.py` reads the `predictions` table and needs no GPU.

| Run (test, actors 21–24) | CNN accuracy | CNN macro F1 | wav2vec2 accuracy | wav2vec2 macro F1 |
|---|---|---|---|---|
| seed 42 (official) | 0.608 | 0.571 | 0.733 | 0.717 |
| seed 1 | 0.521 | 0.517 | 0.771 | 0.766 |
| seed 2 | 0.617 | 0.595 | 0.758 | 0.746 |
| **mean ± std** | **0.582 ± 0.053** | **0.561 ± 0.040** | **0.754 ± 0.019** | **0.743 ± 0.024** |

- **wav2vec2 is clearly better:** +0.18 macro F1 on average, and its worst run (0.717) beats the CNN's best run (0.595). It is also more stable (std 0.024 vs 0.040).
- **The gain is not luck.** With the same seed, the clips that only one model gets right are mostly wav2vec2's: 48 vs 18 (seed 42), 67 vs 7 (seed 1), 45 vs 11 (seed 2). McNemar's exact test gives p < 0.001 for every seed. The two models give the same answer on 60–68 % of clips.

| Emotion | CNN F1 (mean) | wav2vec2 F1 (mean) |
|---|---|---|
| neutral | 0.352 | 0.657 |
| calm | 0.650 | 0.829 |
| happy | 0.340 | 0.614 |
| sad | 0.403 | 0.628 |
| angry | 0.681 | 0.812 |
| fearful | 0.527 | 0.748 |
| disgust | 0.698 | 0.826 |
| surprised | 0.836 | 0.831 |

- wav2vec2 is better on 7 of 8 emotions; surprised is a tie (both about 0.83, recall 94–97 %). The biggest gains are neutral (+0.31), happy (+0.27) and sad (+0.23). (In the single official run the CNN looked better on angry and disgust; over 3 runs it is not, and its disgust F1 ranges from 0.46 to 0.85.)
- Mistakes both models still make (pooled confusion matrices, `12_compare_confusion.png`): sad → calm (CNN 39 %, wav2vec2 23 %), happy → surprised (17 %, 22 %), happy → neutral (23 %, 18 %), fearful → sad (20 %, 21 %). Calm is the easiest class for wav2vec2 (96 % recall) and attracts neutral and sad clips.
- **Gender:** both models do better on the female test actors (22, 24): macro F1 CNN 0.604 vs 0.511 (male), wav2vec2 0.786 vs 0.693. With only 2 actors per gender, this may be about these voices rather than gender.
- **Per actor** (macro F1, mean over runs): actor 23 is hardest (CNN 0.471, wav2vec2 0.689), actor 24 easiest (0.656, 0.802). wav2vec2 is better for every actor.
- **Model for the dashboard:** wav2vec2 (`models/wav2vec2.pt`, the official seed-42 run).
- Files in `reports/results/`: `run_scores.csv`, `model_comparison.csv` (mean, std, min, max), `per_class_f1.csv`, `group_f1.csv` (gender and actor), `agreement.csv` (same-seed comparison with McNemar p-value), `comparison.json` (everything, plus pooled confusion matrices).
- Charts: `10_compare_runs.png` (every run), `11_compare_per_class_f1.png` (F1 per emotion with the range over runs), `12_compare_confusion.png` (pooled confusion matrices in %).
- **Not done:** the optional TESS test on new voices (needs the TESS dataset downloaded first). Put on hold on 2026-12-26.

### Step 9 progress (dashboard)
- **Done: live prediction page** (`streamlit run dashboard/app.py`). Upload a clip (wav, flac, ogg or mp3) or pick one of the 240 RAVDESS test clips (actors 21–24, with the true emotion shown). Both models predict side by side: predicted emotion, confidence, a bar chart of all 8 probabilities (hover for values), and whether the models agree. The cleaned clip can be played back. Warnings appear if speech was cut at 3 s or almost no speech was found. Microphone recording is not included.
- `src/predict.py` holds the prediction code (no Streamlit), so it can also be used from the command line: `python src/predict.py clip.wav`. A new clip goes through the same steps as training: Step 2 cleaning (`preprocess.clean_clip`), then Step 5 MFCC + scaling with `features/scaler.json` for the CNN, and the raw cleaned audio for wav2vec2. Both checkpoints are loaded once.
- **Check:** running the predictor on the 240 original test files gave the same prediction as the saved Step 6/7 results for **every clip, for both models** (accuracy 0.608 and 0.733 again). So the dashboard processes new clips exactly like the training data. Prediction takes about 0.06 s per clip on the GPU.
- Still to do (not started): dataset explorer, feature viewer, model results pages.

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
wav2vec2-base (the same pretrained Facebook model, loaded through torchaudio) reads the raw 16 kHz audio (no hand-crafted features). A small classification head on top predicts the **8 emotion classes**. Fine-tune it on the local GPU (Google Colab is the fallback). Save the checkpoint and the predicted probabilities.

### Step 8: Evaluate and compare
- Test both models once on actors 21–24.
- **Main metric:** macro F1, which treats all 8 emotions equally.
- Also report accuracy, precision, recall, a confusion matrix and per-class scores.
- Compare Part 1 and Part 2 in one results table.
- Optional extra check: test on the **TESS** dataset (new voices, never used for training; only the 7 emotions it shares with RAVDESS).

### Step 9: Dashboard
A **Streamlit** web app with these pages: dataset explorer, feature viewer, model results, and live prediction (upload or record a clip) using the better model.

---

## Results

Test actors 21–24 (240 clips). Mean ± standard deviation over 3 training runs (seeds 42, 1, 2); the official seed-42 run is in brackets.

| Model | Accuracy | Macro F1 | TESS Accuracy |
|---|---|---|---|
| Part 1: MFCC-CNN | 0.582 ± 0.053 (0.608) | 0.561 ± 0.040 (0.571) | not done |
| Part 2: wav2vec2 (fine-tuned) | **0.754 ± 0.019** (0.733) | **0.743 ± 0.024** (0.717) | not done |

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
| Pretrained model | torchaudio (wav2vec2-base, `torchaudio.pipelines.WAV2VEC2_BASE`) |
| Charts | matplotlib, seaborn, plotly |
| Dashboard | Streamlit |
| GPU | Local RTX 4060 Laptop GPU (Google Colab free T4 as fallback) |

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
python src/train.py --model wav2vec2  # Step 7 (Part 2, about 3 min on the RTX 4060)
python src/train.py --model cnn --seed 1       # Step 8: extra runs (seeds 1 and 2, both models)
python src/train.py --model cnn --seed 2
python src/train.py --model wav2vec2 --seed 1
python src/train.py --model wav2vec2 --seed 2
python src/evaluate.py                # Step 8 (comparison)
streamlit run dashboard/app.py        # Step 9 (opens http://localhost:8501)
python src/predict.py clip.wav        # Step 9: predict one clip from the command line
```
Steps 1–8 work. Step 9 has the live prediction page so far. Install PyTorch and torchaudio from the CUDA 12.8 index (see `requirements.txt`).
