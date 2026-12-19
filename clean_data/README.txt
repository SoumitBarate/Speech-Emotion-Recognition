CLEANED RAVDESS CLIPS (preprocessed, ready for feature extraction)
===================================================================

Contents
--------
Actor_01/ ... Actor_24/   1,440 cleaned WAV files (60 per actor).
                          File names are the same as in the original RAVDESS dataset.
metadata.csv              One row per clip with its labels (see "Columns" below).

Audio format
------------
- 16,000 Hz, mono, float32 WAV
- Every clip is exactly 3.0 s long (48,000 samples)

How each clip was cleaned (in this order)
-----------------------------------------
1. Loaded at 16 kHz and converted to mono
2. Light noise reduction (noisereduce, stationary, prop_decrease = 0.5)
3. Silence trimmed from the start and end (librosa, top_db = 30)
4. Peak-normalised to 0.95
5. Padded with zeros at the end, or cut (keeping the start), to 3.0 s

Do NOT resample or re-normalise these files. Load them as-is, for example:
    y, sr = librosa.load(path, sr=None)   # sr will be 16000

File name format (example: 03-01-05-02-01-02-14.wav)
----------------------------------------------------
modality - vocal channel - EMOTION - intensity - statement - repetition - ACTOR
Emotion codes: 01 neutral, 02 calm, 03 happy, 04 sad, 05 angry,
               06 fearful, 07 disgust, 08 surprised
Odd actor number = male, even actor number = female.

Columns in metadata.csv
-----------------------
path                relative path to the WAV file (e.g. Actor_01/03-01-01-01-01-01-01.wav)
file_name           WAV file name
actor               1-24
gender              male / female
emotion_code        1-8
emotion             emotion name (the label to predict)
intensity           normal / strong
statement           which of the two sentences is spoken
repetition          1 or 2
trimmed_duration_s  length of the speech after silence trimming (before pad/cut)
cut_s               seconds of speech cut off to fit 3.0 s (0 for almost all clips)
pad_s               seconds of zero padding added at the end
clean_rms_db        loudness of the cleaned clip (dB)

Planned split (by actor, so test voices are never heard in training)
--------------------------------------------------------------------
Train: actors 01-18 (1,080 clips)   Validation: 19-20 (120)   Test: 21-24 (240)

How the data is used (two parts, see the project README / SRS v1.1)
-------------------------------------------------------------------
Part 1 (MFCC -> CNN), Step 5 feature spec:
  25 ms frames (400 samples), 10 ms hop (160 samples) -> STFT ->
  40 MFCC + delta + delta-delta = 120 values per frame, about 300 frames
  per 3 s clip. Scale with training-set statistics only. Save as Parquet.
Part 2 (wav2vec2 fine-tuning): uses these cleaned 16 kHz clips directly
  as raw audio; no MFCC needed.
