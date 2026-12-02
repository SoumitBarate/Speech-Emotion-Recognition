# Human Emotion Recognition from Speech Signals (SER) and Classification using DL Framework

🚧 **Status:** In progress 

## About
A multimodal system that detects human emotion from speech. It looks at **how** something is said (the sound) and **what** is said (the words), then combines both to give a final emotion score, for example Angry: 80%, Sad: 15%.

## Pipeline
1. **Dataset:** record speech audio
2. **Cleaning:** trim silence with `librosa.effects.trim`
3. **Framing:** split the audio into 25 ms frames (a 5-second clip gives about 200 frames)
4. **Spectrogram (FFT):** break each frame into its pitch (Hz) and strength
5. **Feature extraction:** MFCC, Chroma, Tonnetz, Spectral Contrast
6. **Storage:** features saved in SQL and Parquet
7. **Audio model:** LSTM learns emotion from the frame sequence, keeping the order of frames
8. **Speech to text:** Whisper converts the audio to text
9. **Text model:** BERT gives an emotion score from the words
10. **Fusion:** combines the sound and text scores into one final prediction
11. **Dashboard:** shows the predicted emotion and its scores

## Tech Stack
- **Language:** Python
- **Audio processing:** Librosa, NumPy (FFT)
- **Deep learning:** TensorFlow / Keras (LSTM)
- **Speech to text:** OpenAI Whisper
- **NLP:** BERT (Hugging Face Transformers)
- **Storage:** SQL, Parquet (Pandas / PyArrow)
- **Dashboard:** to be decided
- **Tools:** Jupyter Notebook, Git, GitHub

## Progress
- [x] Project setup and pipeline design
- [ ] Dataset recording and collection
- [ ] Audio cleaning and framing
- [ ] Feature extraction and storage
- [ ] LSTM audio model
- [ ] Whisper + BERT text model
- [ ] Fusion model
- [ ] Dashboard

## Results
Will be added once the models are trained.
