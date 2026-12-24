# 🎤 Speaker Identification Using Pitch

A Python-based speaker identification system that combines
digital signal processing and deep learning to recognize
speakers from their voice characteristics.

## 📌 Project Overview

Speaker Identification Using Pitch is a speech-processing
project designed to identify speakers using recorded or
live microphone audio.

The system extracts fundamental frequency (F0) using
autocorrelation and generates speaker embeddings using
the pretrained SpeechBrain ECAPA-TDNN model.

During identification, the extracted speaker embeddings
are compared with stored voice profiles using cosine
similarity.

The system identifies the most likely speaker or
returns an unknown-speaker result when the matching
conditions are not satisfied.

## ✨ Key Features

- Speaker enrollment using WAV recordings
- Speaker identification from audio files
- Live speaker identification using a microphone
- Fundamental frequency (F0) extraction
- ECAPA-TDNN speaker embedding extraction
- Cosine similarity-based speaker matching
- Unknown-speaker rejection
- Local JSON database for speaker profiles
- Pitch visualization using Matplotlib

## 🛠️ Technologies Used

- Python
- NumPy
- Librosa
- SciPy
- SoundFile
- SoundDevice
- PyTorch
- SpeechBrain
- Matplotlib
- JSON

## 🧠 Model Used

**SpeechBrain ECAPA-TDNN**

Pretrained model:

`speechbrain/spkrec-ecapa-voxceleb`

The model generates speaker embeddings that represent
voice characteristics.

These embeddings are compared with stored speaker
profiles to identify the speaker.

## ⚙️ Working Principle

1. Capture speech through a microphone or WAV file.
2. Convert audio to mono at a 16 kHz sampling rate.
3. Extract pitch using autocorrelation.
4. Generate speaker embeddings using ECAPA-TDNN.
5. Compare embeddings with stored speaker profiles.
6. Calculate cosine similarity scores.
7. Apply confidence and ambiguity thresholds.
8. Display the identified speaker or an unknown result.
9. Visualize pitch information using Matplotlib.

## 📂 Project Structure

    prodsppitch/
    |
    |-- main.py
    |-- pitch.py
    |-- pitchdetection.py
    |-- database.json
    |-- requirements.txt
    |-- README.md
    |-- enroll/
    |-- test/

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/nandanap997-cpu/prodsppitch.git
```

### 2. Open the Project Directory

```bash
cd prodsppitch
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

## ▶️ Run the Application

```bash
python main.py
```

The application provides three main operations:

1. Enroll speakers using WAV recordings.
2. Identify speakers from test WAV recordings.
3. Identify speakers using live microphone input.

## 📊 Speaker Identification Method

The system uses cosine similarity to compare
speaker embeddings.

A speaker is accepted when:

- The highest similarity score is at least 0.30.
- The difference between the best and second-best
  similarity scores is at least 0.01.

Otherwise, the system may return an unknown or
ambiguous speaker result.

These thresholds are implementation settings and
are not guarantees of identification accuracy.

## 📸 Project Screenshots

### Speaker Identification Result

![Speaker Identification Result](test3.png)

## 🔮 Future Improvements

- Improve recognition accuracy through further testing
- Evaluate performance with additional speakers
- Add a graphical user interface
- Explore real-time speaker identification
- Improve robustness in noisy environments

## 👩‍💻 Developed By

**Nandana P**

Project: Speaker Identification Using Pitch

Domain: Speech Processing and Speaker Recognition
