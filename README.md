# 🤟 ASL AI Agent – Real-Time Sign Language Recognition

A real-time AI system that recognizes American Sign Language (ASL) gestures using a webcam and converts them into text.

---

## 🚀 Project Overview

This project uses:

* **MediaPipe Hands** for hand landmark detection
* **Custom feature engineering** (pose + relative geometry + motion)
* **LSTM neural network** for temporal modeling
* **Motion-triggered inference** for accurate real-time prediction

The system captures hand movements, processes them into structured features, and predicts ASL signs in real time.

---

## 🎯 Current Capabilities

* Recognizes isolated ASL signs:

  * HELLO
  * THANKYOU
  * YES
  * NO
  * HELP
  * BACKGROUND

* Real-time webcam inference

* Motion-based sign detection (no continuous rolling prediction)

* Improved accuracy through feature engineering

---

## 🧠 Key Learnings

This project evolved through several important insights:

### 1. Inference must match training

Early failures were due to mismatch:

* Training → clean 30-frame sequences
* Realtime → noisy rolling windows

Fix:

```text
Motion trigger → capture 30 frames → predict once
```

---

### 2. Feature representation matters more than model complexity

Final feature set:

```text
Raw landmarks (63)
+ Relative coordinates (63)
+ Velocity (63)
= 189 features per frame
```

This significantly improved separability between signs.

---

### 3. Data quality > model complexity

Key improvements:

* Removed tracking-loss samples
* Trimmed idle frames
* Added controlled data variation

---

## 🏗️ Project Structure

```
asl-ai-agent/
│
├── data/
│   ├── processed/         # Training data (.npy files)
│   └── quarantine/        # Rejected samples
│
├── models/
│   └── asl_model.pth      # Trained model
│
├── src/
│   ├── data/
│   │   └── dataset.py
│   │
│   ├── models/
│   │   └── lstm_model.py
│   │
│   ├── inference/
│   │   └── realtime.py
│   │
│   ├── utils/
│   │   └── clean_dataset.py
│   │
│   └── test_model.py
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
git clone <repo-url>
cd asl-ai-agent

python -m venv venv
source venv/bin/activate  # macOS/Linux
venv\Scripts\activate     # Windows

pip install -r requirements.txt
```

---

## 📊 Data Collection

Run:

```bash
python src/data/collect_data.py
```

Features:

* Manual recording per class
* Auto brightness/contrast normalization
* Idle-frame trimming
* Tracking-loss rejection

---

## 🧪 Training

```bash
python src/train.py
```

Model:

* Input: `(30, 189)`
* LSTM (2 layers, hidden=128)
* Fully connected classifier

---

## 🔍 Model Testing

Test saved samples:

```bash
python src/test_model.py
```

This helps verify:

* Training accuracy vs real performance
* Class confusion issues

---

## 🎥 Real-Time Inference

```bash
python src/inference/realtime.py
```

### How it works:

1. Detect motion
2. Capture 30 frames
3. Run model once
4. Display prediction
5. Cooldown

---

## ⚠️ Limitations

* Only supports isolated signs (not continuous ASL sentences)
* Single-hand tracking (two-hand signs simplified)
* Sensitive to signing style differences
* Limited vocabulary

---

## 🔮 Future Improvements

* Multi-sign phrase recognition
* ASL grammar → English translation
* Two-hand modeling
* Transformer-based architecture
* Larger dataset (e.g., WLASL integration)

---

## 🧩 Tech Stack

* Python
* PyTorch
* OpenCV
* MediaPipe

---

## 🏁 Status

✅ MVP complete
✅ Real-time working
🚧 Expanding vocabulary and robustness

---

## 💡 Key Insight

> The biggest improvement did not come from changing the model —
> it came from aligning **data, features, and inference strategy**.

---

## 📬 Contributing

Open to experimentation and improvements.
Focus areas:

* Better feature engineering
* Dataset expansion
* Real-time robustness


