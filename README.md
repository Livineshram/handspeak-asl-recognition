# HandSpeak — Real-Time ASL Sign Recognition

HandSpeak is a desktop application that recognises 75 American Sign Language (ASL) signs from live webcam input and turns recognised signs into text. The project combines MediaPipe Holistic landmark extraction, a TensorFlow/Keras Bidirectional LSTM (BiLSTM) model, and a PyQt5 interface.

The project was developed as a final-year project for the BSc (Hons) Computer Science (Artificial Intelligence) programme at Asia Pacific University.

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-green)
![Classes](https://img.shields.io/badge/ASL%20signs-75-purple)
![License](https://img.shields.io/badge/License-MIT-blue)

## Results

The included evaluation report records the following results on a held-out test set:

| Metric | Result |
|---|---:|
| Sign classes | 75 |
| Test samples | 889 |
| Test accuracy | **98.88%** |
| Top-3 accuracy | **99.55%** |
| Input sequence | 30 frames × 225 features |

These are results from the project's evaluation split; performance in live use can vary with camera quality, lighting, signing style, and the position of the hands/body.

See [reports/evaluation.txt](reports/evaluation.txt) for the per-class classification report.

## Features

- Live webcam-based ASL sign recognition
- MediaPipe Holistic extraction of left-hand, right-hand, and pose landmarks
- Temporal sequence classification with a trained TensorFlow/Keras BiLSTM model
- PyQt5 desktop interface with prediction confidence and recognition controls
- Sentence building and basic grammar correction
- Optional text-to-speech and transcript export
- Data collection utility for recording additional sign samples
- Jupyter notebook containing the model training and evaluation workflow

## Project screenshots

| Dataset exploration | Training curves | Confusion matrix |
|---|---|---|
| ![Dataset exploration](images/asl_dataset_audit.png) | ![Training curves](images/asl_training_1779220826.png) | ![Confusion matrix](images/asl_personal_confusion_matrix.png) |

## Repository structure

```text
.
├── Code/
│   ├── application.py                 # Main PyQt5 application
│   ├── collect.py                     # Webcam data collection utility
│   └── asl_personal_training_v3.ipynb # Training and evaluation notebook
├── analytics/
│   └── evaluation.txt
├── images/                            # Dataset and model visualisations
├── models/
│   ├── asl_personal_model_export.keras
│   ├── asl_personal_labels.npy
│   ├── asl_personal_norm.npz
│   └── asl_personal_fold*.h5           # Cross-validation fold models
├── reports/
│   └── evaluation.txt
├── settings/
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

Runtime folders such as `recordings/` are created by the application when needed. The optional `Assets/sign_videos/` folder is used for reference sign videos when those assets are available; it is not required for model inference.

## Requirements

- Windows 10/11 recommended
- Python 3.10
- A webcam
- Microphone/speakers if using audio features
- The model files in `models/` (included in this repository)

Python 3.10 is the recommended environment for this project because the computer-vision and machine-learning dependencies can be version-sensitive. If you use another Python version, check the compatibility of TensorFlow and MediaPipe before installing.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Livineshram/handspeak-asl-recognition.git
cd handspeak-asl-recognition
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Launch HandSpeak

```bash
python Code/application.py
```

Allow the application to access your webcam when prompted. The application loads the exported model and its matching label and normalisation files from `models/`.

## Collect additional samples

To launch the webcam data collection utility:

```bash
python Code/collect.py
```

The collector writes samples to `my_asl_data/`. This raw data directory is intentionally excluded from Git because it can become large.

## Dataset

The raw project dataset is hosted separately on Hugging Face:

[HandSpeak ASL Dataset](https://huggingface.co/datasets/Livinesh/handspeak-asl-dataset)

Download the dataset from Hugging Face and extract it into the repository root as `my_asl_data/` if you want to inspect the samples or run the training notebook. The dataset is not included in this Git repository.

## Train and evaluate the model

Start Jupyter from the project environment:

```bash
jupyter notebook Code/asl_personal_training_v3.ipynb
```

The notebook documents the data preparation, augmentation, cross-validation, model training, evaluation, and model export workflow. Training from scratch requires the dataset described above.

## Model files

The application expects these three files:

- `models/asl_personal_model_export.keras` — exported model used for inference
- `models/asl_personal_labels.npy` — class labels in model-output order
- `models/asl_personal_norm.npz` — feature normalisation parameters

The fold models are retained for training/evaluation reference and are not needed to launch the desktop application.

## Troubleshooting

- **Camera not detected:** close other applications using the webcam and check Windows camera permissions.
- **Model does not load:** confirm all three required model files are present and that the installed TensorFlow/Keras versions are compatible.
- **Dependency installation fails:** use a clean Python 3.10 virtual environment, upgrade pip, and install the requirements again.
- **Audio features fail:** check the system audio output and text-to-speech dependencies. Some audio backends require additional operating-system packages.

## Limitations

HandSpeak is a prototype trained to recognise a fixed vocabulary of 75 signs. It is not a general-purpose sign-language translator and does not interpret unrestricted signing, facial grammar, or full conversational context. Recognition accuracy reported in the evaluation file should not be interpreted as guaranteed real-world performance.

## Author

**Livineshram Ganeshram**  
BSc (Hons) Computer Science (Artificial Intelligence), Asia Pacific University  
Final Year Project, 2025–2026

## License

This project is released under the [MIT License](LICENSE).
