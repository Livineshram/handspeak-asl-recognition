# HandSpeak ASL Recognition

HandSpeak is a real-time American Sign Language (ASL) recognition desktop application. It uses webcam video, MediaPipe Holistic keypoints, and a trained TensorFlow/Keras LSTM model to recognise ASL signs and build them into text output with optional text-to-speech.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=flat-square&logo=tensorflow)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-green?style=flat-square)
![Signs](https://img.shields.io/badge/Signs-75-purple?style=flat-square)

## Features

- Real-time ASL sign recognition through webcam input
- PyQt5 desktop interface
- MediaPipe Holistic landmark extraction
- Trained TensorFlow/Keras model included for testing
- Sentence building, grammar correction, transcript export, and text-to-speech
- Reference sign videos for supported vocabulary
- Data collection tool for recording additional sign samples
- Training notebook and evaluation reports

## Demo Assets

| Class Balance | Training Curves | Confusion Matrix |
|---|---|---|
| ![Class balance](images/eda_02_class_balance_heatmap.png) | ![Training](images/asl_training_1779220826.png) | ![Confusion matrix](images/asl_personal_confusion_matrix.png) |

## Project Structure

```text
.
|-- Assets/sign_videos/              # Reference videos for supported signs
|-- Code/
|   |-- application.py               # Main desktop application
|   |-- collect.py                   # Webcam data collection tool
|   `-- asl_personal_training_v3.ipynb
|-- images/                          # EDA and training visualisations
|-- models/                          # Trained model and model metadata
|-- reports/                         # Evaluation outputs
|-- settings/                        # Default app settings
|-- requirements.txt
`-- README.md
```

## Requirements

- Python 3.10 or newer
- Webcam
- Windows recommended. macOS/Linux may need small camera or audio dependency adjustments.

## Quick Start

Clone the repository:

```bash
git clone https://github.com/Livineshram/handspeak-asl-recognition.git
cd handspeak-asl-recognition
```

Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python Code/application.py
```

## Collect New Sign Data

To record your own sign samples:

```bash
python Code/collect.py
```

The collector saves new recordings into `my_asl_data/`. That folder is ignored by Git because raw training data can become large.

## Dataset

The raw training dataset is hosted separately on Hugging Face:

https://huggingface.co/datasets/Livinesh/handspeak-asl-dataset

Download the dataset archive from Hugging Face and extract it into the project root as `my_asl_data/` if you want to inspect the training samples or retrain the model.

## Train the Model

Open the notebook below in Jupyter:

```bash
jupyter notebook Code/asl_personal_training_v3.ipynb
```

The notebook includes data loading, augmentation, model training, cross-validation, evaluation, and export steps.

## Included Model Files

The repository includes the model files needed for testing:

- `models/asl_personal_model_export.keras`
- `models/asl_personal_labels.npy`
- `models/asl_personal_norm.npz`

The fold models are also included for reference and evaluation.

## Notes for Testers

- Allow camera access when the app starts.
- If TensorFlow, MediaPipe, or PyQt5 installation fails, use Python 3.10 and upgrade `pip`.
- If the model fails to load, the app can still open in camera/demo mode, but recognition accuracy depends on the model files being present.

## Author

Livineshram Ganeshram  
TP066145 | APU BSc (Hons) Computer Science (Artificial Intelligence)  
Final Year Project 2025/2026

## License

See [LICENSE](LICENSE).
