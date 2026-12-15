# Mosquito-Virus-Detection

Detecting **dengue-carrying mosquitoes from the sound of their wingbeats**, using a recurrent neural network (stacked bidirectional LSTM) trained from scratch.

Dengue is spread by two *Aedes* species. Each mosquito species beats its wings at its own characteristic rate and harmonic pattern, so a short wingbeat recording is enough to tell species apart. This project classifies a recording into one of six species and flags whether it is a **dengue vector**.

| Genus | Species | Diseases it can spread |
|---|---|---|
| *Aedes* | *Ae. aegypti* | **Dengue**, Zika, chikungunya, yellow fever |
| *Aedes* | *Ae. albopictus* | **Dengue**, chikungunya, Zika |
| *Anopheles* | *An. arabiensis* | Malaria |
| *Anopheles* | *An. gambiae* | Malaria |
| *Culex* | *C. pipiens* | West Nile virus |
| *Culex* | *C. quinquefasciatus* | Lymphatic filariasis, West Nile virus |

## Dataset

[WINGBEATS](https://www.kaggle.com/datasets/potamitis/wingbeats) (Kaggle, `potamitis/wingbeats`): 279,566 wingbeat recordings of the six species above, recorded with an optical wingbeat sensor. Each clip is mono, 8 kHz, 0.625 s (5,000 samples).

The dataset (about 4 GB) is **not stored in this repository**. Download it as described below.

## Project structure

```
├── notebooks/
│   ├── 01_data_prep.ipynb     # zip -> one waveform array, session-based train/val/test split
│   ├── 02_eda.ipynb           # exploratory data analysis
│   ├── 03_train.ipynb         # BiLSTM training + comparison models
│   └── 04_evaluate.ipynb      # test-set evaluation
├── app.py                     # Streamlit web app
├── models/                    # trained model and settings used by the app
├── reports/                   # figures and result tables
├── samples/                   # demo clips from the test split
├── data/                      # not tracked: raw zip and processed arrays
└── requirements.txt
```

## Setup

Developed on Windows 11 with WSL2 (Ubuntu 24.04) and an NVIDIA RTX 4050 laptop GPU. TensorFlow 2.11+ supports the GPU on Windows only through WSL2.

```bash
# inside Ubuntu (WSL2)
python3 -m venv ~/venvs/wingbeat
source ~/venvs/wingbeat/bin/activate
pip install --upgrade pip
pip install "tensorflow[and-cuda]==2.22.0" -r requirements.txt
pip install jupyter ipykernel pandas scikit-learn seaborn kaggle
python3 -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

Download the dataset (needs a Kaggle API token saved in `~/.kaggle/access_token`):

```bash
kaggle datasets download potamitis/wingbeats -p data/raw
```

Then run the notebooks in order, `01` to `04`.

## Results

All numbers are on the **held-out test set**: 42,114 clips from recording sessions never seen during training or validation.

| Model | Parameters | Species accuracy | Balanced accuracy | Genus accuracy | Dengue-vector recall | Dengue-vector precision |
|---|---|---|---|---|---|---|
| **Stacked BiLSTM (final)** | 370,630 | **88.8%** | **87.4%** | **93.5%** | 89.2% | 95.3% |
| Single LSTM | 107,462 | 87.4% | 86.6% | 92.5% | 87.5% | 94.5% |
| BiLSTM without augmentation | 370,630 | 87.4% | 85.6% | 92.3% | 88.6% | 93.6% |
| SimpleRNN | 12,806 | 63.9% | 62.3% | 69.8% | 39.7% | 72.7% |

Dengue-vector columns use a probability threshold of 0.5. The app uses a threshold of **0.12**, chosen on the validation set to catch as many dengue mosquitoes as possible while keeping at least 90% of alerts correct. On the test set it **catches 95.0% of dengue mosquitoes, with 89.9% of alerts correct**.

Per species (final model):

| Species | Precision | Recall | F1 |
|---|---|---|---|
| *Ae. aegypti* | 93.6% | 85.1% | 89.2% |
| *Ae. albopictus* | 80.0% | 85.3% | 82.6% |
| *An. arabiensis* | 63.8% | 78.2% | 70.3% |
| *An. gambiae* | 89.7% | 87.4% | 88.5% |
| *C. pipiens* | 86.6% | 92.4% | 89.4% |
| *C. quinquefasciatus* | 94.4% | 96.1% | 95.2% |

Most errors are between sibling species of the same genus, mainly *An. arabiensis* vs *An. gambiae*. Confusing the two *Aedes* species does not affect the dengue verdict, because both are dengue vectors.

![Species confusion matrix](reports/08_confusion_species.png)

## Run the app

```bash
source ~/venvs/wingbeat/bin/activate
streamlit run app.py
```

Then open http://localhost:8501. Try one of the demo clips, or upload a `.wav`, `.flac` or `.ogg` recording of a mosquito in flight. Any sample rate works, and long recordings are analysed in overlapping 0.625 s windows whose predictions are averaged.

The app shows:

- a dengue verdict: 🔴 detected, 🟠 possible, or 🟢 not a dengue vector
- a warning when the model is not confident
- the probability of every species, with the diseases each spreads and its habits
- dengue prevention tips and the spectrogram the model analysed

The model was trained on optical-sensor recordings. Ordinary microphone recordings sound different, so results on them are less reliable.

*Educational project. Not a substitute for expert mosquito identification or medical advice.*
