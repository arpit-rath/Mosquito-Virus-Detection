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
