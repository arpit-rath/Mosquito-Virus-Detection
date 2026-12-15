"""Dengue Mosquito Detector: identifies mosquito species from a wingbeat recording.

Run locally:   streamlit run app.py
"""
import io
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st
from scipy.signal import resample_poly
from math import gcd

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
SAMPLE_DIR = ROOT / "samples"
MAX_WINDOWS = 240          # longest recording analysed: about 75 s at 8 kHz

st.set_page_config(page_title="Dengue Mosquito Detector", page_icon="🦟", layout="centered")


# ---------------------------------------------------------------- loading
@st.cache_data
def load_settings():
    info = json.loads((MODEL_DIR / "class_info.json").read_text())
    config = json.loads((MODEL_DIR / "app_config.json").read_text())
    return info, config


@st.cache_resource(show_spinner="Loading the model…")
def load_model(path):
    import keras
    model = keras.saving.load_model(path)
    spectrogram = keras.Model(model.inputs, model.get_layer("mel_spectrogram").output)
    return model, spectrogram


info, config = load_settings()
SPECIES = info["species"]
DETAILS = info["details"]
SR, N = info["sample_rate"], info["n_samples"]
AEDES = np.array([DETAILS[s]["dengue_vector"] for s in SPECIES])
model, spectrogram_model = load_model(str(ROOT / config["model_file"]))


# ---------------------------------------------------------------- audio helpers
def read_audio(data: bytes):
    """Any wav/flac/ogg -> mono float32 at 8 kHz."""
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
    return x, sr


def windows(x):
    """Cut a recording into 0.625 s windows (50% overlap). Short clips are zero-padded."""
    if len(x) <= N:
        return np.pad(x, (0, N - len(x)))[None, :]
    starts = range(0, len(x) - N + 1, N // 2)
    w = np.stack([x[s:s + N] for s in starts])
    return w[:MAX_WINDOWS]


def predict(x):
    w = windows(x)
    p = np.asarray(model.predict(w, verbose=0, batch_size=64))
    return p.mean(axis=0), len(w)


def spectrogram_figure(x):
    w = windows(x)
    loudest = w[np.argmax((w ** 2).mean(axis=1))]
    S = np.asarray(spectrogram_model.predict(loudest[None, :], verbose=0))[0]
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.imshow(S, origin="lower", aspect="auto", cmap="Blues", extent=[0, N / SR * 1000, 0, S.shape[0]])
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("mel band (low → high)")
    ax.set_title("What the model hears (loudest 0.625 s)", loc="left", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("About")
    st.write(
        "A **recurrent neural network** (stacked bidirectional LSTM) trained from scratch on "
        "279,566 mosquito wingbeat recordings (WINGBEATS dataset) to tell 6 species apart, "
        "including both dengue vectors, *Aedes aegypti* and *Aedes albopictus*."
    )
    m = config["test_metrics"]
    st.subheader("Test-set performance")
    c1, c2 = st.columns(2)
    c1.metric("Species accuracy", f"{m['species accuracy %']:.1f}%")
    c2.metric("Genus accuracy", f"{m['genus accuracy %']:.1f}%")
    c1.metric("Dengue mosquitoes caught", f"{m['dengue-vector recall %']:.1f}%")
    c2.metric("Dengue alerts correct", f"{m['dengue-vector precision %']:.1f}%")
    st.caption(
        "Test clips come from recording sessions never used in training. "
        "The recordings were made with an optical wingbeat sensor; ordinary microphone "
        "recordings sound different, so results on them are less reliable."
    )

# ---------------------------------------------------------------- main page
st.title("🦟 Dengue Mosquito Detector")
st.write("Identify a mosquito's species from the sound of its wingbeats, and whether it can spread **dengue**.")

source = st.radio("Audio source", ["Try a sample clip", "Upload a recording"], horizontal=True)
audio_bytes, label = None, None
if source == "Try a sample clip":
    samples = sorted(SAMPLE_DIR.glob("*.wav"))
    names = {f.stem.replace("_", " ").replace("Ae ", "Ae. ").replace("An ", "An. ").replace("C ", "C. "): f for f in samples}
    choice = st.selectbox("Sample clip (true species shown; the model doesn't see the name)", list(names))
    if choice:
        audio_bytes, label = names[choice].read_bytes(), choice
else:
    up = st.file_uploader("Upload a .wav, .flac or .ogg recording of a mosquito in flight", type=["wav", "flac", "ogg"])
    if up is not None:
        audio_bytes, label = up.getvalue(), up.name

if audio_bytes is None:
    st.info("Choose a sample clip or upload a recording to begin.")
    st.stop()

try:
    x, original_sr = read_audio(audio_bytes)
except Exception as e:
    st.error(f"Could not read this audio file ({e}). Please upload a .wav, .flac or .ogg file.")
    st.stop()

if len(x) < N // 4 or np.sqrt(np.mean(x ** 2)) < 1e-6:
    st.error("This recording is too short or silent to analyse.")
    st.stop()

st.audio(audio_bytes)
st.caption(f"{label} · {len(x) / SR:.2f} s · original sample rate {original_sr:,} Hz")

if not st.button("🔍 Identify mosquito", type="primary"):
    st.stop()

with st.spinner("Listening to the wingbeats…"):
    p, n_windows = predict(x)

best = int(p.argmax())
species = SPECIES[best]
d = DETAILS[species]
p_aedes = float(p[AEDES].sum())
confidence = float(p.max())

# Dengue verdict
st.divider()
alert = p_aedes >= config["dengue_threshold"]
if alert and AEDES[best]:
    st.error(f"### 🔴 Dengue vector detected\nThis sounds like an ***Aedes*** mosquito "
             f"(probability {100 * p_aedes:.0f}%), the genus that spreads dengue.")
elif alert:
    st.warning(f"### 🟠 Possible dengue vector\nMost likely *{species}*, but there is a "
               f"{100 * p_aedes:.0f}% chance it is an *Aedes* mosquito. The alert is deliberately cautious, "
               "so treat this as a possible dengue mosquito.")
else:
    st.success(f"### 🟢 Not a dengue vector\nProbability of *Aedes*: {100 * p_aedes:.0f}%.")

if confidence < config["uncertain_below"]:
    st.warning("⚠️ **Uncertain result.** The model is not confident about the exact species "
               "(the recording may be noisy, or not a mosquito). Treat the species below as a best guess.")

# Species result
c1, c2 = st.columns([3, 2])
with c1:
    st.subheader(f"*{species}*")
    st.write(f"{d['common_name']} · genus *{d['genus']}*")
    st.write("**Can spread:** " + ", ".join(d["diseases"]))
    st.write(f"**Habits:** {d['habits']}")
with c2:
    st.metric("Confidence", f"{100 * confidence:.1f}%")
    if n_windows > 1:
        st.caption(f"Averaged over {n_windows} overlapping 0.625 s windows")

st.markdown("**All species**")
for i in np.argsort(-p):
    st.progress(float(p[i]), text=f"*{SPECIES[i]}*: {100 * p[i]:.1f}%")

if alert:
    with st.expander("🛡️ How to protect against dengue", expanded=True):
        for tip in info["dengue_prevention"]:
            st.write("• " + tip)

with st.expander("🔬 How it works"):
    st.pyplot(spectrogram_figure(x))
    st.write(
        "The recording is cut into 0.625 s windows. For each window the model normalises the volume, "
        "converts the sound into a mel spectrogram (79 time steps × 64 frequency bands) and reads it "
        "step by step with two bidirectional LSTM layers. The species probabilities of all windows are "
        "averaged. The dengue verdict adds the probabilities of the two *Aedes* species and compares "
        f"them with a threshold of {config['dengue_threshold']:.2f}, chosen to catch as many dengue "
        "mosquitoes as possible while keeping at least 90% of alerts correct."
    )

st.caption("Educational project. Not a substitute for expert mosquito identification or medical advice.")
