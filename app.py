import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

# Urutan harus sama dengan urutan kelas saat pelatihan
CLASS_NAMES = ["Apple Scab", "Black Rot", "Cedar Apple Rust", "Healthy"]
INFO = {
    "Apple Scab": "Kudis apel (jamur Venturia inaequalis): bercak gelap kehijauan pada daun.",
    "Black Rot": "Busuk hitam (jamur Botryosphaeria obtusa): bercak cokelat, sering melingkar.",
    "Cedar Apple Rust": "Karat apel (jamur Gymnosporangium juniperi-virginianae): bercak kuning-oranye.",
    "Healthy": "Daun terlihat sehat.",
}

st.set_page_config(page_title="Klasifikasi Penyakit Daun Apel", page_icon="🍎")


@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model.keras", compile=False)


st.title("🍎 Klasifikasi Penyakit Daun Apel")
st.markdown("**Disusun oleh:**  \nNaufal Dimas Raya (202310370311391)  \nRachel Amanda Fausta (202310370311386)")
st.write("Unggah foto **satu daun apel** (JPG/PNG). Model: MobileNetV2 (transfer learning).")

file = st.file_uploader("Pilih gambar daun", type=["jpg", "jpeg", "png"])

if file:
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    st.image(image, caption="Gambar yang diunggah", width=320)

    # Sama seperti di notebook; normalisasi piksel sudah ada di dalam model
    x = cv2.resize(np.array(image), (224, 224), interpolation=cv2.INTER_AREA)
    with st.spinner("Menganalisis..."):
        prob = load_model().predict(x[None].astype("float32"), verbose=0)[0]

    k = int(prob.argmax())
    st.subheader(f"Hasil: {CLASS_NAMES[k]} ({prob[k]:.1%})")
    st.info(INFO[CLASS_NAMES[k]])
    if prob[k] < 0.7:
        st.warning("Keyakinan model rendah. Coba foto yang lebih jelas dengan latar polos.")

    st.write("Probabilitas tiap kelas")
    for name, p in zip(CLASS_NAMES, prob):
        st.progress(float(p), text=f"{name}: {p:.1%}")

st.caption("Model dilatih pada dataset PlantVillage (latar seragam), jadi hasil pada foto "
           "lapangan bisa kurang akurat. Gambar selain daun apel tetap akan dimasukkan ke salah satu kelas.")
