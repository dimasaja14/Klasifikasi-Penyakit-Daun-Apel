# Klasifikasi Penyakit Daun Apel

Klasifikasi penyakit daun apel menggunakan Convolutional Neural Network dengan Transfer Learning. Aplikasi web ini memakai model **MobileNetV2**.

Final Project Mata Kuliah Machine Learning, Informatika, Universitas Muhammadiyah Malang.

## Anggota Kelompok

| Nama | NIM |
|---|---|
| Naufal Dimas Raya | 202310370311391 |
| Rachel Amanda Fausta | 202310370311386 |

**Dosen pembimbing:** Agus Eko Minarno

## Kelas yang Dikenali

Apple Scab, Black Rot, Cedar Apple Rust, dan Healthy.

## Dataset

[PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) (subset apel, citra berwarna), total 3.171 citra: 1.645 healthy, 630 apple scab, 621 black rot, 275 cedar apple rust. Pembagian terstratifikasi 70:15:15 (latih, validasi, uji).

## Model yang Dipakai Aplikasi

MobileNetV2 (bobot awal ImageNet), dilatih dua tahap (head, lalu fine-tuning blok akhir) dengan augmentasi dan class weight.

| Metrik (476 citra uji) | Nilai |
|---|---|
| Akurasi | 98,95% |
| F1-score makro | 98,84% |

Penelitian lengkapnya juga membandingkan CNN dasar, MobileNetV2, dan ResNet50 pada tiga skenario.

## Menjalankan di Komputer Sendiri

Gunakan Python 3.12.

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

## Struktur File

- `app.py`: aplikasi Streamlit
- `model.keras`: model terlatih
- `requirements.txt`: daftar library

## Keterbatasan

Model dilatih pada foto dengan latar seragam, sehingga hasil pada foto lapangan bisa kurang akurat. Gambar selain daun apel tetap akan dimasukkan ke salah satu dari empat kelas.
