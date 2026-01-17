# Face Emotion Recognition (Klasifikasi Emosi Wajah)

Proyek ini adalah submission untuk kelas Machine Learning Pengembangan. Tujuannya adalah membangun model jaringan saraf tiruan (CNN) untuk mengklasifikasikan emosi wajah manusia ke dalam 5 kelas: *Angry, Fear, Happy, Sad,* dan *Surprise*.

## Ringkasan Proyek
- **Dataset**: Human Face Emotions (Minimal 1000 gambar per kelas).
- **Arsitektur**: Transfer Learning menggunakan **DenseNet121**.
- **Akurasi**: Mencapai **>90%** pada Validation Set dan Test Set.
- **Format Output**: SavedModel (Server), TFLite (Mobile), dan TFJS (Web).

## Arsitektur Model
Model dibangun menggunakan TensorFlow/Keras dengan strategi Transfer Learning:

1.  **Pre-trained Base**: DenseNet121 (Weights: ImageNet).
    - Layer awal dibekukan (*frozen*) untuk mempertahankan fitur ekstraksi dasar.
    - Layer akhir di-*unfreeze* untuk *fine-tuning*.
2.  **Custom Top Layers (Head)**:
    - **Conv2D Layer**: Menambahkan layer konvolusi eksplisit (64 filters) untuk ekstraksi fitur lanjutan.
    - **MaxPooling2D**: Untuk mereduksi dimensi spasial fitur.
    - **GlobalAveragePooling2D**: Mengubah fitur map menjadi vektor tunggal.
    - **BatchNormalization & Dropout**: Mencegah *overfitting*.
    - **Dense Layer (Output)**: 5 Neuron dengan aktivasi *Softmax*.

## Struktur File Submission
Berikut adalah penjelasan mengenai file yang disertakan dalam submission ini:

- **notebook.ipynb**: 
  Source code lengkap mulai dari preprocessing, augmentasi data, pembangunan model, training, hingga konversi model.

- **saved_model/**: 
  Folder berisi model dalam format standar TensorFlow (`saved_model.pb` dan folder `variables/`). Format ini digunakan untuk deployment di server atau cloud (TensorFlow Serving).

- **tflite/**:
  - `model.tflite`: Model versi ringan yang telah dioptimalkan untuk perangkat mobile (Android/iOS).
  - `label.txt`: File teks berisi daftar label kelas (*Angry, Fear, Happy, Sad, Surprise*) sesuai urutan indeks model.

- **tfjs_model/**:
  Folder berisi `model.json` dan file shard biner (`.bin`). Format ini siap digunakan untuk inferensi langsung di browser menggunakan TensorFlow.js.

## Cara Menggunakan
### Prasyarat
Instal library yang dibutuhkan menggunakan pip:
```bash
pip install -r requirements.txt