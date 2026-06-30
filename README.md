# Aplikasi Desktop — Prediksi Produktivitas Tebu (FIS & ANFIS)

Aplikasi desktop berbasis Python (Tkinter) untuk memprediksi
**Productivity (ton/ha)** tebu dari 5 variabel input:
Curah Hujan, Jumlah Batang, Tinggi Batang, Diameter Batang, Berat Batang.

Mendukung 2 metode:
1. **FIS (Sugeno-Clustering)** — rule & fuzzy set dibentuk sekali dari
   hasil clustering data (tidak ada proses "belajar").
2. **ANFIS (Adaptive Neuro-Fuzzy Inference System)** — fuzzy set
   (center & sigma tiap membership function) ikut di-training lewat
   *hybrid learning*: parameter konsekuensi dicari analitik (Least
   Squares), parameter premise diperbarui dengan gradient descent.

## 1. Instalasi
Pastikan Python 3.9+ sudah terpasang, lalu buat environment dengan nama folder yang Anda inginkan (misalnya: venv atau env)

```bash
python -m venv venv
```

Setelah proses pembuatan selesai, Anda perlu mengaktifkannya agar dependensi proyek terisolasi. Lalu jalankan perintah berikut:

```bash
venv\Scripts\activate
```

Dan jalankan perintah berikut untuk install dependencies

```bash
pip install -r requirements.txt
```

> **Catatan Linux**: jika muncul error `No module named tkinter`,
> install dulu: `sudo apt install python3-tk` (Ubuntu/Debian) atau
> paket setara di distro Anda. Di Windows & macOS, tkinter biasanya
> sudah otomatis ikut terpasang dengan Python.

## 2. Menjalankan Aplikasi

```bash
python app.py
```

## 3. Cara Pakai

### Tab 1 — Upload Data
- Klik **"Pilih File Excel (.xlsx)"**, pilih file data taksasi Anda.
- Aplikasi otomatis menebak pemetaan kolom (Curah Hujan, Jumlah Batang,
  dst.) berdasarkan nama kolom di file Anda — cek & sesuaikan dropdown
  bila perlu (misalnya jika nama kolom Anda berbeda).
- Klik **"Terapkan Pemetaan & Tampilkan Preview"** — data akan
  dibersihkan (baris kosong/non-numerik dibuang) dan ditampilkan di tabel.

### Tab 2 — Training
- Pilih metode: **FIS** atau **ANFIS**.
- Atur parameter:
  - FIS: jumlah rule (default 8).
  - ANFIS: jumlah membership function per input (2 atau 3), jumlah
    epoch, learning rate.
  - Proporsi data test (default 0.2 = 20%).
- Klik **"Latih Model"**. Log training & metrik evaluasi
  (RMSE, MAE, MAPE, R²) tampil di panel kiri, grafik aktual vs
  prediksi tampil di panel kanan.

### Tab 3 — Prediksi
- Isi 5 nilai input baru.
- Klik **"Prediksi Productivity (ton/ha)"** → hasil prediksi tampil.
- *Model harus sudah dilatih di Tab 2 sebelum bisa memprediksi.*

### Tab 4 — Diagram
- Lihat diagram arsitektur ANFIS (5 layer: Fuzzifikasi → Rule →
  Normalisasi → Konsekuensi → Output) maupun diagram FIS-Clustering,
  untuk dilampirkan di laporan/skripsi.

## 4. Struktur File

```
tebu_fis_app/
├── app.py                   # aplikasi desktop (Tkinter) - jalankan ini
├── anfis_core.py             # implementasi ANFIS dari nol (numpy)
├── sugeno_cluster_core.py     # implementasi Sugeno-FIS berbasis clustering
├── diagram.py                # penggambar diagram arsitektur (matplotlib)
├── requirements.txt
└── README.md
```

## 5. Catatan Metodologi (untuk laporan)

**FIS (Sugeno-Clustering):**
- Rule dibentuk dari hasil K-Means/FCM pada ruang 5 dimensi input.
- Firing strength = Gaussian membership terhadap centroid cluster.
- Konsekuensi tiap rule = fungsi linear, dicari dengan *Least Squares*.
- Fuzzy set **tidak** ikut diperbarui selama "training" — hanya
  konsekuensi yang dihitung. Cepat, tapi kurang adaptif.

**ANFIS:**
- Sama-sama Sugeno orde-1, tapi parameter premise (center & sigma
  Gaussian MF tiap input) ikut diperbarui lewat *gradient descent*
  berdasarkan error output, bergiliran dengan pencarian parameter
  konsekuensi via *Least Squares* (skema *hybrid learning*, sesuai
  Jang 1993). Lebih adaptif & pada data uji ini terbukti memberi
  akurasi yang lebih tinggi (R² mendekati 1).
