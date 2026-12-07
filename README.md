# 📝 OMR-v1 — Optical Mark Recognition (LJK Scanner)

> 🚀 **Status Proyek:** Pengembangan aktif versi terbaru dilanjutkan di repositori **[`omr-v2`](https://github.com)**. Repositori `omr-v1` ini dipertahankan sebagai arsip versi stabil awal.

Sistem pemindai dan koreksi otomatis Lembar Jawaban Komputer (LJK) berbasis Computer Vision dan Deep Learning. Dibangun menggunakan **FastAPI**, **OpenCV**, dan **PyTorch (MobileNetV3-Small)** untuk deteksi tanda silang/arsiran secara akurat, lengkap dengan fitur verifikasi manual (*Human-in-the-Loop*) dan pengumpulan dataset otomatis (*Active Learning*).

---

## ✨ Fitur Utama

* **Auto-Alignment (ORB + Homography):** Menyelaraskan posisi foto LJK siswa secara otomatis terhadap gambar *Master Kunci* meskipun sudut pengambilan gambar miring atau bergeser.
* **Klasifikasi Berbasis Deep Learning:** Menggunakan arsitektur **MobileNetV3-Small** (`PyTorch`) untuk membedakan kotak kosong (`0_kosong`) dan kotak terisi (`1_silang`) dengan dukungan akselerasi CPU, CUDA, maupun Apple Silicon (MPS).
* **Human-in-the-Loop ("Tanya Aku"):** Jawaban dengan tingkat keyakinan ragu-ragu (probabilitas `0.30` – `0.75`) otomatis ditandai untuk dikonfirmasi secara manual oleh pengguna.
* **Active Learning Dataset Collector:** Setiap hasil pemindaian dan koreksi manual otomatis menyimpan potongan gambar (*crop*) ke folder `data/dataset/` untuk kebutuhan *re-training* model agar semakin pintar.
* **Rekap Nilai Otomatis:** Menghasilkan gambar *overlay* visual hasil koreksi dan merekap seluruh nilai siswa ke dalam file Excel (`output/rekap_nilai.xlsx`).

---

## 🛠️ Tech Stack

* **Backend:** Python 3.9+, FastAPI, Uvicorn
* **Computer Vision:** OpenCV (`cv2`), NumPy, Pillow
* **Deep Learning:** PyTorch, Torchvision (`MobileNetV3-Small`)
* **Data & Export:** Pandas, OpenPyXL

---

## 📂 Struktur Direktori

```text
omr-v1/
├── app.py                  # Aplikasi utama FastAPI & pipeline OMR
├── requirements.txt        # Daftar dependensi Python
├── README.md               # Dokumentasi proyek
├── .gitignore              # Konfigurasi file yang diabaikan Git
├── models/
│   └── mobilenet_ljk.pth   # File weights model PyTorch (disiapkan lokal)
├── static/                 # Aset antarmuka web (HTML/CSS/JS)
├── data/
│   ├── master/             # Menyimpan master_kunci.jpg, master_key.json, & roi_config.json
│   ├── dataset/            # Dataset crop otomatis (0_kosong & 1_silang)
│   └── raw_data/           # Arsip foto mentah hasil upload
└── output/
    ├── overlays/           # Hasil visualisasi gambar LJK yang sudah dikoreksi
    └── rekap_nilai.xlsx    # File rekapitulasi nilai siswa
```

---

## 🚀 Cara Instalasi & Menjalankan Lokal

### 1. Clone Repositori
```bash
git clone https://github.com
cd omr-v1
```

### 2. Buat & Aktifkan Virtual Environment
```bash
# Linux / macOS
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependensi
```bash
pip install -r requirements.txt
```

### 4. Siapkan Model Weights
Pastikan file model hasil *training* kamu sudah ditempatkan di direktori berikut sebelum menjalankan server:
```text
models/mobilenet_ljk.pth
```

### 5. Jalankan Server FastAPI
```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```
*(Catatan: Jika menggunakan akses kamera dari perangkat lain di jaringan lokal, jalankan dengan flag `--ssl-keyfile` dan `--ssl-certfile` agar berjalan via HTTPS).*

Buka browser dan akses: **`http://localhost:8000`**

---

## ⚙️ Konfigurasi Threshold (Opsional)

Kamu dapat menyesuaikan sensitivitas deteksi langsung di dalam file `app.py`:

* `CONF_LOW = 0.30` — Probabilitas di bawah nilai ini dianggap **Kosong**.
* `CONF_HIGH = 0.75` — Probabilitas di atas atau sama dengan nilai ini dianggap **Terisi/Silang**.
* *Nilai di antara `0.30` – `0.75` akan masuk ke antrean verifikasi manual.*
* `MIN_HOMOGRAPHY_INLIERS = 15` — Batas minimal titik kecocokan fitur ORB agar foto LJK dianggap valid.

---

## 🔄 Pengembangan Selanjutnya (`omr-v2`)

Arsitektur dan fitur-fitur baru dari proyek ini sedang dikembangkan lebih lanjut di **[`omr-v2`](https://github.com/KamingLo/omr-v2)**.
