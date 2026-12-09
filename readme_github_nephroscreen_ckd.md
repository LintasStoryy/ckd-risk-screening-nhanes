# NephroScreen CKD — Sistem Skrining Dini Risiko Penyakit Ginjal Kronis

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-F7931E.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

**NephroScreen CKD** adalah proyek *machine learning* dan aplikasi antarmuka web interaktif berbasis **Streamlit** untuk melakukan skrining awal risiko Penyakit Ginjal Kronis (*Chronic Kidney Disease* / CKD) menggunakan data survei kesehatan **NHANES 2021–2023**.

Proyek ini dirancang secara ketat dengan prinsip **anti-data leakage** agar model dapat memperkirakan risiko CKD hanya dari parameter klinis rutin, demografi, antropometri, tekanan darah, riwayat penyakit metabolik/merokok, serta kimia darah dasar—tanpa bergantung pada indikator diagnostik akhir seperti `eGFR` maupun `uACR`.

---

## Fitur Utama

* **Pipeline Anti-Data Leakage:** Mengecualikan seluruh indikator diagnostik langsung (`egfr`, `albumin_creatinine_ratio`, `serum_creatinine`, `urine_albumin`, `urine_creatinine`, dan `ckd_stage`) serta identitas responden dari fitur pelatihan.
* **Penyaringan Kohort Valid:** Menyaring entri dengan status `ckd_stage == 'Unknown'` sehingga menghasilkan **6.326 partisipan valid** (3.592 Non-CKD dan 2.734 terindikasi CKD).
* **Perbandingan Multi-Model:** Mengevaluasi tiga algoritma klasifikasi dalam satu *pipeline* terstandar:
  * **Random Forest (*Balanced*)** — Model Utama Terbaik (*Test Recall*: `0.7770`, *F1-Score*: `0.7398`, *ROC-AUC*: `0.8426`)
  * **XGBoost / Gradient Boosting** — (*Test Recall*: `0.7239`, *F1-Score*: `0.7213`, *ROC-AUC*: `0.8401`)
  * **Decision Tree (*Balanced*)** — (*Test Recall*: `0.7221`, *F1-Score*: `0.7124`, *ROC-AUC*: `0.8129`)
* **Aplikasi Web Interaktif (`NephroScreen`):** Dilengkapi fitur *Preset Profil Pasien* (Normal, Risiko Metabolik, Risiko Klinis Tinggi), pengatur ambang batas sensitivitas (*threshold slider* `0.25–0.75`), komparasi skor antar model, serta tab evaluasi metrik dan metodologi.

---

## Struktur Repositori

```text
nephroscreen-ckd/
├── .gitignore
├── README.md
├── requirements.txt
├── app_ckd_screening_pro.py            # Aplikasi web interaktif Streamlit
├── notebooks/
│   └── ckd_risk_screening_pipeline.ipynb # Notebook EDA, preprocessing, pelatihan & evaluasi
├── data/
│   └── raw/
│       └── .gitkeep                    # Letakkan CKD_NHANES_2021_2023.csv di sini
├── models/
│   └── .gitkeep                    # Artefak ckd_screening_model_bundle.joblib
├── outputs/
│   ├── ckd_model_evaluation.csv        # Ringkasan metrik evaluasi (CV & Test Set)
│   └── .gitkeep
└── docs/
    └── laporan_uas_ckd.pdf             # Laporan lengkap proyek
```

---

## Variabel Fitur Skrining (21 Fitur)

Model menggunakan **21 parameter skrining awal** yang terbagi ke dalam tiga kelompok:

1. **Demografi & Antropometri (8 Fitur):**
   * `age` (Usia), `gender` (Jenis kelamin), `ethnicity` (Kelompok etnis), `education_level` (Tingkat pendidikan), `poverty_income_ratio` (Rasio pendapatan keluarga), `weight_kg` (Berat badan), `height_cm` (Tinggi badan), dan `bmi` (Indeks Massa Tubuh).
2. **Tekanan Darah & Riwayat Klinis (7 Fitur):**
   * `bp_systolic` (Tekanan darah sistolik), `bp_diastolic` (Tekanan darah diastolik), `diabetes_diagnosed` (Riwayat diagnosis diabetes), `insulin_use` (Penggunaan insulin), `diabetes_pills` (Konsumsi obat diabetes oral), `ever_smoked` (Riwayat merokok $\ge 100$ batang), dan `current_smoker` (Status merokok saat ini).
3. **Kimia Darah Dasar (6 Fitur):**
   * `blood_urea_nitrogen` (BUN), `uric_acid` (Asam urat), `albumin_serum` (Albumin serum), `phosphorus` (Fosfor serum), `bicarbonate` (Bikarbonat serum), dan `calcium` (Kalsium serum).

---

## Ringkasan Performa Model (Test Set)

| Model Klasifikasi | Test Recall | Test Precision | Test F1-Score | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Decision Tree (Balanced)** | 0.7221 | 0.7028 | 0.7124 | 0.8129 |
| **Random Forest (Balanced)** | **0.7770** | 0.7060 | **0.7398** | **0.8426** |
| **XGBoost / Gradient Boosting** | 0.7239 | **0.7187** | 0.7213 | 0.8401 |

---

## Instalasi & Cara Menjalankan

### 1. Kloning Repositori
```bash
git clone https://github.com/<USERNAME_GITHUB>/nephroscreen-ckd.git
cd nephroscreen-ckd
```

### 2. Buat Virtual Environment & Instal Dependensi
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Jalankan Pipeline Pelatihan (Opsional jika artefak model belum ada)
Buka dan jalankan seluruh sel pada `notebooks/ckd_risk_screening_pipeline.ipynb` untuk menghasilkan file artefak model (`ckd_screening_model_bundle.joblib`) dan tabel evaluasi (`ckd_model_evaluation.csv`). Pastikan kedua file tersebut berada di direktori kerja utama atau sesuai dengan path pada `app_ckd_screening_pro.py`.

### 4. Jalankan Aplikasi Web Streamlit
```bash
streamlit run app_ckd_screening_pro.py
```
Aplikasi dapat diakses melalui peramban pada alamat `http://localhost:8501`.

---

## Disclaimer Medis

Aplikasi dan model pada repositori ini dikembangkan untuk tujuan **edukasi, penelitian, dan simulasi skrining awal** berdasarkan data survei populasi **NHANES 2021–2023**. Hasil estimasi risiko **bukan merupakan diagnosis medis resmi** dan tidak menggantikan konsultasi dokter maupun pemeriksaan laboratorium klinis (seperti tes kreatinin serum / eGFR dan uACR).