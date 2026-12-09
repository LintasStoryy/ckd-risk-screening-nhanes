# NephroScreen CKD — Sistem Skrining Risiko Penyakit Ginjal Kronis (CKD)

**NephroScreen CKD** adalah proyek *machine learning* dan aplikasi antarmuka web berbasis **Streamlit** untuk melakukan skrining awal risiko Penyakit Ginjal Kronis (*Chronic Kidney Disease* / CKD) menggunakan dataset **NHANES 2021–2023**.

Proyek ini dirancang dengan prinsip **anti-data leakage** agar model dapat memperkirakan risiko CKD secara realistis hanya dari parameter demografi, antropometri, tekanan darah, riwayat klinis/gaya hidup, serta kimia darah dasar—tanpa bergantung pada indikator diagnostik akhir seperti `eGFR` maupun `uACR`.

---

## Fitur Utama

* **Pipeline Anti-Data Leakage:** Mengecualikan variabel target langsung dan penanda diagnostik klinis akhir (`egfr`, `albumin_creatinine_ratio`, `serum_creatinine`, `urine_albumin`, `urine_creatinine`, dan `ckd_stage`) dari fitur pelatihan.
* **Perbandingan Multi-Model:** Mengevaluasi tiga algoritma klasifikasi dalam satu *pipeline* terstandar:
  * **Random Forest** (*Model Utama yang Direkomendasikan*)
  * **XGBoost / Gradient Boosting**
  * **Decision Tree**
* **Penanganan Ketidakseimbangan Kelas & Kalibrasi Sensitivitas:** Menggunakan pembobotan kelas seimbang serta *slider* ambang batas (*threshold*) interaktif (`0.25 – 0.75`) untuk mengoptimalkan *Recall* pada skenario skrining medis.
* **Antarmuka Web Interaktif & Responsif:** Dilengkapi fitur **Preset Profil Pasien** (*Normal*, *Risiko Metabolik*, dan *Risiko Tinggi*) untuk simulasi cepat, ringkasan metrik validasi, dan panduan metodologi.

---

## Struktur Direktori Proyek

```text
├── ckd_risk_screening_pipeline.ipynb   # Notebook EDA, preprocessing, pelatihan & evaluasi model
├── ckd_screening_model_bundle.joblib   # Artefak bundel pipeline model terlatih & daftar fitur
├── ckd_model_evaluation.csv            # Tabel ringkasan metrik evaluasi (CV & Test Set)
├── app_ckd_screening_pro.py            # Aplikasi web interaktif Streamlit (UI Editorial)
└── README.md                           # Dokumentasi proyek
```

---

## Fitur Input Skrining (21 Variabel)

Model menggunakan **21 parameter klinis dan laboratorium dasar** yang terbagi ke dalam tiga kelompok:

1. **Demografi & Antropometri (8 Fitur):**
   * Usia (`age`), Jenis Kelamin (`gender`), Kelompok Etnis (`ethnicity`), Tingkat Pendidikan (`education_level`), Rasio Pendapatan Keluarga (`poverty_income_ratio`), Berat Badan (`weight_kg`), Tinggi Badan (`height_cm`), dan Indeks Massa Tubuh (`bmi`).
2. **Tekanan Darah & Riwayat Klinis (7 Fitur):**
   * Tekanan Darah Sistolik (`bp_systolic`), Tekanan Darah Diastolik (`bp_diastolic`), Riwayat Diagnosis Diabetes (`diabetes_diagnosed`), Penggunaan Insulin (`insulin_use`), Konsumsi Obat Diabetes Oral (`diabetes_pills`), Riwayat Merokok $\ge 100$ Batang (`ever_smoked`), dan Status Merokok Saat Ini (`current_smoker`).
3. **Kimia Darah Dasar (6 Fitur):**
   * *Blood Urea Nitrogen* (`blood_urea_nitrogen`), Asam Urat (`uric_acid`), Albumin Serum (`albumin_serum`), Fosfor Serum (`phosphorus`), Bikarbonat Serum (`bicarbonate`), dan Kalsium Serum (`calcium`).

---

## Metodologi Pemodelan

1. **Penyaringan Kohort Valid:** Menghapus entri dengan status `ckd_stage == 'Unknown'` sehingga diperoleh **6.326 partisipan** dengan status klinis yang valid.
2. **Preprocessing Terisolasi (`scikit-learn Pipeline`):**
   * Imputasi nilai hilang menggunakan *median* untuk fitur numerik dan *modus* untuk fitur kategorikal.
   * Penskalaan fitur numerik menggunakan `RobustScaler` serta pengodean `OneHotEncoder` pada variabel kategorikal yang dipelajari hanya pada *training set*.
3. **Evaluasi Skrining:** Fokus utama evaluasi ditekankan pada metrik **Recall** (meminimalkan kasus berisiko yang terlewat / *false negative*), **F1-Score**, dan **ROC-AUC**.

---

## Cara Menjalankan Aplikasi

### 1. Persiapan Lingkungan & Dependensi
Pastikan Python (disarankan versi 3.9 ke atas) sudah terpasang, kemudian instal pustaka yang diperlukan:

```bash
pip install streamlit pandas numpy scikit-learn xgboost joblib matplotlib
```

### 2. Pastikan Artefak Model Tersedia
Pastikan file `ckd_screening_model_bundle.joblib` dan `ckd_model_evaluation.csv` sudah dihasilkan dari notebook `ckd_risk_screening_pipeline.ipynb` dan berada di direktori yang sama dengan file aplikasi.

### 3. Jalankan Dashboard Streamlit
Buka terminal pada direktori proyek, lalu jalankan perintah:

```bash
streamlit run app_ckd_screening_pro.py
```

Aplikasi akan otomatis terbuka di peramban pada alamat `http://localhost:8501`.

---

## Disclaimer Medis

Aplikasi dan model ini dikembangkan untuk tujuan **edukasi, penelitian, dan simulasi skrining awal** berdasarkan data survei populasi **NHANES 2021–2023**. Hasil estimasi risiko **bukan merupakan diagnosis medis resmi** dan tidak menggantikan konsultasi dokter maupun pemeriksaan laboratorium klinis (seperti tes kreatinin serum / eGFR dan uACR).