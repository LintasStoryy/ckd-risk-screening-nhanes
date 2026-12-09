import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer

# ---------------------------------------------------------
# 1. Konfigurasi Halaman & Desain Editorial Terpadu
# ---------------------------------------------------------
st.set_page_config(
    page_title="NephroScreen CKD — Sistem Skrining Risiko Ginjal Kronis",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --sage-bg: #eef2ee;
        --sage-band: #96aa9b;
        --sage-dark: #2f4538;
        --cream-surface: #f7f4ed;
        --paper-white: #fdfcf9;
        --terracotta: #df744a;
        --terracotta-hover: #c96138;
        --ink-primary: #1c231e;
        --ink-secondary: #4a554d;
        --ink-muted: #6e7971;
        --line-soft: rgba(28, 35, 30, 0.09);
        --radius-xl: 26px;
        --radius-lg: 18px;
        --radius-md: 12px;
        --shadow-card: 0 8px 24px rgba(28, 35, 30, 0.045);
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--ink-primary);
    }

    .stApp {
        background-color: var(--sage-bg);
    }

    .block-container {
        max-width: 1140px;
        padding-top: 1.15rem;
        padding-bottom: 3rem;
    }

    #MainMenu, footer, header[data-testid="stHeader"] {
        visibility: hidden;
        height: 0px;
    }

    /* Top Header Bar */
    .top-bar {
        background: var(--paper-white);
        border: 1px solid var(--line-soft);
        border-radius: 999px;
        padding: 0.65rem 1.35rem;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.85rem;
        margin-bottom: 1.25rem;
        box-shadow: var(--shadow-card);
    }

    .brand-group {
        display: flex;
        align-items: center;
        gap: 0.7rem;
    }

    .brand-circle {
        width: 36px;
        height: 36px;
        border-radius: 50%;
        background: var(--sage-band);
        color: #ffffff;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 0.95rem;
    }

    .brand-title {
        font-family: 'Playfair Display', Georgia, serif;
        font-weight: 700;
        font-size: 1.02rem;
        color: var(--ink-primary);
        line-height: 1.15;
    }

    .brand-sub {
        font-size: 0.72rem;
        color: var(--ink-muted);
    }

    .chip-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.45rem;
    }

    .chip-soft {
        background: var(--cream-surface);
        color: var(--ink-secondary);
        border: 1px solid var(--line-soft);
        border-radius: 999px;
        padding: 0.25rem 0.72rem;
        font-size: 0.74rem;
        font-weight: 600;
    }

    .chip-accent {
        background: var(--terracotta);
        color: #ffffff;
        border-radius: 999px;
        padding: 0.32rem 0.9rem;
        font-size: 0.75rem;
        font-weight: 700;
    }

    /* Hero Section */
    .hero-box {
        background: var(--paper-white);
        border: 1px solid var(--line-soft);
        border-radius: var(--radius-xl);
        padding: 1.85rem 2rem;
        box-shadow: var(--shadow-card);
        height: 100%;
    }

    .hero-heading {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: clamp(1.65rem, 2.7vw, 2.25rem);
        font-weight: 800;
        line-height: 1.16;
        letter-spacing: -0.015em;
        color: #161c18 !important;
        margin: 0 0 0.85rem 0;
    }

    .hero-box p, .hero-box .hero-desc {
        color: #2f3a33 !important;
    }

    .hero-desc {
        font-size: 0.93rem;
        line-height: 1.6;
        color: var(--ink-secondary);
        margin: 0 0 1.15rem 0;
    }

    .hero-visual {
        background: linear-gradient(155deg, #9db0a1 0%, #7d9382 100%);
        border: 1px solid rgba(28, 35, 30, 0.14);
        border-radius: var(--radius-xl);
        padding: 1.45rem 1.5rem;
        height: 100%;
        min-height: 285px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-shadow: var(--shadow-card);
    }

    .visual-pill {
        align-self: flex-end;
        background: var(--paper-white);
        color: var(--sage-dark);
        border-radius: 999px;
        padding: 0.3rem 0.8rem;
        font-size: 0.74rem;
        font-weight: 700;
    }

    .visual-caption {
        background: #fdfcf9;
        border: 1px solid rgba(28, 35, 30, 0.12);
        border-radius: var(--radius-md);
        padding: 1.05rem 1.2rem;
        box-shadow: 0 4px 12px rgba(28, 35, 30, 0.08);
    }

    /* 4 Feature Highlights */
    .highlight-item {
        text-align: center;
        padding: 0.35rem 0.4rem;
    }

    .highlight-icon {
        width: 42px;
        height: 42px;
        margin: 0 auto 0.5rem auto;
        border-radius: 13px;
        background: var(--paper-white);
        border: 1px solid var(--line-soft);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.05rem;
        box-shadow: var(--shadow-card);
    }

    .highlight-title {
        font-size: 0.86rem;
        font-weight: 700;
        color: var(--ink-primary);
        margin-bottom: 0.2rem;
    }

    .highlight-text {
        font-size: 0.75rem;
        line-height: 1.42;
        color: var(--ink-muted);
    }

    /* Control Strip */
    .control-strip {
        background: var(--paper-white);
        border: 1px solid var(--line-soft);
        border-radius: var(--radius-lg);
        padding: 1rem 1.25rem;
        margin: 1.1rem 0 1.25rem 0;
        box-shadow: var(--shadow-card);
    }

    /* Input Cards */
    .form-card {
        background: var(--cream-surface);
        border: 1px solid var(--line-soft);
        border-radius: var(--radius-lg);
        padding: 1.2rem 1.25rem 1.05rem 1.25rem;
        box-shadow: var(--shadow-card);
        margin-bottom: 0.85rem;
    }

    .form-card-title {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 1.08rem;
        font-weight: 700;
        color: var(--ink-primary);
        margin: 0 0 0.15rem 0;
    }

    .form-card-sub {
        font-size: 0.76rem;
        color: var(--ink-muted);
        margin: 0 0 0.85rem 0;
        padding-bottom: 0.55rem;
        border-bottom: 1px solid var(--line-soft);
    }

    /* Sage Showcase Band */
    .sage-section {
        background: var(--sage-band);
        border-radius: var(--radius-xl);
        padding: 1.65rem 1.75rem;
        margin-top: 1.35rem;
        margin-bottom: 1.1rem;
        box-shadow: var(--shadow-card);
    }

    .sage-section-header {
        margin-bottom: 1.15rem;
    }

    .sage-section-title {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 1.45rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0 0 0.25rem 0;
    }

    .sage-section-sub {
        font-size: 0.85rem;
        color: rgba(255, 255, 255, 0.92);
        margin: 0;
    }

    .score-card {
        background: var(--paper-white);
        border-radius: var(--radius-lg);
        padding: 1.1rem 1rem;
        text-align: center;
        box-shadow: 0 6px 18px rgba(28, 35, 30, 0.08);
        height: 100%;
    }

    .score-circle {
        width: 68px;
        height: 68px;
        margin: 0 auto 0.65rem auto;
        border-radius: 50%;
        background: var(--cream-surface);
        border: 2px solid var(--sage-band);
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 0.98rem;
        color: var(--sage-dark);
    }

    .score-label {
        font-weight: 700;
        font-size: 0.88rem;
        color: var(--ink-primary);
        margin-bottom: 0.15rem;
    }

    .score-meta {
        font-size: 0.74rem;
        color: var(--ink-muted);
    }

    /* Verdict Banners */
    .verdict-box-low {
        background: var(--paper-white);
        border: 1px solid #b5d6bc;
        border-left: 6px solid #2b7a48;
        border-radius: var(--radius-lg);
        padding: 1.15rem 1.35rem;
        color: #163b24;
        box-shadow: var(--shadow-card);
    }

    .verdict-box-med {
        background: var(--paper-white);
        border: 1px solid #efcf95;
        border-left: 6px solid var(--terracotta);
        border-radius: var(--radius-lg);
        padding: 1.15rem 1.35rem;
        color: #592c11;
        box-shadow: var(--shadow-card);
    }

    .verdict-box-high {
        background: var(--paper-white);
        border: 1px solid #e9b0a8;
        border-left: 6px solid #bf3f33;
        border-radius: var(--radius-lg);
        padding: 1.15rem 1.35rem;
        color: #571b15;
        box-shadow: var(--shadow-card);
    }

    /* Action Buttons */
    div.stButton > button {
        background-color: var(--terracotta);
        color: #ffffff;
        border: none;
        border-radius: 999px;
        padding: 0.48rem 1.2rem;
        font-weight: 700;
        font-size: 0.84rem;
        transition: background-color 0.15s ease;
    }

    div.stButton > button:hover {
        background-color: var(--terracotta-hover);
        color: #ffffff;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        background: var(--paper-white);
        padding: 0.35rem;
        border-radius: 999px;
        border: 1px solid var(--line-soft);
        margin-bottom: 1.1rem;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 999px;
        padding: 0.42rem 1.1rem;
        font-weight: 600;
        font-size: 0.84rem;
        color: var(--ink-secondary);
    }

    .stTabs [aria-selected="true"] {
        background: var(--sage-dark) !important;
        color: #ffffff !important;
    }

    /* Footer */
    .footer-note {
        background: var(--paper-white);
        border: 1px solid var(--line-soft);
        border-radius: var(--radius-lg);
        padding: 1.15rem 1.4rem;
        margin-top: 1.85rem;
        color: var(--ink-secondary);
        font-size: 0.82rem;
        line-height: 1.55;
        box-shadow: var(--shadow-card);
    }

    @media (max-width: 768px) {
        .block-container {
            padding-top: 0.75rem;
            padding-left: 0.8rem;
            padding-right: 0.8rem;
        }
        .hero-box, .hero-visual, .sage-section, .form-card, .control-strip {
            padding: 1.1rem;
            border-radius: 18px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# 2. Helper Path & Kompatibilitas scikit-learn Antar Versi
# ---------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def resolve_artifact_path(filename, subdirs=("", "models", "outputs", "data/processed")):
    candidates = []
    for sub in subdirs:
        if sub:
            candidates.append(os.path.join(BASE_DIR, sub, filename))
            candidates.append(os.path.join(sub, filename))
        else:
            candidates.append(os.path.join(BASE_DIR, filename))
            candidates.append(filename)
    for p in candidates:
        if os.path.exists(p):
            return p
    return None

def patch_sklearn_compat(obj, visited=None):
    """Menambal atribut internal SimpleImputer (misal _fill_dtype) saat unpickle lintas versi scikit-learn."""
    if visited is None:
        visited = set()
    obj_id = id(obj)
    if obj_id in visited:
        return obj
    visited.add(obj_id)

    if isinstance(obj, SimpleImputer):
        if not hasattr(obj, "_fill_dtype"):
            stats = getattr(obj, "statistics_", None)
            obj._fill_dtype = stats.dtype if hasattr(stats, "dtype") else np.dtype("float64")
        if not hasattr(obj, "_fit_dtype"):
            obj._fit_dtype = obj._fill_dtype
        return obj

    if isinstance(obj, dict):
        for v in obj.values():
            patch_sklearn_compat(v, visited)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            patch_sklearn_compat(v, visited)
    elif hasattr(obj, "__dict__"):
        for v in vars(obj).values():
            patch_sklearn_compat(v, visited)
    return obj

# ---------------------------------------------------------
# 3. Pemuatan Artefak Model & Evaluasi
# ---------------------------------------------------------
@st.cache_resource
def load_bundle(filename="ckd_screening_model_bundle.joblib"):
    resolved = resolve_artifact_path(filename, subdirs=("", "models", "artifacts", "outputs"))
    if resolved is not None:
        loaded = joblib.load(resolved)
        return patch_sklearn_compat(loaded)
    return None

@st.cache_data
def load_evaluation(filename="ckd_model_evaluation.csv"):
    resolved = resolve_artifact_path(filename, subdirs=("", "outputs", "models", "data"))
    if resolved is not None:
        return pd.read_csv(resolved)
    return None

bundle = load_bundle()
eval_df = load_evaluation()

GENDER_MAP = {"Male": "Laki-laki", "Female": "Perempuan"}
ETHNICITY_MAP = {
    "Mexican American": "Mexican American",
    "Other Hispanic": "Other Hispanic",
    "Non-Hispanic White": "Non-Hispanic White",
    "Non-Hispanic Black": "Non-Hispanic Black",
    "Non-Hispanic Asian": "Non-Hispanic Asian",
    "Other Race - Including Multi-Racial": "Lainnya / Multi-Ras",
}
YES_NO_MAP = {2.0: "Tidak", 1.0: "Ya"}
SMOKER_MAP = {
    3.0: "Tidak Merokok Saat Ini",
    2.0: "Merokok Kadang-kadang",
    1.0: "Merokok Setiap Hari",
}
EDU_MAP = {
    1.0: "Di bawah kelas 9",
    2.0: "Kelas 9–11 (belum lulus SMA)",
    3.0: "Lulus SMA / Sederajat",
    4.0: "Pendidikan Tinggi / Diploma",
    5.0: "Sarjana atau Lebih Tinggi",
}

PRESETS = {
    "Profil Rujukan Normal (Dewasa)": {
        "age": 38, "gender": "Male", "ethnicity": "Non-Hispanic Asian",
        "education_level": 4.0, "poverty_income_ratio": 3.0,
        "weight_kg": 68.0, "height_cm": 170.0, "bmi": 23.5,
        "bp_systolic": 116, "bp_diastolic": 75,
        "diabetes_diagnosed": 2.0, "insulin_use": 2.0, "diabetes_pills": 2.0,
        "ever_smoked": 2.0, "current_smoker": 3.0,
        "blood_urea_nitrogen": 13.0, "uric_acid": 5.0, "albumin_serum": 4.2,
        "phosphorus": 3.5, "bicarbonate": 25.0, "calcium": 9.5,
    },
    "Profil Risiko Metabolik & Tekanan Darah": {
        "age": 62, "gender": "Male", "ethnicity": "Non-Hispanic Asian",
        "education_level": 3.0, "poverty_income_ratio": 1.8,
        "weight_kg": 86.0, "height_cm": 167.0, "bmi": 30.8,
        "bp_systolic": 154, "bp_diastolic": 94,
        "diabetes_diagnosed": 1.0, "insulin_use": 2.0, "diabetes_pills": 1.0,
        "ever_smoked": 1.0, "current_smoker": 3.0,
        "blood_urea_nitrogen": 24.0, "uric_acid": 7.6, "albumin_serum": 3.8,
        "phosphorus": 4.4, "bicarbonate": 22.0, "calcium": 9.1,
    },
    "Profil Risiko Klinis Tinggi": {
        "age": 71, "gender": "Female", "ethnicity": "Non-Hispanic Black",
        "education_level": 2.0, "poverty_income_ratio": 1.2,
        "weight_kg": 79.0, "height_cm": 158.0, "bmi": 31.6,
        "bp_systolic": 168, "bp_diastolic": 98,
        "diabetes_diagnosed": 1.0, "insulin_use": 1.0, "diabetes_pills": 1.0,
        "ever_smoked": 1.0, "current_smoker": 2.0,
        "blood_urea_nitrogen": 36.0, "uric_acid": 8.8, "albumin_serum": 3.4,
        "phosphorus": 5.1, "bicarbonate": 19.5, "calcium": 8.7,
    },
}

def apply_preset(preset_name):
    p = PRESETS[preset_name]
    for k, v in p.items():
        st.session_state[f"ckd_{k}"] = v

if "ckd_initialized" not in st.session_state:
    st.session_state["ckd_initialized"] = True
    apply_preset("Profil Rujukan Normal (Dewasa)")

# ---------------------------------------------------------
# 4. Header, Hero & Highlights
# ---------------------------------------------------------
st.markdown(
    """
    <div class="top-bar">
        <div class="brand-group">
            <div class="brand-circle">NS</div>
            <div>
                <div class="brand-title">NephroScreen Editorial</div>
                <div class="brand-sub">Skrining Risiko Ginjal Kronis • NHANES 2021–2023</div>
            </div>
        </div>
        <div class="chip-row">
            <span class="chip-soft">21 Fitur Klinis</span>
            <span class="chip-soft">6.326 Kohort</span>
            <span class="chip-accent">Anti-Leakage</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

h_left, h_right = st.columns([1.2, 0.9], gap="large")

with h_left:
    st.markdown(
        """
        <div class="hero-box">
            <h1 class="hero-heading">Skrining Risiko Ginjal dengan Ritme Visual yang Tenang &amp; Jelas</h1>
            <p class="hero-desc">
                Evaluasi awal risiko Penyakit Ginjal Kronis (CKD) berdasarkan demografi, antropometri,
                tekanan darah, riwayat metabolik/merokok, serta kimia darah dasar menggunakan
                <i>Random Forest</i>, <i>XGBoost / Gradient Boosting</i>, dan <i>Decision Tree</i>.
            </p>
            <div class="chip-row">
                <span class="chip-soft">Tanpa Kebocoran eGFR/uACR</span>
                <span class="chip-soft">Threshold Interaktif</span>
                <span class="chip-soft">Preset Profil Siap Pakai</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with h_right:
    st.markdown(
        """
        <div class="hero-visual">
            <span class="visual-pill">Pipeline Klinis Terkalibrasi</span>
            <div class="visual-caption">
                <div style="font-weight:800;font-size:0.92rem;margin-bottom:0.22rem;color:#1c231e;">
                    Fokus pada Parameter Skrining Awal
                </div>
                <div style="font-size:0.8rem;color:#4a554d;line-height:1.5;">
                    Uji skenario pasien melalui preset di panel kontrol bawah atau sesuaikan nilai
                    klinis dan laboratorium secara langsung.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")
hi1, hi2, hi3, hi4 = st.columns(4, gap="medium")
highlights = [
    ("🌿", "Kohort Tervalidasi", "6.326 partisipan dengan label CKD valid."),
    ("🧪", "Kimia Darah Dasar", "BUN, asam urat, albumin, fosfor, bikarbonat, kalsium."),
    ("🩺", "Profil Klinis", "Tekanan darah, diabetes, BMI, dan merokok."),
    ("📈", "Multi-Model", "Random Forest, Boosting, dan Decision Tree."),
]
for col, (ico, ttl, txt) in zip([hi1, hi2, hi3, hi4], highlights):
    with col:
        st.markdown(
            f"""
            <div class="highlight-item">
                <div class="highlight-icon">{ico}</div>
                <div class="highlight-title">{ttl}</div>
                <div class="highlight-text">{txt}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

if bundle is None:
    st.warning(
        "File `ckd_screening_model_bundle.joblib` belum ditemukan di repositori. "
        "Pastikan file `ckd_screening_model_bundle.joblib` sudah di-push ke repositori GitHub "
        "(di folder utama atau `models/`) lalu lakukan Reboot pada Streamlit Community Cloud."
    )
    st.stop()

# ---------------------------------------------------------
# 5. Bar Kontrol Preset, Model & Threshold
# ---------------------------------------------------------
st.markdown('<div class="control-strip">', unsafe_allow_html=True)
k_a, k_b, k_c, k_d = st.columns([1.4, 0.72, 1.15, 1.15], gap="medium")
with k_a:
    preset_choice = st.selectbox("Pilih Preset Profil Pasien", list(PRESETS.keys()), index=0)
with k_b:
    st.write("")
    st.button("Terapkan", on_click=apply_preset, args=(preset_choice,), use_container_width=True)
with k_c:
    model_map = {
        "best_model": "Random Forest",
        "boosting_model": "XGBoost / Boosting",
        "decision_tree": "Decision Tree",
    }
    selected_model = st.selectbox(
        "Model Utama",
        list(model_map.keys()),
        index=0,
        format_func=lambda k: model_map[k],
    )
with k_d:
    threshold = st.slider("Ambang Risiko", min_value=0.25, max_value=0.75, value=0.45, step=0.05)
st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# 6. Tabs Utama
# ---------------------------------------------------------
tab_sim, tab_eval, tab_method = st.tabs([
    "Formulir & Hasil Skrining",
    "Evaluasi Model",
    "Metodologi & Fitur",
])

with tab_sim:
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        st.markdown(
            """
            <div class="form-card">
                <div class="form-card-title">Demografi &amp; Antropometri</div>
                <div class="form-card-sub">Usia, jenis kelamin, etnis &amp; ukuran tubuh</div>
            """,
            unsafe_allow_html=True,
        )
        age = st.number_input("Usia (Tahun)", min_value=12, max_value=90, step=1, key="ckd_age")
        gender = st.selectbox("Jenis Kelamin", list(GENDER_MAP.keys()), format_func=lambda x: GENDER_MAP[x], key="ckd_gender")
        ethnicity = st.selectbox("Kelompok Etnis", list(ETHNICITY_MAP.keys()), format_func=lambda x: ETHNICITY_MAP[x], key="ckd_ethnicity")
        weight_kg = st.number_input("Berat Badan (kg)", min_value=25.0, max_value=220.0, step=0.5, key="ckd_weight_kg")
        height_cm = st.number_input("Tinggi Badan (cm)", min_value=120.0, max_value=215.0, step=0.5, key="ckd_height_cm")
        bmi = st.number_input("BMI (kg/m²)", min_value=12.0, max_value=75.0, step=0.1, key="ckd_bmi")
        education_level = st.selectbox("Tingkat Pendidikan", list(EDU_MAP.keys()), format_func=lambda x: EDU_MAP[x], key="ckd_education_level")
        poverty_income_ratio = st.slider("Rasio Pendapatan (PIR)", min_value=0.0, max_value=5.0, step=0.1, key="ckd_poverty_income_ratio")
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown(
            """
            <div class="form-card">
                <div class="form-card-title">Tekanan Darah &amp; Riwayat</div>
                <div class="form-card-sub">Tensi, diabetes &amp; kebiasaan merokok</div>
            """,
            unsafe_allow_html=True,
        )
        bp_systolic = st.number_input("Sistolik (mmHg)", min_value=70, max_value=240, step=1, key="ckd_bp_systolic")
        bp_diastolic = st.number_input("Diastolik (mmHg)", min_value=40, max_value=150, step=1, key="ckd_bp_diastolic")
        diabetes_diagnosed = st.selectbox("Diagnosis Diabetes", [2.0, 1.0], format_func=lambda x: YES_NO_MAP[x], key="ckd_diabetes_diagnosed")
        insulin_use = st.selectbox("Penggunaan Insulin", [2.0, 1.0], format_func=lambda x: YES_NO_MAP[x], key="ckd_insulin_use")
        diabetes_pills = st.selectbox("Obat Diabetes Oral", [2.0, 1.0], format_func=lambda x: YES_NO_MAP[x], key="ckd_diabetes_pills")
        ever_smoked = st.selectbox("Pernah Merokok (≥ 100 Batang)", [2.0, 1.0], format_func=lambda x: YES_NO_MAP[x], key="ckd_ever_smoked")
        current_smoker = st.selectbox("Status Merokok Saat Ini", list(SMOKER_MAP.keys()), format_func=lambda x: SMOKER_MAP[x], key="ckd_current_smoker")
        st.markdown("</div>", unsafe_allow_html=True)

    with c3:
        st.markdown(
            """
            <div class="form-card">
                <div class="form-card-title">Kimia Darah Dasar</div>
                <div class="form-card-sub">Parameter metabolik &amp; elektrolit darah</div>
            """,
            unsafe_allow_html=True,
        )
        blood_urea_nitrogen = st.number_input("BUN (mg/dL)", min_value=2.0, max_value=90.0, step=0.5, key="ckd_blood_urea_nitrogen")
        uric_acid = st.number_input("Asam Urat / Uric Acid (mg/dL)", min_value=1.0, max_value=15.0, step=0.1, key="ckd_uric_acid")
        albumin_serum = st.number_input("Albumin Serum (g/dL)", min_value=2.0, max_value=6.0, step=0.1, key="ckd_albumin_serum")
        phosphorus = st.number_input("Fosfor Serum (mg/dL)", min_value=1.5, max_value=8.0, step=0.1, key="ckd_phosphorus")
        bicarbonate = st.number_input("Bikarbonat Serum (mmol/L)", min_value=12.0, max_value=36.0, step=0.5, key="ckd_bicarbonate")
        calcium = st.number_input("Kalsium Serum (mg/dL)", min_value=6.5, max_value=12.0, step=0.1, key="ckd_calcium")
        st.markdown("</div>", unsafe_allow_html=True)

    row_input = {
        "age": float(age),
        "gender": gender,
        "ethnicity": ethnicity,
        "education_level": float(education_level),
        "poverty_income_ratio": float(poverty_income_ratio),
        "bmi": float(bmi),
        "weight_kg": float(weight_kg),
        "height_cm": float(height_cm),
        "bp_systolic": float(bp_systolic),
        "bp_diastolic": float(bp_diastolic),
        "blood_urea_nitrogen": float(blood_urea_nitrogen),
        "albumin_serum": float(albumin_serum),
        "phosphorus": float(phosphorus),
        "bicarbonate": float(bicarbonate),
        "calcium": float(calcium),
        "uric_acid": float(uric_acid),
        "diabetes_diagnosed": float(diabetes_diagnosed),
        "insulin_use": float(insulin_use),
        "diabetes_pills": float(diabetes_pills),
        "ever_smoked": float(ever_smoked),
        "current_smoker": float(current_smoker),
    }

    X_single = pd.DataFrame([row_input])[bundle["feature_cols"]]
    p_rf = float(bundle["best_model"].predict_proba(X_single)[0, 1])
    p_xgb = float(bundle["boosting_model"].predict_proba(X_single)[0, 1])
    p_dt = float(bundle["decision_tree"].predict_proba(X_single)[0, 1])
    p_active = {"best_model": p_rf, "boosting_model": p_xgb, "decision_tree": p_dt}[selected_model]
    flagged = p_active >= threshold

    st.markdown(
        """
        <div class="sage-section">
            <div class="sage-section-header">
                <div class="sage-section-title">Estimasi Probabilitas Risiko per Model</div>
                <div class="sage-section-sub">Perbandingan skor risiko CKD berdasarkan parameter aktif</div>
            </div>
        """,
        unsafe_allow_html=True,
    )

    s1, s2, s3, s4 = st.columns(4, gap="medium")
    score_items = [
        (s1, "Model Utama", f"{p_active*100:.1f}%", f"Ambang {threshold*100:.0f}%"),
        (s2, "Random Forest", f"{p_rf*100:.1f}%", "Ensemble Pohon"),
        (s3, "XGBoost / Boost", f"{p_xgb*100:.1f}%", "Gradient Boosting"),
        (s4, "Decision Tree", f"{p_dt*100:.1f}%", "Aturan Tunggal"),
    ]
    for col, lbl, val, meta in score_items:
        with col:
            st.markdown(
                f"""
                <div class="score-card">
                    <div class="score-circle">{val}</div>
                    <div class="score-label">{lbl}</div>
                    <div class="score-meta">{meta}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("</div>", unsafe_allow_html=True)

    if p_active >= 0.70:
        st.markdown(
            f"""
            <div class="verdict-box-high">
                <div style="font-weight:800;font-size:1.04rem;margin-bottom:0.25rem;">
                    Tingkat Risiko: TINGGI ({p_active*100:.1f}%)
                </div>
                <div style="font-size:0.89rem;line-height:1.55;">
                    Probabilitas melewati ambang skrining (<b>{threshold*100:.0f}%</b>). Disarankan konsultasi medis
                    dan pemeriksaan lanjutan (<b>eGFR / Serum Creatinine</b> &amp; <b>uACR</b>).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif flagged:
        st.markdown(
            f"""
            <div class="verdict-box-med">
                <div style="font-weight:800;font-size:1.04rem;margin-bottom:0.25rem;">
                    Tingkat Risiko: SEDANG ({p_active*100:.1f}%)
                </div>
                <div style="font-size:0.89rem;line-height:1.55;">
                    Probabilitas di atas ambang skrining (<b>{threshold*100:.0f}%</b>). Pantau tekanan darah,
                    gula darah, serta evaluasi fungsi ginjal secara berkala.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="verdict-box-low">
                <div style="font-weight:800;font-size:1.04rem;margin-bottom:0.25rem;">
                    Tingkat Risiko: RENDAH ({p_active*100:.1f}%)
                </div>
                <div style="font-size:0.89rem;line-height:1.55;">
                    Probabilitas di bawah ambang skrining (<b>{threshold*100:.0f}%</b>). Pertahankan pola hidup
                    sehat dan pemeriksaan rutin sesuai kebutuhan.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab_eval:
    if eval_df is not None:
        disp_eval = eval_df.copy()
        for col in disp_eval.columns:
            if col != "Model":
                disp_eval[col] = disp_eval[col].round(4)

        st.markdown('<div class="form-card"><div class="form-card-title">Ringkasan Metrik Evaluasi</div><div class="form-card-sub">Performa pada data uji &amp; validasi silang</div>', unsafe_allow_html=True)
        st.dataframe(disp_eval, use_container_width=True, hide_index=True)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6))
        fig.patch.set_facecolor("#f7f4ed")
        for ax in (ax1, ax2):
            ax.set_facecolor("#fdfcf9")

        palette = ["#96aa9b", "#2f4538", "#df744a"]
        b1 = ax1.bar(disp_eval["Model"], disp_eval["Test Recall"], color=palette, width=0.48)
        ax1.set_title("Test Recall", fontsize=10, fontweight="bold")
        ax1.set_ylim(0, 1.0)
        ax1.bar_label(b1, fmt="%.3f", padding=3, fontsize=8.5)
        ax1.tick_params(axis="x", rotation=10, labelsize=8.5)

        b2 = ax2.bar(disp_eval["Model"], disp_eval["Test ROC-AUC"], color=palette, width=0.48)
        ax2.set_title("Test ROC-AUC", fontsize=10, fontweight="bold")
        ax2.set_ylim(0, 1.0)
        ax2.bar_label(b2, fmt="%.3f", padding=3, fontsize=8.5)
        ax2.tick_params(axis="x", rotation=10, labelsize=8.5)

        plt.tight_layout()
        st.pyplot(fig)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("File `ckd_model_evaluation.csv` belum ditemukan di folder kerja.")

with tab_method:
    st.markdown(
        """
        <div class="form-card">
            <div class="form-card-title">Standar Pipeline &amp; Anti-Leakage</div>
            <div class="form-card-sub">Prinsip pemodelan yang diterapkan</div>
            <ul style="color:#4a554d;font-size:0.86rem;line-height:1.68;margin-bottom:0;padding-left:1.15rem;">
                <li><b>Kohort Valid:</b> 6.326 partisipan setelah memisahkan baris <code>ckd_stage == 'Unknown'</code>.</li>
                <li><b>Bebas Kebocoran Target:</b> <code>egfr</code>, <code>albumin_creatinine_ratio</code>, <code>serum_creatinine</code>, <code>urine_albumin</code>, <code>urine_creatinine</code>, dan <code>ckd_stage</code> dikecualikan dari fitur skrining.</li>
                <li><b>Preprocessing Aman:</b> Imputasi dan <code>RobustScaler</code> dipelajari hanya pada data latih di dalam <code>Pipeline</code>.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="footer-note">
        <strong>Catatan:</strong> Aplikasi ini berfungsi sebagai simulasi skrining awal berbasis data NHANES 2021–2023
        dan bukan pengganti diagnosis dokter maupun pemeriksaan laboratorium resmi.
    </div>
    """,
    unsafe_allow_html=True,
)