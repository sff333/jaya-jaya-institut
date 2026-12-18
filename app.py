import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Konfigurasi halaman
st.set_page_config(
    page_title="Jaya Jaya Institut — Dropout Early Warning",
    page_icon="🎓",
    layout="wide",
)

# Path artefak model (aman untuk lokal maupun Streamlit Community Cloud)
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "dropout_model.joblib"
META_PATH = BASE_DIR / "model" / "model_metadata.json"

SELECTED_FEATURES = [
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Tuition fees up to date",
    "Debtor",
    "Scholarship holder",
    "Age at enrollment",
    "Admission grade",
    "Gender",
    "Daytime/evening attendance",
    "Displaced",
]


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    metadata = {}
    if META_PATH.exists():
        metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    return model, metadata


def classify_risk(prob_pct: float) -> tuple[str, str]:
    if prob_pct >= 60.0:
        return "High Risk", "🔴"
    if prob_pct >= 30.0:
        return "Medium Risk", "🟠"
    return "Low Risk", "🟢"


def generate_recommendations(row: dict, risk_level: str) -> list[str]:
    recs = []
    if row["Tuition fees up to date"] == 0 or row["Debtor"] == 1:
        recs.append(
            "**Intervensi Finansial:** Hubungi mahasiswa untuk skema cicilan UKT, "
            "penundaan pembayaran, atau evaluasi kelayakan bantuan/beasiswa darurat."
        )
    if (
        row["Curricular units 1st sem (approved)"] < 4
        or row["Curricular units 2nd sem (approved)"] < 4
        or row["Curricular units 2nd sem (grade)"] < 10.0
    ):
        recs.append(
            "**Bimbingan Akademik Intensif:** Jadwalkan konseling dengan dosen wali "
            "dan ikutsertakan pada kelas remedial/mentoring sebaya sebelum semester berikutnya."
        )
    if row["Daytime/evening attendance"] == 0:
        recs.append(
            "**Fleksibilitas Kelas Malam:** Sediakan akses materi rekaman atau jadwal "
            "konsultasi fleksibel untuk mahasiswa kelas malam yang umumnya bekerja."
        )
    if row["Age at enrollment"] >= 25:
        recs.append(
            "**Pendampingan Adaptasi:** Berikan dukungan manajemen waktu studi dan "
            "pemetaan beban SKS yang realistis."
        )
    if not recs:
        if risk_level == "Low Risk":
            recs.append(
                "**Pertahankan Performa:** Mahasiswa berada di jalur aman. "
                "Lanjutkan monitoring rutin per semester."
            )
        else:
            recs.append(
                "**Monitoring Berkala:** Lakukan pengecekan kehadiran dan progres evaluasi "
                "tengah semester secara aktif."
            )
    return recs


# Muat model
try:
    model, metadata = load_artifacts()
except Exception as e:
    st.error(
        f"Gagal memuat model dari `{MODEL_PATH}`. Pastikan notebook sudah dijalankan "
        f"dan folder `model/` ikut terunggah.\n\nDetail error: {e}"
    )
    st.stop()

# Sidebar — Informasi Model & Panduan
with st.sidebar:
    st.title("🎓 Jaya Jaya Institut")
    st.caption("Sistem Deteksi Dini Risiko Dropout Mahasiswa")
    st.divider()

    st.subheader("Informasi Model")
    metrics = metadata.get("metrics_test", {})
    st.markdown(f"**Algoritma:** {metadata.get('model_name', 'Logistic Regression (Tuned)')}")
    if metrics:
        c1, c2 = st.columns(2)
        c1.metric("Recall Dropout", f"{metrics.get('Recall (Dropout)', 0.9331)*100:.1f}%")
        c2.metric("ROC-AUC", f"{metrics.get('ROC-AUC', 0.9702):.3f}")
        c3, c4 = st.columns(2)
        c3.metric("F1-Score", f"{metrics.get('F1-Score', 0.9060):.3f}")
        c4.metric("Accuracy", f"{metrics.get('Accuracy', 0.9242)*100:.1f}%")

    st.divider()
    st.subheader("Ambang Batas Risiko")
    st.markdown(
        "- 🟢 **Low Risk:** < 30%\n"
        "- 🟠 **Medium Risk:** 30% – 59,9%\n"
        "- 🔴 **High Risk:** ≥ 60%"
    )

# Header Utama
st.title("Student Dropout Early Warning System")
st.markdown(
    "Prototipe *Machine Learning* untuk mendeteksi potensi **dropout** mahasiswa **Jaya Jaya Institut** "
    "sedini mungkin berdasarkan performa akademik Semester 1–2, status finansial, dan profil demografi."
)

tab_single, tab_batch = st.tabs(["👤 Prediksi Individu", "📂 Prediksi Batch (CSV)"])

# ==================== TAB 1: PREDIKSI INDIVIDU ====================
with tab_single:
    with st.form("single_student_form"):
        col_acad, col_fin, col_demo = st.columns(3)

        with col_acad:
            st.subheader("📚 Akademik (Sem 1 & 2)")
            u1_enr = st.number_input("SKS/MK Diambil (Sem 1)", min_value=0, max_value=30, value=6)
            u1_app = st.number_input("SKS/MK Lulus (Sem 1)", min_value=0, max_value=30, value=5)
            u1_grd = st.number_input("Nilai Rata-rata Sem 1 (0–20)", min_value=0.0, max_value=20.0, value=12.5, step=0.1)
            u2_enr = st.number_input("SKS/MK Diambil (Sem 2)", min_value=0, max_value=30, value=6)
            u2_app = st.number_input("SKS/MK Lulus (Sem 2)", min_value=0, max_value=30, value=5)
            u2_grd = st.number_input("Nilai Rata-rata Sem 2 (0–20)", min_value=0.0, max_value=20.0, value=12.0, step=0.1)

        with col_fin:
            st.subheader("💳 Status Finansial")
            tuition_opt = st.selectbox("Pembayaran Kuliah Lancar?", ["Ya (Lancar)", "Tidak (Menunggak)"])
            debtor_opt = st.selectbox("Memiliki Tunggakan (Debtor)?", ["Tidak", "Ya"])
            scholar_opt = st.selectbox("Penerima Beasiswa?", ["Tidak", "Ya"])

        with col_demo:
            st.subheader("🧾 Profil & Demografi")
            age = st.number_input("Usia Saat Masuk (Tahun)", min_value=16, max_value=70, value=20)
            adm_grade = st.number_input("Nilai Masuk / Admission Grade (0–200)", min_value=0.0, max_value=200.0, value=127.0, step=0.5)
            gender_opt = st.selectbox("Jenis Kelamin", ["Perempuan", "Laki-laki"])
            attend_opt = st.selectbox("Waktu Perkuliahan", ["Kelas Pagi", "Kelas Malam"])
            displaced_opt = st.selectbox("Status Merantau (Displaced)?", ["Ya", "Tidak"])

        submitted = st.form_submit_button("🔍 Prediksi Risiko Dropout", use_container_width=True, type="primary")

    if submitted:
        input_dict = {
            "Curricular units 1st sem (enrolled)": int(u1_enr),
            "Curricular units 1st sem (approved)": int(u1_app),
            "Curricular units 1st sem (grade)": float(u1_grd),
            "Curricular units 2nd sem (enrolled)": int(u2_enr),
            "Curricular units 2nd sem (approved)": int(u2_app),
            "Curricular units 2nd sem (grade)": float(u2_grd),
            "Tuition fees up to date": 1 if tuition_opt.startswith("Ya") else 0,
            "Debtor": 1 if debtor_opt == "Ya" else 0,
            "Scholarship holder": 1 if scholar_opt == "Ya" else 0,
            "Age at enrollment": int(age),
            "Admission grade": float(adm_grade),
            "Gender": 1 if gender_opt == "Laki-laki" else 0,
            "Daytime/evening attendance": 1 if attend_opt == "Kelas Pagi" else 0,
            "Displaced": 1 if displaced_opt == "Ya" else 0,
        }

        input_df = pd.DataFrame([input_dict])[SELECTED_FEATURES]
        prob_dropout = float(model.predict_proba(input_df)[0, 1] * 100)
        pred_label = "Berpotensi Dropout" if prob_dropout >= 50.0 else "Berpotensi Lulus (Graduate)"
        risk_level, icon = classify_risk(prob_dropout)

        st.divider()
        st.subheader("Hasil Analisis Risiko")

        m1, m2, m3 = st.columns(3)
        m1.metric("Probabilitas Dropout", f"{prob_dropout:.1f}%")
        m2.metric("Kategori Risiko", f"{icon} {risk_level}")
        m3.metric("Prediksi Status", pred_label)

        st.progress(min(max(prob_dropout / 100.0, 0.0), 1.0))

        if risk_level == "High Risk":
            st.error("Mahasiswa ini terdeteksi **RISIKO TINGGI (High Risk)** mengalami dropout. Segera jadwalkan bimbingan khusus.")
        elif risk_level == "Medium Risk":
            st.warning("Mahasiswa ini berada pada **RISIKO MENENGAH (Medium Risk)**. Perlu pemantauan aktif dari dosen wali.")
        else:
            st.success("Mahasiswa ini berada pada **RISIKO RENDAH (Low Risk)** dan berpotensi menyelesaikan studi dengan baik.")

        st.markdown("#### Rekomendasi Tindak Lanjut")
        for rec in generate_recommendations(input_dict, risk_level):
            st.markdown(f"- {rec}")

# ==================== TAB 2: PREDIKSI BATCH (CSV) ====================
with tab_batch:
    st.markdown(
        "Unggah file CSV yang memuat **14 kolom fitur** (mendukung pemisah koma `,` atau titik koma `;`) "
        "untuk memprediksi risiko *dropout* banyak mahasiswa sekaligus."
    )

    # Template CSV siap unduh
    template_sample = pd.DataFrame([
        {
            "Curricular units 1st sem (enrolled)": 6,
            "Curricular units 1st sem (approved)": 2,
            "Curricular units 1st sem (grade)": 8.5,
            "Curricular units 2nd sem (enrolled)": 6,
            "Curricular units 2nd sem (approved)": 1,
            "Curricular units 2nd sem (grade)": 6.0,
            "Tuition fees up to date": 0,
            "Debtor": 1,
            "Scholarship holder": 0,
            "Age at enrollment": 26,
            "Admission grade": 120.0,
            "Gender": 1,
            "Daytime/evening attendance": 0,
            "Displaced": 0,
        },
        {
            "Curricular units 1st sem (enrolled)": 6,
            "Curricular units 1st sem (approved)": 6,
            "Curricular units 1st sem (grade)": 14.0,
            "Curricular units 2nd sem (enrolled)": 6,
            "Curricular units 2nd sem (approved)": 6,
            "Curricular units 2nd sem (grade)": 13.8,
            "Tuition fees up to date": 1,
            "Debtor": 0,
            "Scholarship holder": 1,
            "Age at enrollment": 19,
            "Admission grade": 142.5,
            "Gender": 0,
            "Daytime/evening attendance": 1,
            "Displaced": 1,
        },
    ])

    st.download_button(
        label="⬇️ Unduh Template CSV Contoh",
        data=template_sample.to_csv(index=False).encode("utf-8"),
        file_name="template_prediksi_mahasiswa.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Unggah file CSV mahasiswa", type=["csv"])
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file, sep=None, engine="python")
            batch_df.columns = [c.strip() for c in batch_df.columns]
            missing_cols = [c for c in SELECTED_FEATURES if c not in batch_df.columns]

            if missing_cols:
                st.error(f"Kolom berikut tidak ditemukan di file CSV: {missing_cols}")
            else:
                probs = model.predict_proba(batch_df[SELECTED_FEATURES])[:, 1] * 100
                result_df = batch_df.copy()
                result_df["dropout_probability_pct"] = np.round(probs, 2)
                result_df["risk_level"] = [classify_risk(p)[0] for p in probs]
                result_df["predicted_status"] = np.where(probs >= 50.0, "Dropout", "Graduate")

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total Mahasiswa", f"{len(result_df):,}")
                c2.metric("🔴 High Risk", f"{(result_df['risk_level'] == 'High Risk').sum():,}")
                c3.metric("🟠 Medium Risk", f"{(result_df['risk_level'] == 'Medium Risk').sum():,}")
                c4.metric("🟢 Low Risk", f"{(result_df['risk_level'] == 'Low Risk').sum():,}")

                st.dataframe(
                    result_df.sort_values("dropout_probability_pct", ascending=False),
                    use_container_width=True,
                )

                st.download_button(
                    label="⬇️ Unduh Hasil Prediksi (CSV)",
                    data=result_df.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_prediksi_dropout.csv",
                    mime="text/csv",
                )
        except Exception as e:
            st.error(f"Gagal membaca file CSV: {e}")
