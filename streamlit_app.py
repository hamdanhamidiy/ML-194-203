from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "samples"
MODELS = ROOT / "models"
CONFIG = json.loads((MODELS / "selected_model.json").read_text())
INDEX = json.loads((SAMPLES / "index.json").read_text())
DISPLAY = {"REAL": "Gambar asli", "FAKE": "Gambar buatan AI"}
st.set_page_config(page_title="Ruang Citra · CIFAKE", layout="wide")

@st.cache_resource
def classifier():
    return joblib.load(MODELS / "clip_svm.joblib")

@st.cache_resource
def encoder():
    from vision import load_visual
    return load_visual()

def extract(image):
    import torch
    visual, preprocess = encoder()
    with torch.inference_mode():
        return visual(preprocess(image).unsqueeze(0)).float().cpu().numpy()

def inspect_image():
    source = st.radio("Sumber gambar", ["Koleksi uji", "Unggah gambar"], horizontal=True)
    if source == "Koleksi uji":
        st.image(str(SAMPLES / "koleksi.png"), caption="Koleksi delapan gambar uji · nomor di bawah gambar sesuai nama berkas", use_container_width=True)
    left, right = st.columns([1, 1.2], gap="large")
    item = None
    with left:
        if source == "Koleksi uji":
            i = st.selectbox("Spesimen CIFAKE", [1, 0, 2, 3, 4, 5, 6, 7],
                             format_func=lambda j: INDEX[j]["source"])
            item = INDEX[i]
            image = Image.open(SAMPLES / item["file"]).convert("RGB")
        else:
            file = st.file_uploader("Pilih gambar JPG atau PNG", type=["jpg","jpeg","png"])
            if file is None:
                st.caption("Pada unggahan pertama, aplikasi mengunduh bobot encoder CLIP.")
                return
            try:
                with Image.open(file) as raw:
                    if raw.width * raw.height > 20_000_000:
                        st.error("Pilih gambar berukuran maksimal 20 megapiksel.")
                        return
                    image = ImageOps.exif_transpose(raw).convert("RGB")
            except (OSError, ValueError, Image.DecompressionBombError):
                st.error("Gambar tidak dapat dibaca. Pilih berkas JPG atau PNG yang valid.")
                return
        preview = image.copy()
        if item:
            preview = preview.resize((288,288), Image.Resampling.NEAREST)
        else:
            preview.thumbnail((480,400))
        st.image(preview, caption=f"{image.width} × {image.height} piksel · RGB")
    with right:
        st.subheader("Pembacaan model")
        st.caption("CLIP ViT-B/32  →  StandardScaler  →  Linear SVM")
        if item:
            st.write("Gunakan embedding asli yang tersimpan saat pengujian untuk menghitung prediksi spesimen ini.")
        else:
            st.write("CLIP mengekstrak fitur visual dari unggahan. SVM menggunakan fitur tersebut untuk menentukan kelas.")
        if st.button("Jalankan prediksi", type="primary"):
            try:
                with st.spinner("Membaca fitur gambar…"):
                    start = time.perf_counter()
                    vec = np.load(SAMPLES / "features.npy")[i:i+1] if item else extract(image)
                    clf = classifier()
                    label = CONFIG["label_map"][str(int(clf.predict(vec)[0]))]
                    score = float(clf.decision_function(vec)[0])
                    elapsed = time.perf_counter() - start
                st.markdown(f"### {DISPLAY[label]}")
                st.write(f"**{label}**　·　Skor keputusan **{score:+.3f}**")
                st.caption("Skor positif mengarah ke FAKE, skor negatif ke REAL. Besarnya skor adalah jarak relatif dari batas keputusan, bukan persentase keyakinan.")
                if item:
                    verdict = "sesuai" if item["label"] == label else "berbeda"
                    st.write(f"Label dataset **{item['label']}** · Prediksi {verdict} dengan label.")
                st.caption(f"Waktu proses termasuk pemuatan awal jika diperlukan · {elapsed:.2f} detik")
            except Exception as exc:
                st.error("Prediksi gagal. Untuk unggahan, periksa instalasi dependensi, koneksi unduhan bobot, dan RAM.")
                with st.expander("Detail teknis"):
                    st.code(f"{type(exc).__name__}: {exc}")

def evaluation():
    data = pd.read_csv(ROOT / "results/hasil_4_skenario_corrected.csv")
    chosen = data.loc[data.scenario == CONFIG["model_key"]].iloc[0]
    st.subheader("Empat skenario pada CIFAKE")
    st.write("CLIP + Linear SVM dipilih karena Macro-F1 validasinya paling tinggi (94,30%). Pada data uji, CLIP + Logistic Regression memperoleh Macro-F1 sedikit lebih tinggi.")
    comparison = data[["scenario","val_macro_f1","test_macro_f1","test_accuracy"]].copy()
    comparison.columns = ["Model","Macro-F1 validasi","Macro-F1 uji","Accuracy uji"]
    comparison["Model"] = ["ResNet-18 + Logistic Regression","ResNet-18 + Linear SVM","CLIP + Logistic Regression","CLIP + Linear SVM"]
    for col in comparison.columns[1:]:
        comparison[col] = comparison[col].map(lambda n: f"{100*n:.3f}%".replace(".",","))
    st.dataframe(comparison, hide_index=True, use_container_width=True)
    st.subheader("Kesalahan model terpilih")
    st.table(pd.DataFrame([[chosen.tn,chosen.fp],[chosen.fn,chosen.tp]],
                          index=["Aktual REAL","Aktual FAKE"],
                          columns=["Prediksi REAL","Prediksi FAKE"]).astype(int))
    st.write("Dari 4.000 gambar uji, 113 gambar asli diprediksi buatan AI dan 126 gambar buatan AI diprediksi asli.")
    st.caption("16.000 latih · 2.000 validasi · 4.000 uji · kelas seimbang · seed 42")

st.markdown("""<style>
.block-container{max-width:1080px;padding-top:3rem}
.mast{border-top:4px solid #283c34;border-bottom:1px solid #9b9d8c;padding:12px 0;
display:flex;justify-content:space-between;gap:15px;color:#45554b;font:600 .78rem monospace}
h1,h2,h3{font-family:Georgia,serif!important;letter-spacing:-.035em}
[data-testid="stImage"] img{border:1px solid #bcb5a7}
</style><div class="mast"><span>INFORMATIKA / UMM</span><span>PEMBELAJARAN MESIN · 2026</span></div>""", unsafe_allow_html=True)
st.title("Ruang Citra")
st.write("Klasifikasi gambar asli dan buatan AI pada CIFAKE. Pilih satu spesimen untuk melihat bagaimana model membaca gambar berukuran 32 × 32 piksel.")
page = st.radio("Halaman", ["Meja inspeksi", "Hasil eksperimen"], horizontal=True, label_visibility="collapsed")
st.divider()
if page == "Meja inspeksi":
    inspect_image()
else:
    evaluation()
st.divider()
st.caption("Ahmad Hamdan Hamidiy & Asfa Ahmad · Evaluasi terbatas pada subset CIFAKE. Keaslian foto di luar dataset belum divalidasi.")
