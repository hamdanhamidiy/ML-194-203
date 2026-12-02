from pathlib import Path
import json
import base64
import hashlib
import io
from html import escape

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

def html(markup):
    st.markdown(markup, unsafe_allow_html=True)

def preview(image, name, pixelated):
    thumb = image.copy()
    thumb.thumbnail((680, 480))
    buf = io.BytesIO()
    thumb.save(buf, format="PNG")
    uri = base64.b64encode(buf.getvalue()).decode("ascii")
    mode = "pixel" if pixelated else "photo"
    html(f"""<figure class="viewer"><div class="canvas"><img class="{mode}"
        alt="Pratinjau gambar yang dianalisis" src="data:image/png;base64,{uri}"></div>
        <figcaption><strong>{escape(name)}</strong><span>{image.width} × {image.height} px · RGB</span></figcaption></figure>""")

def classify(vec):
    clf = classifier()
    key = str(int(clf.predict(vec)[0]))
    return CONFIG["label_map"][key], float(clf.decision_function(vec)[0])

def finding(result, item):
    label, score = result
    html(f'<section class="reading"><small>Prediksi model</small><h2>{DISPLAY[label]}</h2>'
         f'<div class="row"><span>Skor keputusan</span><b>{score:+.3f}</b></div></section>')
    if item:
        truth = item["label"]
        verdict = "Sesuai" if truth == label else "Berbeda"
        st.write(f"Label dataset **{truth}** · {verdict} dengan prediksi.")
    with st.expander("Cara membaca skor"):
        st.write("Nilai di atas nol mengarah ke FAKE dan nilai di bawah nol ke REAL. Skor ini menunjukkan posisi terhadap batas keputusan SVM. Skor tidak menyatakan probabilitas.")

def inspect_image():
    source = st.radio("Sumber gambar", ["Koleksi CIFAKE", "Gambar sendiri"], horizontal=True, key="source")
    item = None
    if source == "Koleksi CIFAKE":
        st.caption("Pilih gambar uji untuk melihat prediksinya.")
        def thumbnail(i):
            item = INDEX[i]
            encoded = base64.b64encode((SAMPLES / item["file"]).read_bytes()).decode("ascii")
            return f"![Spesimen](data:image/jpeg;base64,{encoded}) {item['source']}"
        i = st.radio("Pilih gambar uji", list(range(len(INDEX))), index=1,
                     format_func=thumbnail, horizontal=True, label_visibility="collapsed", key="film")
        item = INDEX[i]
        name = item["source"]
        with Image.open(SAMPLES / item["file"]) as raw:
            image = raw.convert("RGB")
    else:
        upload = st.file_uploader("Unggah gambar JPG atau PNG", type=["jpg","jpeg","png"],
                                  help="Maksimal 10 MB dan 20 megapiksel.")
        if upload is None:
            st.caption("Pada prediksi unggahan pertama, aplikasi memerlukan internet untuk mengunduh bobot CLIP.")
            return
        try:
            with Image.open(upload) as raw:
                if raw.width * raw.height > 20_000_000:
                    st.error("Pilih gambar berukuran maksimal 20 megapiksel.")
                    return
                image = ImageOps.exif_transpose(raw).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            st.error("Gambar tidak dapat dibaca. Pilih JPG atau PNG yang valid.")
            return
        name = upload.name
        fingerprint = hashlib.sha256(upload.getbuffer()).hexdigest()
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        preview(image, name, item is not None)
    with right:
        st.caption("CLIP ViT-B/32　/　Linear SVM")
        try:
            if item:
                features = np.load(SAMPLES / "features.npy")
                finding(classify(features[i:i+1]), item)
            else:
                if st.button("Analisis gambar", type="primary"):
                    with st.spinner("Mengekstrak fitur visual…"):
                        st.session_state.last_result = fingerprint, classify(extract(image))
                saved = st.session_state.get("last_result")
                if saved and saved[0] == fingerprint:
                    finding(saved[1], None)
        except Exception as exc:
            st.error("Analisis gagal. Periksa file model dan, untuk unggahan, koneksi unduhan bobot.")
            with st.expander("Detail teknis"):
                st.code(str(exc))
        st.caption("Sumber fitur: embedding uji CIFAKE tersimpan." if item else
                   "Sumber fitur: piksel gambar unggahan. Evaluasi model terbatas pada CIFAKE.")

def evaluation():
    data = pd.read_csv(ROOT / "results/hasil_4_skenario_corrected.csv")
    chosen = data.set_index("scenario").loc[CONFIG["model_key"]]
    correct = int(chosen.tn + chosen.tp)
    total = int(correct + chosen.fp + chosen.fn)
    st.subheader("Perbandingan empat skenario")
    st.caption("Model dipilih berdasarkan Macro-F1 validasi. Kolom uji menunjukkan hasil evaluasi akhir.")
    names = {"clip_svm":"CLIP + Linear SVM","clip_logreg":"CLIP + Logistic Regression",
             "resnet18_svm":"ResNet-18 + Linear SVM","resnet18_logreg":"ResNet-18 + Logistic Regression"}
    comparison = data[["scenario","val_macro_f1","test_macro_f1","test_accuracy"]].copy()
    comparison["scenario"] = comparison["scenario"].map(names)
    for col in comparison.columns[1:]:
        comparison[col] = comparison[col].map(lambda v: f"{v*100:.3f}%".replace(".",","))
    comparison.columns = ["Model","Macro-F1 validasi","Macro-F1 uji","Accuracy uji"]
    st.dataframe(comparison, hide_index=True, width="stretch")
    st.subheader("Kesalahan CLIP + Linear SVM")
    a,b = st.columns([1,1.3],gap="large")
    with a:
        st.metric("Prediksi benar",f"{correct:,} / {total:,}".replace(",","."))
        st.write(f"{int(chosen.fp)} gambar asli diprediksi buatan AI. Sebaliknya, {int(chosen.fn)} gambar buatan AI diprediksi asli.")
    with b:
        st.table(pd.DataFrame([[chosen.tn,chosen.fp],[chosen.fn,chosen.tp]],
                 index=["Aktual REAL","Aktual FAKE"],columns=["Prediksi REAL","Prediksi FAKE"]).astype(int))
    st.caption("16.000 latih · 2.000 validasi · 4.000 uji · seed 42")

html("""<style>
.block-container{max-width:1080px;padding-top:3.5rem;padding-bottom:2rem}
.brand{display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #cdd4cd;padding-bottom:14px;color:#374640;font-size:.85rem}
.brand strong{font-size:1rem}.brand strong:before{content:"";display:inline-block;width:.75rem;height:.75rem;border:3px solid #087c61;margin-right:.6rem;vertical-align:-1px}
h1,h2,h3{letter-spacing:-.045em!important}
div[data-testid="stHeadingWithActionElements"] h1{font-size:clamp(2.3rem,5vw,3.45rem);line-height:1.02}
.st-key-film [role=radiogroup]{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:.4rem}
.st-key-film label{margin:0!important;padding:4px!important;border:2px solid transparent;border-radius:5px;background:#edf0ed;display:block!important;cursor:pointer}
.st-key-film label:has(input:checked){border-color:#087c61;background:#daece5}
.st-key-film label:focus-within{outline:2px solid #0e5042;outline-offset:2px}
.st-key-film label>div:first-child{position:absolute;opacity:0;width:1px}
.st-key-film label p{font:500 .66rem/1.3 monospace;white-space:nowrap;color:#293933}
.st-key-film label img{display:block;width:100%;max-width:100%;height:52px;max-height:none;object-fit:cover;image-rendering:pixelated;margin-bottom:5px;border-radius:2px}
.viewer{margin:0;border:1px solid #cad1ca;border-radius:8px;overflow:hidden}.canvas{height:245px;background-color:#202a29;background-image:radial-gradient(#42504c 1px, transparent 1px);background-size:9px 9px;display:grid;place-items:center}
.canvas img{max-width:94%;max-height:220px;object-fit:contain}.canvas .pixel{width:192px;height:192px;image-rendering:pixelated}
figcaption{display:flex;justify-content:space-between;gap:.6rem;padding:10px 13px;background:white;font: .75rem/1.4 monospace;flex-wrap:wrap;overflow-wrap:anywhere}
.reading{padding:.4rem 0 .6rem}.reading small{color:#43534c}.reading h2{font-size:clamp(1.9rem,3.6vw,2.7rem);line-height:1.15;margin:.3rem 0 .8rem;padding:0}
.row{display:flex;align-items:center;justify-content:space-between;border-block:1px solid #cdd4cd;padding:10px 0}.row b{font-family:monospace;font-size:1rem}
@media(max-width:720px){.st-key-film [role=radiogroup]{grid-template-columns:repeat(4,minmax(0,1fr))}.brand{font-size:.75rem}.block-container{padding-top:3rem}.canvas{height:215px}}
</style><div class="brand"><strong>Ruang Citra</strong><span>Informatika UMM · CIFAKE</span></div>""")
page = st.segmented_control("Halaman", ["Inspeksi gambar", "Hasil eksperimen"], default="Inspeksi gambar", label_visibility="collapsed")
if page == "Hasil eksperimen":
    st.title("Hasil eksperimen")
    evaluation()
else:
    st.title("Inspeksi gambar")
    st.write("Bandingkan prediksi gambar asli dan buatan AI dengan label pada dataset CIFAKE.")
    inspect_image()
st.divider()
st.caption("Ahmad Hamdan Hamidiy & Asfa Ahmad · Final Project Pembelajaran Mesin")
