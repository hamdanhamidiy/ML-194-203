"""Ruang Citra — Laporan Interaktif & Demo Klasifikasi Citra (CIFAKE).
Model CLIP ViT-B/32 + Linear SVM, embedding sampel, preprocessing, dan metrik asli tidak diubah.
"""
from decimal import Decimal, ROUND_HALF_UP
from html import escape
from pathlib import Path
import base64
import hashlib
import io
import json
import math

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
SAMPLES = ROOT / "samples"
MODELS = ROOT / "models"
RESULTS = ROOT / "results" / "hasil_4_skenario_corrected.csv"

DISPLAY = {"REAL": "Gambar fotografi asli (CIFAR-10)", "FAKE": "Gambar sintetis buatan AI (Stable Diffusion)"}
LABEL_ID = {"REAL": "Asli", "FAKE": "Sintetis"}
NAMES = {
    "resnet18_logreg": "ResNet-18 + Regresi Logistik",
    "resnet18_svm": "ResNet-18 + SVM Linear",
    "clip_logreg": "CLIP ViT-B/32 + Regresi Logistik",
    "clip_svm": "CLIP ViT-B/32 + SVM Linear",
}

st.set_page_config(
    page_title="Ruang Citra — Klasifikasi Citra Asli & Buatan AI",
    page_icon="◈",
    layout="wide",
)


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def _file_sig(rel_path: str) -> tuple[int, int]:
    st_info = (ROOT / rel_path).stat()
    return (st_info.st_mtime_ns, st_info.st_size)


@st.cache_data(show_spinner=False)
def _read_text_cached(rel_path: str, sig: tuple[int, int]) -> str:
    return (ROOT / rel_path).read_text(encoding="utf-8")


def read_text_asset(rel_path: str) -> str:
    return _read_text_cached(rel_path, _file_sig(rel_path))


@st.cache_data(show_spinner=False)
def _data_uri_cached(rel_path: str, mime: str, sig: tuple[int, int]) -> str:
    raw = (ROOT / rel_path).read_bytes()
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def data_uri(rel_path: str, mime: str) -> str:
    return _data_uri_cached(rel_path, mime, _file_sig(rel_path))


# Load unified Walton x Garcy editorial stylesheet
css_path = ASSETS / "style.css"
if css_path.is_file():
    st.html(f"<style>{read_text_asset('assets/style.css')}</style>")

# Core research & model integrity verification
required = [
    MODELS / "selected_model.json",
    MODELS / "clip_svm.joblib",
    SAMPLES / "index.json",
    SAMPLES / "features.npy",
    RESULTS,
    ROOT / "vision.py",
]
missing = [str(x.relative_to(ROOT)) for x in required if not x.is_file()]
if missing:
    st.error(
        "Paket UI belum digabungkan dengan repository asli. Berkas yang belum ada: "
        + ", ".join(missing)
    )
    st.stop()

CONFIG = json.loads((MODELS / "selected_model.json").read_text(encoding="utf-8"))
INDEX = json.loads((SAMPLES / "index.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(RESULTS)
if (
    CONFIG.get("model_key") != "clip_svm"
    or CONFIG.get("clip_variant") != "corrected"
    or CONFIG.get("label_map") != {"0": "REAL", "1": "FAKE"}
):
    st.error(
        "Metadata model tidak cocok dengan eksperimen CLIP + SVM corrected. Gunakan model asli."
    )
    st.stop()

chosen = DATA.set_index("scenario").loc[CONFIG["model_key"]]


@st.cache_resource
def classifier():
    return joblib.load(MODELS / "clip_svm.joblib")


@st.cache_resource
def encoder():
    from vision import load_visual

    return load_visual()


@st.cache_data
def sample_features():
    arr = np.load(SAMPLES / "features.npy", allow_pickle=False)
    if arr.shape != (len(INDEX), 512) or not np.isfinite(arr).all():
        raise ValueError("Cache fitur tidak sesuai dengan indeks sampel.")
    return arr


@st.cache_data(show_spinner=False)
def precompute_specimen_Evaluations():
    """Compute authentic predictions and SVM decision margins for the 8 cached CIFAKE specimens."""
    feats = sample_features()
    clf = classifier()
    preds = clf.predict(feats)
    scores = clf.decision_function(feats)
    out = []
    for idx, entry in enumerate(INDEX):
        pred_label = CONFIG["label_map"][str(int(preds[idx]))]
        out.append(
            {
                "idx": idx,
                "num": f"{idx + 1:02d}",
                "file": entry["file"],
                "source": entry["source"],
                "truth": entry["label"],
                "pred": pred_label,
                "score": float(scores[idx]),
                "correct": pred_label == entry["label"],
            }
        )
    return out


def extract(image):
    import torch

    visual, preprocess = encoder()
    with torch.inference_mode():
        return visual(preprocess(image).unsqueeze(0)).float().cpu().numpy()


def classify(vec):
    clf = classifier()
    return (
        CONFIG["label_map"][str(int(clf.predict(vec)[0]))],
        float(clf.decision_function(vec)[0]),
    )


def pct(v) -> str:
    return f"{(Decimal(str(v)) * 100).quantize(Decimal('.01'), rounding=ROUND_HALF_UP)}%"


def pct_float(v) -> float:
    return float((Decimal(str(v)) * 100).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))


def mount_motion_runtime() -> None:
    runtime_path = ASSETS / "motion_runtime.html"
    if runtime_path.is_file():
        components.html(read_text_asset("assets/motion_runtime.html"), height=0, scrolling=False)


def scroll_motion_hero() -> None:
    scene_path = ASSETS / "scroll_motion.html"
    if not scene_path.is_file() or not INDEX:
        return

    def build_col(indices, themes):
        out = []
        for idx, theme in zip(indices, themes):
            item = INDEX[idx % len(INDEX)]
            label = escape(LABEL_ID[item["label"]])
            img_uri = data_uri(f"samples/{item['file']}", "image/jpeg")
            cls = f"rc-k-card {theme}".strip()
            out.append(
                f'<figure class="{cls}">'
                f'<img src="{img_uri}" alt="CIFAKE {label}">'
                f"<figcaption><span>{(idx % len(INDEX)) + 1:02d}</span><span>{label.upper()}</span></figcaption>"
                f"</figure>"
            )
        return "".join(out)

    col_a = build_col([0, 4, 2, 6, 1], ["", "dark", "cobalt", "", "dark"])
    col_b = build_col([5, 1, 7, 3, 4], ["cobalt", "", "dark", "", "cobalt"])
    col_c = build_col([2, 6, 0, 5, 3], ["dark", "", "", "cobalt", "dark"])

    markup = (
        read_text_asset("assets/scroll_motion.html")
        .replace("__COL_A__", col_a)
        .replace("__COL_B__", col_b)
        .replace("__COL_C__", col_c)
    )
    st.html(markup)


def research_ticker() -> None:
    """Subtle rolling editorial ticker summarizing authentic research facts."""
    items = [
        "DATASET CIFAKE · 22.000 CITRA RGB (32 × 32 PX)",
        "FROZEN ENCODER: RESNET-18 VS CLIP ViT-B/32 (512 DIMENSI)",
        f"MACRO-F1 VALIDASI TERPILIH: {pct(chosen.val_macro_f1).replace('.', ',')}",
        f"AKURASI UJI: {pct(chosen.test_accuracy).replace('.', ',')} (3.761 / 4.000 BENAR)",
        "LONJAKAN REPRESENTASI CLIP: +4,55 HINGGA +4,60 POIN PERSENTASE",
    ]
    doubled = items + items
    pills = "".join(
        f'<span><i class="rc-ticker-dot" aria-hidden="true"></i>{escape(txt)}</span>'
        for txt in doubled
    )
    html(f'<div class="rc-ticker-wrap" aria-hidden="true"><div class="rc-ticker-track">{pills}</div></div>')


def rolling_specimen_track() -> None:
    """Garcy Studio-inspired scroll-driven horizontal rolling track of the 8 CIFAKE test specimens."""
    evals = precompute_specimen_Evaluations()
    cards = []
    for sp in evals:
        img_uri = data_uri(f"samples/{sp['file']}", "image/jpeg")
        truth_lbl = LABEL_ID[sp["truth"]]
        is_fake = sp["truth"] == "FAKE"
        dark_cls = "dark" if sp["idx"] % 2 == 1 else ""
        tag_cls = "rc-roll-tag fake" if is_fake else "rc-roll-tag"
        status = "Sesuai" if sp["correct"] else "Kasus batas"
        cards.append(
            f'<article class="rc-roll-card {dark_cls}">'
            f'<img src="{img_uri}" alt="Spesimen {sp["num"]} {escape(truth_lbl)}">'
            f'<div class="rc-roll-meta">'
            f'<span>{sp["num"]} · {escape(sp["source"])}</span>'
            f'<span class="{tag_cls}">{escape(truth_lbl.upper())}</span>'
            f"</div>"
            f'<div class="rc-roll-foot">'
            f'<span>Margin {sp["score"]:+.3f}</span>'
            f"<span>{status}</span>"
            f"</div>"
            f"</article>"
        )

    html(
        '<section class="rc-roll-shell rc-reveal" aria-label="Jejak bergulir delapan spesimen uji CIFAKE">'
        '<div class="rc-roll-head">'
        "<div>"
        '<span class="rc-kicker">GALERI SAMPEL BERGULIR · 8 SPESIMEN REPOSITORI</span>'
        "<h3>Jejak evaluasi pada koleksi uji <em>CIFAKE</em></h3>"
        "</div>"
        '<span class="rc-meta">GULIR HALAMAN UNTUK MENGGERAKKAN SAMPEL →</span>'
        "</div>"
        f'<div class="rc-roll-viewport"><div class="rc-roll-track">{"".join(cards)}</div></div>'
        "</section>"
    )


def motion_studio() -> None:
    """Scroll-driven & cursor-reactive HD research visualization stage."""
    studio_path = ASSETS / "motion_studio.html"
    if not studio_path.is_file():
        return

    video_uri = (
        data_uri("assets/editorial_motion.mp4", "video/mp4")
        if (ASSETS / "editorial_motion.mp4").is_file()
        else ""
    )
    poster_uri = (
        data_uri("assets/visual_poster.jpg", "image/jpeg")
        if (ASSETS / "visual_poster.jpg").is_file()
        else ""
    )

    markup = (
        read_text_asset("assets/motion_studio.html")
        .replace("__VIDEO__", video_uri)
        .replace("__POSTER__", poster_uri)
    )
    components.html(markup, height=528, scrolling=False)


def research_plate(rel_path: str, alt: str, left_cap: str, right_cap: str) -> None:
    if not (ROOT / rel_path).is_file():
        return
    uri = data_uri(rel_path, "image/png")
    html(
        f'<figure class="rc-plate-card rc-reveal rc-scroll-card">'
        f'<img src="{uri}" alt="{escape(alt)}">'
        f"<figcaption><span>{escape(left_cap)}</span><span>{escape(right_cap)}</span></figcaption>"
        f"</figure>"
    )


def stat(
    label: str,
    value: str,
    note: str,
    count_to: float | None = None,
    decimals: int = 0,
    suffix: str = "",
    thousands: bool = False,
) -> None:
    attrs = ""
    if count_to is not None:
        attrs = (
            f' data-count-to="{count_to}"'
            f' data-decimals="{decimals}"'
            f' data-suffix="{escape(suffix)}"'
            f' data-thousands="{"1" if thousands else "0"}"'
            f' data-final="{escape(value)}"'
        )
    html(
        f'<div class="rc-stat rc-reveal rc-scroll-card">'
        f'<div class="rc-label">{escape(label)}</div>'
        f"<strong{attrs}>{escape(value)}</strong>"
        f"<small>{escape(note)}</small>"
        f"</div>"
    )


def section(num: str, title: str, right: str = "Penelitian CIFAKE · 2026") -> None:
    html(
        f'<div class="rc-rule rc-reveal">'
        f'<span class="rc-kicker">{num} / {escape(title)}</span>'
        f'<span class="rc-meta">{escape(right)}</span>'
        f"</div>"
    )


def pipeline() -> None:
    icons = [
        '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.8"/><path d="m3 17 5.5-5.5 3.5 3.5 3-3 6 5"/>',
        '<rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 1v4m6-4v4M9 19v4m6-4v4M1 9h4m-4 6h4m14-6h4m-4 6h4"/>',
        '<path d="M4 6h16M4 12h11M4 18h16"/>',
        '<path d="m4 20 16-16M7 7h3m-1.5-1.5v3m7.5 7.5h3m-1.5-1.5v3"/>',
    ]
    stages = [
        ("01", "Citra masukan", "Spesimen uji CIFAKE 32×32 px atau unggahan citra JPG & PNG."),
        ("02", "Ekstraktor visual", "Cabang visual CLIP ViT-B/32 berbobot tetap (frozen encoder)."),
        ("03", "Vektor fitur", "Embedding 512 dimensi yang dinormalisasi StandardScaler."),
        ("04", "SVM linear", "Pemisahan hyperplane ASLI / SINTETIS pada C = 1,0."),
    ]
    cards = "".join(
        f'<div class="rc-step">'
        f'<div class="rc-step-top">'
        f'<span class="rc-step-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">{icon}</svg></span>'
        f'<span class="rc-label">{n}</span>'
        f"</div>"
        f"<b>{title}</b>"
        f"<p>{desc}</p>"
        f"</div>"
        for (n, title, desc), icon in zip(stages, icons)
    )
    html(f'<div class="rc-pipeline rc-reveal rc-scroll-card">{cards}</div>')


def page_heading(number: str, title: str, description: str) -> None:
    html(
        f'<header class="rc-pagehead rc-reveal">'
        f"<div>"
        f'<div class="rc-kicker">RUANG CITRA · DEMO PENELITIAN PEMBELAJARAN MESIN</div>'
        f"<h1>{escape(title)}</h1>"
        f"<p>{escape(description)}</p>"
        f"</div>"
        f'<div class="rc-page-index"><b>{number}</b>/ 04 · CIFAKE</div>'
        f"</header>"
    )


def panel_heading(title: str, tag: str) -> None:
    html(f'<div class="rc-panel-title"><b>{escape(title)}</b><span>{escape(tag)}</span></div>')


def preview(image: Image.Image, name: str, pixelated: bool) -> None:
    thumb = image.copy()
    thumb.thumbnail((900, 650))
    buf = io.BytesIO()
    thumb.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    html(
        f'<figure class="rc-viewer">'
        f'<div class="rc-canvas">'
        f'<img class="{"pixel" if pixelated else "photo"}" alt="Pratinjau gambar" src="data:image/png;base64,{encoded}">'
        f"</div>"
        f"<figcaption><strong>{escape(name)}</strong><span>{image.width} × {image.height} px · RGB</span></figcaption>"
        f"</figure>"
    )


def finding(result, item) -> None:
    label, score = result
    pos_pct = 50.0 + math.tanh(score / 2.2) * 44.0
    html(
        f'<div class="rc-reading {"fake" if label == "FAKE" else "real"}">'
        f'<div class="rc-label">HASIL / PREDIKSI MODEL</div>'
        f"<h2>{LABEL_ID[label].upper()}</h2>"
        f'<div class="rc-reading-sub">{DISPLAY[label]}</div>'
        f'<div class="rc-score"><span>Margin keputusan SVM</span><b>{score:+.3f}</b></div>'
        f'<div class="rc-margin-gauge" aria-label="Posisi relatif margin SVM terhadap batas nol">'
        f'<div class="rc-margin-track">'
        f'<div class="rc-margin-zero"></div>'
        f'<div class="rc-margin-dot" style="left:{pos_pct:.1f}%"></div>'
        f"</div>"
        f'<div class="rc-margin-scale"><span>← ASLI (−)</span><span>0.00</span><span>(+) SINTETIS →</span></div>'
        f"</div>"
        f"</div>"
    )
    if item:
        truth = item["label"]
        st.write(
            f"Label data: **{LABEL_ID[truth]}** · "
            + ("prediksi sesuai" if truth == label else "prediksi berbeda (kasus batas)")
        )
    st.caption(
        "Skor negatif mengarah ke kelas asli; skor positif ke kelas sintetis. Margin SVM bukan nilai probabilitas."
    )


def idle_visual() -> None:
    pixels = "".join(
        f'<rect x="{14 + c * 11}" y="{36 + r * 11}" width="9" height="9" rx="1.5" '
        f'fill="{["#1F40D6", "#9EAFF0", "#D5D8DC", "#141618"][(r * 7 + c * 3) % 4]}"/>'
        for r in range(4)
        for c in range(4)
    )
    nodes = "".join(
        f'<circle class="node" cx="{110 + c * 10}" cy="{34 + r * 12}" r="3" '
        f'fill="{("#1F40D6" if (c + r) % 3 else "#9EAFF0")}"/>'
        for r in range(4)
        for c in range(3)
    )
    html(
        '<div class="rc-idle">'
        '<svg viewBox="0 0 244 105" role="img" aria-label="Ilustrasi piksel, vektor fitur visual dan batas klasifikasi SVM">'
        '<g fill="none" stroke="#C8C6BE">'
        '<rect x="7" y="27" width="58" height="58" rx="6"/>'
        '<rect x="101" y="26" width="43" height="58" rx="6"/>'
        '<rect x="177" y="26" width="60" height="58" rx="6"/>'
        "</g>"
        + pixels
        + nodes
        + '<g fill="none" stroke="#1F40D6" stroke-width="1.3">'
        '<path class="signal" d="M65 56H100M144 56h33"/>'
        '<path d="m94 52 6 4-6 4m77-8 6 4-6 4M186 76l42-42"/>'
        "</g>"
        '<g fill="#18684E"><circle cx="190" cy="40" r="3"/><circle cx="200" cy="48" r="3"/><circle cx="192" cy="54" r="3"/></g>'
        '<g fill="#B83B24"><circle cx="224" cy="62" r="3"/><circle cx="214" cy="70" r="3"/><circle cx="227" cy="73" r="3"/></g>'
        '<g fill="#6F737A" font-size="7" font-family="monospace" text-anchor="middle">'
        '<text x="36" y="17">PIKSEL</text><text x="122" y="17">VEKTOR FITUR</text><text x="207" y="17">SVM</text>'
        '<text x="36" y="98">CITRA</text><text x="122" y="98">512 FITUR</text><text x="207" y="98">ASLI / SINTETIS</text>'
        "</g></svg>"
        "<strong>Siap dianalisis</strong>"
        "<p>Tekan tombol prediksi untuk menghitung klasifikasi dan skor margin SVM secara langsung.</p>"
        "</div>"
    )


def overview() -> None:
    scroll_motion_hero()
    research_ticker()

    section("01", "Ringkasan temuan utama", "Evaluasi Data Uji · 4.000 Citra")
    a, b, c = st.columns(3, gap="medium")
    with a:
        stat(
            "Akurasi pengujian",
            pct(chosen.test_accuracy).replace(".", ","),
            "Model terpilih · 3.761 benar dari 4.000 citra uji",
            count_to=pct_float(chosen.test_accuracy),
            decimals=2,
            suffix="%",
        )
    with b:
        stat(
            "Macro-F1 validasi",
            pct(chosen.val_macro_f1).replace(".", ","),
            "Dasar pemilihan model terbaik (S4: CLIP + SVM)",
            count_to=pct_float(chosen.val_macro_f1),
            decimals=2,
            suffix="%",
        )
    with c:
        stat(
            "Jumlah data penelitian",
            "22.000",
            "16.000 latih · 2.000 validasi · 4.000 pengujian",
            count_to=22000,
            thousands=True,
        )

    section("02", "Visualisasi perbandingan & temuan", "CIFAKE · Asli vs Sintetis")
    motion_studio()
    rolling_specimen_track()

    section("03", "Dari piksel ke prediksi", "Alur Inferensi Model")
    pipeline()

    section("04", "Konteks & ruang lingkup penelitian", "Catatan Ilmiah")
    html(
        '<div class="rc-editorial-note rc-reveal rc-scroll-card">'
        "<div>"
        '<div class="rc-label" style="margin-bottom:8px">INTISARI EKSPERIMEN</div>'
        "<h3>Mengapa representasi visual CLIP mengungguli ResNet-18?</h3>"
        "<p>Pergantian ekstraktor fitur dari ResNet-18 (pra-latih ImageNet) ke CLIP ViT-B/32 meningkatkan Macro-F1 sebesar <strong>4,55–4,60 poin persentase</strong> pada data uji yang sama. Seluruh bobot encoder dibekukan tanpa pelatihan ulang; peningkatan performa berasal murni dari kualitas ruang fitur visual 512 dimensi.</p>"
        "</div>"
        '<div class="rc-scope-box">'
        '<span class="rc-label">BATAS PROTOTIPE DEMO</span>'
        "<p>Aplikasi ini mendemonstrasikan hasil penelitian pada dataset CIFAKE (32 × 32 piksel, CIFAR-10 & Stable Diffusion 1.4) dan bukan alat verifikasi forensik universal.</p>"
        "</div>"
        "</div>"
    )


def _select_specimen(idx: int) -> None:
    st.session_state.selected_specimen = idx


def analysis() -> None:
    page_heading(
        "02",
        "Demo analisis gambar",
        "Uji langsung pengklasifikasi CLIP ViT-B/32 + SVM linear menggunakan delapan spesimen uji CIFAKE atau unggahan citra JPG/PNG Anda sendiri.",
    )
    source = st.radio(
        "Sumber gambar",
        ["Koleksi CIFAKE", "Gambar sendiri"],
        horizontal=True,
        key="source",
    )
    library, viewer, output = st.columns([1.14, 1.08, 1.0], gap="medium")
    item = None
    image = None
    name = ""
    fingerprint = None
    i = 0

    with library:
        with st.container(border=True, key="studio_library"):
            panel_heading(
                "Koleksi spesimen uji" if source == "Koleksi CIFAKE" else "Unggah gambar baru",
                "01 / MASUKAN",
            )
            if source == "Koleksi CIFAKE":
                if "selected_specimen" not in st.session_state:
                    st.session_state.selected_specimen = min(1, len(INDEX) - 1)
                i = int(st.session_state.selected_specimen) % len(INDEX)

                for row_start in range(0, len(INDEX), 4):
                    row_cols = st.columns(4, gap="small")
                    for offset, col in enumerate(row_cols):
                        idx = row_start + offset
                        if idx >= len(INDEX):
                            continue
                        entry = INDEX[idx]
                        is_sel = idx == i
                        img_uri = data_uri(f"samples/{entry['file']}", "image/jpeg")
                        lbl = LABEL_ID[entry["label"]]
                        with col:
                            html(
                                f'<div class="rc-spec-card {"active" if is_sel else ""}" data-spec-idx="{idx}" role="button" tabindex="0" aria-label="Pilih spesimen {idx + 1:02d} {escape(lbl)}">'
                                f'<div class="rc-spec-thumb">'
                                f'<img src="{img_uri}" alt="Spesimen {idx + 1:02d} {escape(lbl)}">'
                                f'<span class="rc-spec-badge">{idx + 1:02d}</span>'
                                f"</div></div>"
                            )
                            st.button(
                                lbl,
                                key=f"spec_btn_{idx}",
                                type="primary" if is_sel else "secondary",
                                width="stretch",
                                on_click=_select_specimen,
                                args=(idx,),
                            )

                item = INDEX[i]
                name = item["source"]
                fingerprint = f"cifake:{i}"
                with Image.open(SAMPLES / item["file"]) as raw:
                    image = raw.convert("RGB")
                html(
                    f'<div class="rc-spec-summary">'
                    f'<span><strong>Spesimen {i + 1:02d}</strong> · {escape(LABEL_ID[item["label"]])}</span>'
                    f"<span>{escape(name)} · 32×32</span>"
                    f"</div>"
                )
                st.caption("Klik gambar atau label kartu untuk memilih spesimen, lalu tekan Jalankan prediksi.")
            else:
                upload = st.file_uploader(
                    "Pilih berkas JPG atau PNG",
                    type=["jpg", "jpeg", "png"],
                    help="Maksimal 10 MB dan 20 megapiksel.",
                    key="studio_upload",
                )
                if upload is not None:
                    try:
                        if upload.size > 10 * 1024 * 1024:
                            raise ValueError("Berkas lebih dari 10 MB.")
                        with Image.open(upload) as raw:
                            if raw.width * raw.height > 20_000_000:
                                raise ValueError("Ukuran lebih dari 20 megapiksel.")
                            image = ImageOps.exif_transpose(raw).convert("RGB")
                        name = upload.name
                        fingerprint = hashlib.sha256(upload.getbuffer()).hexdigest()
                    except (OSError, ValueError, Image.DecompressionBombError) as exc:
                        st.error(f"Gambar tidak dapat dibaca: {exc}")
                st.caption(
                    "Mode ini menjalankan preprocessing OpenCLIP, mengekstrak vektor fitur 512-D, lalu mengklasifikasikannya dengan StandardScaler + Linear SVM."
                )

    with viewer:
        with st.container(border=True, key="studio_preview"):
            panel_heading("Pratinjau citra", "02 / PRATINJAU")
            if image is not None:
                preview(image, name, item is not None)
            else:
                html(
                    '<div class="rc-idle" style="min-height:292px;display:grid;place-items:center;text-align:center">'
                    '<div><svg viewBox="0 0 80 80" style="width:58px;margin:auto" fill="none" stroke="#6F737A" stroke-width="1.5">'
                    '<rect x="12" y="12" width="56" height="56" rx="8"/><circle cx="28" cy="29" r="5.5"/><path d="m12 58 19-20 11 11 9-9 17 18"/>'
                    "</svg><strong>Menunggu berkas gambar</strong><p>Unggah berkas JPG atau PNG untuk menampilkan pratinjau optik.</p></div></div>"
                )

    with output:
        with st.container(border=True, key="studio_result"):
            panel_heading("Keputusan model", "03 / KLASIFIKASI")
            html('<div class="rc-kicker" style="margin-bottom:10px">CLIP ViT-B/32 + SVM LINEAR</div>')
            if st.button(
                "Jalankan prediksi ↗",
                type="primary",
                width="stretch",
                disabled=image is None,
                key="run_prediction",
            ):
                st.session_state.pop("last_result", None)
                try:
                    with st.spinner(
                        "Mengambil vektor fitur dan menghitung margin SVM…"
                        if item is not None
                        else "Mengekstrak embedding CLIP 512-D dan menjalankan SVM…"
                    ):
                        vec = sample_features()[i : i + 1] if item is not None else extract(image)
                        st.session_state.last_result = (fingerprint, classify(vec))
                except Exception as exc:
                    st.error("Analisis gagal dijalankan. Periksa model, fitur tersimpan, atau unduhan bobot CLIP.")
                    with st.expander("Detail teknis"):
                        st.code(str(exc))

            saved = st.session_state.get("last_result")
            if image is not None and saved and saved[0] == fingerprint:
                finding(saved[1], item)
            else:
                idle_visual()

            st.caption(
                "Jalur fitur: embedding 512-D tersimpan dari eksperimen."
                if item is not None
                else "Jalur fitur: ekstraksi langsung melalui cabang visual OpenAI CLIP ViT-B/32."
            )

    section("02", "Tahapan pemrosesan model", "Arsitektur Inferensi")
    pipeline()
    st.caption(
        "Catatan ilmiah: Generalisasi model di luar distribusi CIFAKE belum divalidasi. Skor margin menunjukkan jarak terhadap hyperplane SVM, bukan probabilitas keaslian."
    )


def evaluation() -> None:
    page_heading(
        "03",
        "Hasil eksperimen",
        "Perbandingan empiris empat skenario pada pembagian data CIFAKE yang identik. Pemilihan model dilakukan berdasarkan Macro-F1 validasi.",
    )
    a, b, c = st.columns(3, gap="medium")
    with a:
        stat(
            "Macro-F1 pengujian",
            pct(chosen.test_macro_f1).replace(".", ","),
            "CLIP ViT-B/32 + Linear SVM pada 4.000 citra uji",
            count_to=pct_float(chosen.test_macro_f1),
            decimals=2,
            suffix="%",
        )
    with b:
        stat(
            "Prediksi benar",
            f"{int(chosen.tn + chosen.tp):,}".replace(",", "."),
            "Dari total 4.000 citra uji terpisah",
            count_to=int(chosen.tn + chosen.tp),
            thousands=True,
        )
    with c:
        stat(
            "Macro-F1 validasi",
            pct(chosen.val_macro_f1).replace(".", ","),
            "Skor validasi tertinggi di antara keempat skenario",
            count_to=pct_float(chosen.val_macro_f1),
            decimals=2,
            suffix="%",
        )

    section("01", "Perbandingan empat skenario", "Skala 0 – 100%")
    metric = st.radio(
        "Metrik evaluasi",
        ["Macro-F1 uji", "Macro-F1 validasi", "Akurasi uji"],
        horizontal=True,
        key="eval_metric",
    )
    field = {
        "Macro-F1 uji": "test_macro_f1",
        "Macro-F1 validasi": "val_macro_f1",
        "Akurasi uji": "test_accuracy",
    }[metric]

    bars = []
    for r in DATA.itertuples(index=False):
        v = float(getattr(r, field))
        badge = '<span class="rc-badge-selected">Model terpilih</span>' if r.scenario == CONFIG["model_key"] else ""
        bars.append(
            f'<div class="rc-bar-row">'
            f'<div class="rc-bar-head"><span>{NAMES[r.scenario]}{badge}</span><strong>{pct(v).replace(".", ",")}</strong></div>'
            f'<div class="rc-track"><div class="rc-fill {"clip" if r.backbone == "clip" else ""}" style="width:{100 * v:.3f}%"></div></div>'
            f"</div>"
        )
    html(f'<div class="rc-bars-card rc-reveal rc-scroll-card">{"".join(bars)}</div>')
    st.caption(
        "CLIP + Regresi Logistik memperoleh Macro-F1 uji sedikit lebih tinggi (94,07%), namun CLIP + SVM unggul pada set validasi (94,30%) sehingga ditetapkan sebagai model final sesuai protokol eksperimen."
    )

    table = DATA[
        ["scenario", "val_macro_f1", "test_macro_f1", "test_accuracy", "best_C", "train_seconds"]
    ].copy()
    table["scenario"] = table["scenario"].map(NAMES)
    for col in ["val_macro_f1", "test_macro_f1", "test_accuracy"]:
        table[col] = table[col].map(lambda x: pct(x).replace(".", ","))
    table["train_seconds"] = table["train_seconds"].round(2)
    table.columns = ["Skenario", "Macro-F1 Validasi", "Macro-F1 Uji", "Akurasi Uji", "C Terbaik", "Waktu Latih (detik)"]
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(
        "Waktu latih (detik) mengukur pelatihan pengklasifikasi linear pada vektor fitur yang telah diekstrak, bukan waktu inferensi per gambar."
    )

    section("02", "Matriks konfusi model terpilih (S4)", "4.000 Citra Uji")
    a, b = st.columns([1.08, 0.92], gap="large")
    with a:
        cells = [
            ("Aktual asli → Prediksi asli (TN)", chosen.tn, False),
            ("Aktual asli → Prediksi sintetis (FP)", chosen.fp, True),
            ("Aktual sintetis → Prediksi asli (FN)", chosen.fn, True),
            ("Aktual sintetis → Prediksi sintetis (TP)", chosen.tp, False),
        ]
        html(
            '<div class="rc-matrix rc-reveal rc-scroll-card">'
            + "".join(
                f'<div class="rc-cell {"err" if err else ""}"><strong>{int(v):,}'.replace(",", ".")
                + f"</strong><span>{label}</span></div>"
                for label, v, err in cells
            )
            + "</div>"
        )
    with b:
        html(
            f'<div class="rc-editorial-note rc-reveal rc-scroll-card" style="grid-template-columns:1fr;height:100%">'
            f'<div><div class="rc-label" style="margin-bottom:10px">INTERPRETASI KESALAHAN</div>'
            f"<p><strong>{int(chosen.fp)} positif palsu (FP)</strong> — citra fotografi CIFAR-10 yang diklasifikasikan sebagai sintetis.</p>"
            f'<p style="margin-top:10px"><strong>{int(chosen.fn)} negatif palsu (FN)</strong> — citra hasil Stable Diffusion 1.4 yang diklasifikasikan sebagai asli.</p>'
            f'<p style="margin-top:14px;color:var(--muted);font-size:13px">Distribusi kesalahan yang seimbang antara kedua kelas menunjukkan tidak adanya bias ekstrem ke salah satu kelas pada batas keputusan SVM.</p>'
            f"</div></div>"
        )
    st.caption(
        "Sumber data terverifikasi: results/hasil_4_skenario_corrected.csv · benih acak 42 · evaluasi data uji terpisah."
    )


def methodology() -> None:
    page_heading(
        "04",
        "Metodologi penelitian",
        "Desain eksperimen, komposisi kumpulan data CIFAKE, skema ekstraksi fitur berbobot tetap, serta batas validitas penelitian.",
    )

    section("01", "Kumpulan data & spesimen uji", "CIFAKE · 32 × 32 Piksel")
    research_plate(
        "assets/plate_comparison.png",
        "Lembar kontak delapan spesimen CIFAKE asli dan sintetis beserta skor margin SVM",
        "LEMBAR KONTAK 8 SPESIMEN KOLEKSI UJI REPOSITORI",
        "CIFAR-10 (ASLI) VS STABLE DIFFUSION 1.4 (SINTETIS)",
    )
    st.markdown(
        "Dataset **CIFAKE** memuat 120.000 citra RGB berukuran 32 × 32 piksel. Penelitian ini menggunakan subset seimbang sebanyak **22.000 citra** (50% citra fotografi alami dari CIFAR-10 dan 50% citra sintetis dari Stable Diffusion v1.4) yang dibagi secara konsisten untuk seluruh skenario."
    )
    st.dataframe(
        pd.DataFrame(
            {
                "Pembagian Data": ["Data Latih (Train)", "Data Validasi (Validation)", "Data Uji (Test)"],
                "Kelas Asli (CIFAR-10)": ["8.000", "1.000", "2.000"],
                "Kelas Sintetis (SD 1.4)": ["8.000", "1.000", "2.000"],
                "Total Citra": ["16.000", "2.000", "4.000"],
            }
        ),
        hide_index=True,
        width="stretch",
    )

    section("02", "Skema pembelajaran transfer", "Frozen Feature Extraction")
    research_plate(
        "assets/plate_architecture.png",
        "Diagram skema eksperimen empat skenario ResNet-18 dan CLIP ViT-B/32 berbobot tetap",
        "SKEMA EMPAT SKENARIO EKSPERIMEN · BOBOT ENCODER TETAP (512-D)",
        "PEMILIHAN HIPERPARAMETER C BERDASARKAN MACRO-F1 VALIDASI",
    )
    st.markdown(
        "Kedua model dasar (**ResNet-18** dan **OpenAI CLIP ViT-B/32** dengan aktivasi QuickGELU sesuai checkpoint asli) dioperasikan sebagai ekstraktor fitur berbobot tetap (*frozen encoder*) yang memetakan setiap citra ke vektor **512 dimensi**. `StandardScaler` disesuaikan hanya pada data latih masing-masing skenario untuk mencegah kebocoran data (*data leakage*), kemudian dievaluasi menggunakan Regresi Logistik dan Linear SVM pada kandidat $C \\in \\{0{,}01;\\; 0{,}1;\\; 1;\\; 10\\}$."
    )

    section("03", "Keterbatasan penelitian", "Validitas & Ruang Evaluasi")
    html(
        '<div class="rc-editorial-note rc-reveal rc-scroll-card" style="grid-template-columns:1fr">'
        "<div>"
        "<p>Eksperimen dievaluasi pada satu dataset beresolusi rendah (CIFAKE 32 × 32 piksel) dengan satu benih acak (seed 42) dan satu generator difusi (Stable Diffusion 1.4). Penelitian ini belum menguji ketahanan lintas generator modern beresolusi tinggi, kompresi media sosial, maupun kalibrasi probabilitas terpisah.</p>"
        "</div>"
        "</div>"
    )


# -----------------------------------------
# Navigation & App Shell
# -----------------------------------------
if "route" not in st.session_state:
    st.session_state.route = "Overview"


def navigate():
    if st.session_state.nav:
        st.session_state.route = st.session_state.nav


if st.session_state.get("nav") != st.session_state.route:
    st.session_state.nav = st.session_state.route

with st.container(
    key="editorial_nav",
    horizontal=True,
    horizontal_alignment="distribute",
    vertical_alignment="center",
    gap="small",
):
    st.html(
        '<div class="rc-nav-brand">'
        '<span class="rc-nav-mark" aria-hidden="true"></span>'
        '<span class="rc-nav-word">ruang.citra</span>'
        '<span class="rc-nav-sub">PROYEK AKHIR ML · UMM</span>'
        "</div>",
        width="content",
    )
    st.segmented_control(
        "Navigasi",
        ["Overview", "Analisis gambar", "Hasil eksperimen", "Metodologi"],
        format_func=lambda name: {
            "Overview": "Beranda",
            "Analisis gambar": "Analisis",
            "Hasil eksperimen": "Hasil eksperimen",
            "Metodologi": "Metodologi",
        }[name],
        key="nav",
        on_change=navigate,
        label_visibility="collapsed",
        width="content",
    )
    st.button(
        "Uji gambar ↗",
        type="primary",
        key="nav_launch",
        width="content",
        on_click=lambda: st.session_state.update(route="Analisis gambar"),
    )

{
    "Overview": overview,
    "Analisis gambar": analysis,
    "Hasil eksperimen": evaluation,
    "Metodologi": methodology,
}[st.session_state.route]()

html(
    '<footer class="rc-footer">'
    '<span class="rc-meta">Ahmad Hamdan Hamidiy &amp; Asfa Ahmad<br>Proyek Akhir Pembelajaran Mesin · Informatika UMM</span>'
    '<span class="rc-meta" style="text-align:right">RUANG.CITRA · DEMO PENELITIAN CIFAKE<br>CLIP ViT-B/32 + LINEAR SVM</span>'
    "</footer>"
)

mount_motion_runtime()
