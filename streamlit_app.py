"""Ruang Citra — Klasifikasi Citra Asli & Sintetis (CIFAKE).
Model CLIP ViT-B/32 + Linear SVM, embedding sampel, preprocessing, dan metrik asli tidak diubah.
"""
from decimal import Decimal, ROUND_HALF_UP
from html import escape
from pathlib import Path
import base64
import hashlib
import io
import json
import time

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

DISPLAY = {
    "REAL": "Fotografi alami CIFAR-10",
    "FAKE": "Sintetis Stable Diffusion 1.4",
}
LABEL_ID = {"REAL": "Asli", "FAKE": "Sintetis"}
NAMES = {
    "resnet18_logreg": "ResNet-18 + Regresi Logistik",
    "resnet18_svm": "ResNet-18 + Linear SVM",
    "clip_logreg": "CLIP ViT-B/32 + Regresi Logistik",
    "clip_svm": "CLIP ViT-B/32 + Linear SVM",
}

st.set_page_config(
    page_title="Ruang Citra — Klasifikasi Citra Asli & Sintetis",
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


css_path = ASSETS / "style.css"
if css_path.is_file():
    st.html(f"<style>{read_text_asset('assets/style.css')}</style>")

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
    st.error("Berkas repositori belum lengkap: " + ", ".join(missing))
    st.stop()

CONFIG = json.loads((MODELS / "selected_model.json").read_text(encoding="utf-8"))
INDEX = json.loads((SAMPLES / "index.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(RESULTS)
if (
    CONFIG.get("model_key") != "clip_svm"
    or CONFIG.get("clip_variant") != "corrected"
    or CONFIG.get("label_map") != {"0": "REAL", "1": "FAKE"}
):
    st.error("Metadata model tidak sesuai dengan eksperimen CLIP + SVM.")
    st.stop()

chosen = DATA.set_index("scenario").loc[CONFIG["model_key"]]
resnet_svm = DATA.set_index("scenario").loc["resnet18_svm"]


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
def precompute_specimen_evaluations():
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
    return f"{(Decimal(str(v)) * 100).quantize(Decimal('.01'), rounding=ROUND_HALF_UP)}%".replace(".", ",")


def pct_num(v) -> float:
    return float((Decimal(str(v)) * 100).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))


def margin_pos_pct(score: float) -> float:
    return max(5.0, min(95.0, 50.0 + (score / 3.5) * 44.0))


def go_to_route(route_name: str, specimen_idx: int | None = None, auto_eval: bool = False) -> None:
    st.session_state.route = route_name
    st.session_state.nav = route_name
    if specimen_idx is not None:
        st.session_state.source = "Koleksi CIFAKE"
        st.session_state.selected_specimen = int(specimen_idx)
        if auto_eval:
            vec = sample_features()[specimen_idx : specimen_idx + 1]
            st.session_state.last_result = (f"cifake:{specimen_idx}", classify(vec))


def mount_motion_runtime() -> None:
    runtime_path = ASSETS / "motion_runtime.html"
    if runtime_path.is_file():
        components.html(read_text_asset("assets/motion_runtime.html"), height=0, scrolling=False)


def section_head(num: str, title_plain: str, title_italic: str, right: str = "") -> None:
    html(
        f'<div class="rc-sec-head rc-fade">'
        f'<div class="rc-sec-head-left">'
        f'<span class="rc-index">{escape(num)}</span>'
        f'<h2>{escape(title_plain)} <em>{escape(title_italic)}</em></h2>'
        f"</div>"
        f'<span class="rc-meta">{escape(right)}</span>'
        f"</div>"
    )


def clean_pagehead(num: str, title_plain: str, title_italic: str, lead: str, desc: str) -> None:
    html(
        f'<header class="rc-clean-pagehead rc-anim">'
        f"<div>"
        f'<span class="rc-index">BAGIAN {escape(num)} / 04</span>'
        f'<h1><span class="rc-mask"><span>{escape(title_plain)} <em>{escape(title_italic)}</em></span></span></h1>'
        f"</div>"
        f'<div class="rc-pagehead-desc">'
        f'<div class="lead">{escape(lead)}</div>'
        f"<p>{escape(desc)}</p>"
        f"</div>"
        f"</header>"
    )


def research_ticker() -> None:
    items = [
        "STUDI KOMPARASI CIFAKE · 22.000 CITRA RGB",
        "FROZEN ENCODER: RESNET-18 VS CLIP ViT-B/32 (512-D)",
        f"MACRO-F1 VALIDASI TERPILIH: {pct(chosen.val_macro_f1)}",
        f"AKURASI DATA UJI: {pct(chosen.test_accuracy)} (3.761 / 4.000)",
        "REDUKSI KESALAHAN KLASIFIKASI: -43,5%",
    ]
    spans = "".join(
        f'<span><i class="rc-ticker-sq" aria-hidden="true"></i>{escape(t)}</span>'
        for t in (items + items)
    )
    html(f'<div class="rc-ticker" aria-hidden="true"><div class="rc-ticker-track">{spans}</div></div>')


# ==============================================================================
# PAGE 01: BERANDA — MONUMENT SLANTED HERO + GOLD FRONT HOVER SHOWCASE
# ==============================================================================
def hero_slanted() -> None:
    vid_uri = data_uri("assets/editorial_motion.mp4", "video/mp4") if (ASSETS / "editorial_motion.mp4").is_file() else ""
    poster_uri = data_uri("assets/visual_poster.jpg", "image/jpeg") if (ASSETS / "visual_poster.jpg").is_file() else ""
    vid_tag = (
        f'<video autoplay muted loop playsinline disablepictureinpicture disableremoteplayback preload="metadata" poster="{poster_uri}">'
        f'<source src="{vid_uri}" type="video/mp4"></video>'
        if vid_uri
        else f'<img src="{poster_uri}" alt="Visualisasi perbandingan CIFAKE" style="width:100%;display:block">'
    )

    html(
        f'<section class="rc-hero rc-anim" aria-label="Pengantar Ruang Citra">'
        f'<aside class="rc-hero-spine" aria-hidden="true">'
        f'<span class="rc-spine-mark"></span>'
        f'<span class="rc-spine-vert">RUANG.CITRA · STUDI CIFAKE</span>'
        f'<span>01</span>'
        f"</aside>"
        f'<div class="rc-hero-body">'
        f"<div>"
        f'<span class="rc-index">PROYEK AKHIR PEMBELAJARAN MESIN · UMM</span>'
        f'<h1 class="rc-hero-h1">'
        f'<span class="rc-mask"><span>Klasifikasi citra</span></span>'
        f'<span class="rc-mask"><span>asli &amp; <em>sintetis AI.</em></span></span>'
        f"</h1>"
        f'<p class="rc-hero-lead">Studi komparasi representasi visual frozen CLIP ViT-B/32 terhadap ResNet-18.</p>'
        f'<p class="rc-hero-note">Menguji pemisahan fotografi alami CIFAR-10 dari citra sintetis Stable Diffusion 1.4 menggunakan pengklasifikasi Linear SVM pada 22.000 sampel.</p>'
        f"</div>"
        f'<div class="rc-hero-stats">'
        f'<div class="rc-hero-stat">'
        f'<strong data-count-to="{pct_num(chosen.test_accuracy)}" data-decimals="2" data-suffix="%" data-final="{pct(chosen.test_accuracy)}">{pct(chosen.test_accuracy)}</strong>'
        f"<span>Akurasi Uji</span></div>"
        f'<div class="rc-hero-stat">'
        f'<strong data-count-to="{pct_num(chosen.val_macro_f1)}" data-decimals="2" data-suffix="%" data-final="{pct(chosen.val_macro_f1)}">{pct(chosen.val_macro_f1)}</strong>'
        f"<span>Validasi F1</span></div>"
        f'<div class="rc-hero-stat">'
        f'<strong data-count-to="22000" data-thousands="1" data-final="22.000">22.000</strong>'
        f"<span>Citra RGB</span></div>"
        f"</div>"
        f"</div>"
        f'<div class="rc-hero-facet-wrap">'
        f'<span class="rc-mon-stamp" aria-hidden="true">INFORMATIKA · 2026</span>'
        f'<div class="rc-hero-facet rc-curtain">'
        f'<div class="rc-hero-video-frame">{vid_tag}</div>'
        f"</div>"
        f"</div>"
        f"</section>"
    )


def _duo_panel_html(sp_a: dict, sp_b: dict, panel_idx: int, active: bool) -> str:
    uri_a = data_uri(f"samples/{sp_a['file']}", "image/jpeg")
    uri_b = data_uri(f"samples/{sp_b['file']}", "image/jpeg")

    def one_card(sp: dict, uri: str, dark: bool) -> str:
        is_fake = sp["truth"] == "FAKE"
        pill_cls = "rc-pill dark-fake" if (dark and is_fake) else ("rc-pill fake" if is_fake else "rc-pill real")
        lbl = f"#{sp['num']} · {LABEL_ID[sp['truth']].upper()}"
        status = f"Prediksi: {LABEL_ID[sp['pred']]}"
        return (
            f'<div class="rc-duo-card {"dark" if dark else ""}" data-jump-spec="{sp["idx"]}" title="Klik untuk menguji Spesimen {sp["num"]}">'
            f'<div class="rc-duo-head"><span class="{pill_cls}">{escape(lbl)}</span><span>{"CIFAR-10" if not is_fake else "SD v1.4"}</span></div>'
            f'<div class="rc-duo-visual">'
            f'<div class="rc-duo-thumb"><img src="{uri}" alt="Spesimen {sp["num"]}"></div>'
            f'<div class="rc-duo-score">'
            f"<small>MARGIN SVM</small>"
            f'<strong>{sp["score"]:+.3f}</strong>'
            f"<small>{escape(status)}</small>"
            f"</div></div></div>"
        )

    pos_a = margin_pos_pct(sp_a["score"])
    pos_b = margin_pos_pct(sp_b["score"])
    cls_a = "rc-plane-dot fake" if sp_a["truth"] == "FAKE" else "rc-plane-dot"
    cls_b = "rc-plane-dot fake" if sp_b["truth"] == "FAKE" else "rc-plane-dot"

    return (
        f'<div class="rc-gf-panel {"active" if active else ""}" data-gf-panel="{panel_idx}">'
        f'<div class="rc-duo">{one_card(sp_a, uri_a, False)}{one_card(sp_b, uri_b, True)}</div>'
        f'<div class="rc-plane">'
        f'<div class="rc-plane-labels"><span>POSISI HYPERPLANE SVM</span><span>BATAS KEPUTUSAN = 0,00</span></div>'
        f'<div class="rc-plane-track">'
        f'<div class="rc-plane-zero"></div>'
        f'<div class="{cls_a}" style="left:{pos_a:.1f}%">{sp_a["num"]}</div>'
        f'<div class="{cls_b}" style="left:{pos_b:.1f}%">{sp_b["num"]}</div>'
        f"</div>"
        f'<div class="rc-plane-labels"><span>← ASLI (−)</span><span>0,00</span><span>(+) SINTETIS →</span></div>'
        f"</div></div>"
    )


def goldfront_interactive_section() -> None:
    evals = precompute_specimen_evaluations()
    p0 = _duo_panel_html(evals[3], evals[4], 0, True)
    p1 = _duo_panel_html(evals[0], evals[6], 1, False)

    cards8, dots8 = [], []
    for sp in evals:
        uri = data_uri(f"samples/{sp['file']}", "image/jpeg")
        pos = margin_pos_pct(sp["score"])
        d_cls = "rc-plane-dot fake" if sp["truth"] == "FAKE" else "rc-plane-dot"
        dots8.append(f'<div class="{d_cls}" style="left:{pos:.1f}%">{sp["num"]}</div>')
        cards8.append(
            f'<div class="rc-mini8-card {"boundary" if not sp["correct"] else ""}" data-jump-spec="{sp["idx"]}">'
            f'<div class="rc-mini8-row"><span>#{sp["num"]}</span><span>{escape(LABEL_ID[sp["truth"]])}</span></div>'
            f'<img src="{uri}" alt="Spesimen {sp["num"]}">'
            f'<div class="rc-mini8-row"><span>SVM</span><strong>{sp["score"]:+.2f}</strong></div>'
            f"</div>"
        )
    p2 = (
        f'<div class="rc-gf-panel" data-gf-panel="2">'
        f'<div class="rc-mini8">{"".join(cards8)}</div>'
        f'<div class="rc-plane">'
        f'<div class="rc-plane-track"><div class="rc-plane-zero"></div>{"".join(dots8)}</div>'
        f'<div class="rc-plane-labels"><span>← ASLI KUAT</span><span>0,00</span><span>SINTETIS KUAT →</span></div>'
        f"</div></div>"
    )

    bb_items = []
    for r in DATA.itertuples(index=False):
        is_sel = r.scenario == CONFIG["model_key"]
        is_clip = r.backbone == "clip"
        bb_items.append(
            f'<div class="rc-bb-item {"featured" if is_sel else ""}">'
            f'<div class="rc-bb-head"><span>{escape(NAMES[r.scenario])}</span><strong>{pct(r.test_macro_f1)}</strong></div>'
            f'<div class="rc-bb-rail"><div class="rc-bb-bar-fill {"clip" if is_clip else ""}" style="width:{float(r.test_macro_f1) * 100:.2f}%"></div></div>'
            f"</div>"
        )
    p3 = f'<div class="rc-gf-panel" data-gf-panel="3"><div class="rc-bb-list">{"".join(bb_items)}</div></div>'

    topics = [
        (
            0,
            "01",
            "Kontras Asli vs Sintetis",
            "Vektor fitur CLIP memisahkan citra fotografi alami (−2,668) dan hasil Stable Diffusion (+3,034) sejauh 5,70 satuan pada sumbu SVM.",
            "Uji Spesimen Kontras →",
            "gf_bridge_0",
        ),
        (
            1,
            "02",
            "Analisis Kasus Batas",
            "Dua prediksi meleset pada sampel uji keduanya berada tepat di zona batas |margin| < 0,60 akibat resolusi rendah 32×32 piksel.",
            "Inspeksi Kasus Batas →",
            "gf_bridge_1",
        ),
        (
            2,
            "03",
            "Sebaran Margin 8 Spesimen",
            "Seluruh 6 prediksi tepat memiliki |margin| > 1,22. Klik kartu spesimen mana pun di kiri untuk langsung mengujinya.",
            "Buka Studio Uji →",
            "gf_bridge_2",
        ),
        (
            3,
            "04",
            "CLIP ViT-B/32 vs ResNet-18",
            "Tanpa melatih ulang bobot encoder, fitur visual CLIP memangkas kesalahan klasifikasi sebesar 43,5% dibanding ResNet-18.",
            "Lihat Hasil Lengkap →",
            "gf_bridge_3",
        ),
    ]

    rows_html = "".join(
        f'<button type="button" class="rc-gf-row {"active" if idx == 0 else ""}" '
        f'data-gf-idx="{idx}" data-desc="{escape(desc)}" data-cta-label="{escape(cta)}" data-bridge="{bridge}">'
        f'<span class="num">{num}</span>'
        f'<span class="ttl">{escape(ttl)}</span>'
        f'<span class="arr">→</span>'
        f"</button>"
        for idx, num, ttl, desc, cta, bridge in topics
    )

    html(
        f'<section class="rc-gf-showcase rc-fade" aria-label="Visualisasi perbandingan dan temuan">'
        f'<div class="rc-gf-stage">{p0}{p1}{p2}{p3}</div>'
        f'<div class="rc-gf-index-col">'
        f"<div>"
        f'<span class="rc-index" style="display:block;margin-bottom:12px">INDEKS TEMUAN INTERAKTIF</span>'
        f'<div class="rc-gf-list">{rows_html}</div>'
        f"</div>"
        f'<div class="rc-gf-caption-box">'
        f'<p class="rc-gf-desc" data-gf-desc>{escape(topics[0][3])}</p>'
        f'<button type="button" class="rc-gf-cta" data-gf-cta data-bridge="gf_bridge_0">'
        f'<i></i><span data-gf-cta-text>{escape(topics[0][4])}</span>'
        f"</button>"
        f"</div>"
        f"</div>"
        f"</section>"
    )

    with st.container(key="gf_bridge_wrap"):
        st.button("b0", key="gf_bridge_0", on_click=go_to_route, args=("Analisis gambar", 3, True))
        st.button("b1", key="gf_bridge_1", on_click=go_to_route, args=("Analisis gambar", 0, True))
        st.button("b2", key="gf_bridge_2", on_click=go_to_route, args=("Analisis gambar", 4, True))
        st.button("b3", key="gf_bridge_3", on_click=go_to_route, args=("Hasil eksperimen",))
        for s_idx in range(len(INDEX)):
            st.button(
                f"sj{s_idx}",
                key=f"gf_spec_jump_{s_idx}",
                on_click=go_to_route,
                args=("Analisis gambar", s_idx, True),
            )


def monument_specimen_gallery() -> None:
    evals = precompute_specimen_evaluations()
    cards = []
    for sp in evals:
        uri = data_uri(f"samples/{sp['file']}", "image/jpeg")
        cards.append(
            f'<article class="rc-mon-card" data-jump-spec="{sp["idx"]}">'
            f'<img src="{uri}" alt="Spesimen {sp["num"]}">'
            f'<div class="rc-mon-card-top"><span>Spesimen {sp["num"]}</span><span>{escape(LABEL_ID[sp["truth"]])}</span></div>'
            f'<div class="rc-mon-card-sub"><span>Margin {sp["score"]:+.2f}</span><span>{"Sesuai" if sp["correct"] else "Batas"}</span></div>'
            f"</article>"
        )

    html(
        f'<section class="rc-mon-gallery rc-fade" aria-label="Galeri spesimen uji">'
        f'<div class="rc-mon-left">'
        f"<div>"
        f'<span class="rc-index">KOLEKSI REPOSITORI</span>'
        f"<h3>Delapan spesimen <em>uji</em></h3>"
        f"<p>Meluncur mengikuti guliran halaman. Klik salah satu citra untuk menjalankan uji langsung.</p>"
        f"</div>"
        f'<span class="rc-meta">32 × 32 PX · RGB</span>'
        f"</div>"
        f'<div class="rc-mon-right"><div class="rc-mon-track">{"".join(cards)}</div></div>'
        f"</section>"
    )


def minimal_pipeline() -> None:
    steps = [
        ("01 / MASUKAN", "Citra RGB", "Sampel CIFAKE 32×32 px atau unggahan JPG/PNG (bicubic 224×224)."),
        ("02 / ENCODER", "CLIP ViT-B/32", "Ekstraksi visual berbobot tetap (frozen QuickGELU) tanpa fine-tuning."),
        ("03 / VEKTOR", "512 Dimensi", "Normalisasi fitur menggunakan parameter StandardScaler data latih."),
        ("04 / KEPUTUSAN", "Linear SVM", "Klasifikasi hyperplane C = 1,0 ke kelas Asli (−) atau Sintetis (+)."),
    ]
    items = "".join(
        f'<div class="rc-flow-item"><span>{escape(tag)}</span><b>{escape(ttl)}</b><p>{escape(desc)}</p></div>'
        for tag, ttl, desc in steps
    )
    html(f'<div class="rc-flow rc-fade">{items}</div>')


def overview() -> None:
    hero_slanted()
    research_ticker()

    section_head("01", "Perbandingan &", "temuan utama", "CIFAKE · ASLI VS SINTETIS")
    goldfront_interactive_section()

    section_head("02", "Galeri", "spesimen uji", "GULIR ATAU KLIK SAMPEL")
    monument_specimen_gallery()

    section_head("03", "Alur", "inferensi model", "CLIP ViT-B/32 + SVM")
    minimal_pipeline()


# ==============================================================================
# PAGE 02: UJI GAMBAR — LIVE OPTICAL VIT SCANNER & 3-STAGE LOADING CHOREOGRAPHY
# ==============================================================================
def _select_specimen(idx: int) -> None:
    st.session_state.selected_specimen = idx


def _preview_markup(image: Image.Image, name: str, pixelated: bool, scanning: bool = False) -> str:
    thumb = image.copy()
    thumb.thumbnail((900, 650))
    buf = io.BytesIO()
    thumb.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    dim = "32 × 32 px · Patch ViT" if pixelated else f"{image.width} × {image.height} px → 224 × 224"
    scan_cls = "scanning" if scanning else ""
    return (
        f'<figure class="rc-viewer {scan_cls}">'
        f'<div class="rc-canvas">'
        f'<div class="rc-reticle" aria-hidden="true"></div>'
        f'<div class="rc-canvas-stage">'
        f'<img class="{"pixel" if pixelated else "photo"}" alt="Pratinjau citra" src="data:image/png;base64,{encoded}">'
        f'<div class="rc-vit-overlay" aria-hidden="true"></div>'
        f'<div class="rc-laser-beam" aria-hidden="true"></div>'
        f"</div>"
        f"</div>"
        f"<figcaption><span>{escape(name)}</span><span>{escape(dim)}</span></figcaption>"
        f"</figure>"
    )


def _loader_card_markup(stage_idx: int, pct_val: int, title: str) -> str:
    s1_cls = "curr" if stage_idx == 1 else ("done" if stage_idx > 1 else "")
    s2_cls = "curr" if stage_idx == 2 else ("done" if stage_idx > 2 else "")
    s3_cls = "curr" if stage_idx == 3 else ""
    s1_tag = "PROSES" if stage_idx == 1 else ("SELESAI ✓" if stage_idx > 1 else "MENUNGGU")
    s2_tag = "PROSES" if stage_idx == 2 else ("SELESAI ✓" if stage_idx > 2 else "MENUNGGU")
    s3_tag = "PROSES" if stage_idx == 3 else "MENUNGGU"
    waves = "".join("<span></span>" for _ in range(16))
    return (
        f'<div class="rc-loader-card" role="status" aria-live="polite">'
        f'<div class="rc-loader-top"><span class="rc-loader-pulse"><i></i>INFERENSI AKTIF</span><span>{pct_val}%</span></div>'
        f'<div class="rc-loader-title">{escape(title)}</div>'
        f'<div class="rc-wave-bars" aria-hidden="true">{waves}</div>'
        f'<div class="rc-loader-bar"><i style="width:{pct_val}%"></i></div>'
        f'<div class="rc-loader-steps">'
        f'<div class="rc-l-step {s1_cls}"><span>01 · Pemetaan Patch ViT-B/32</span><span>{s1_tag}</span></div>'
        f'<div class="rc-l-step {s2_cls}"><span>02 · Normalisasi Vektor 512-D</span><span>{s2_tag}</span></div>'
        f'<div class="rc-l-step {s3_cls}"><span>03 · Evaluasi Hyperplane SVM</span><span>{s3_tag}</span></div>'
        f"</div></div>"
    )


def finding_markup(result) -> str:
    label, score = result
    pos_pct = margin_pos_pct(score)
    final_str = f"{score:+.3f}"
    return (
        f'<div class="rc-verdict {"fake" if label == "FAKE" else ""}">'
        f'<span class="rc-index">PREDIKSI MODEL</span>'
        f"<h2>{escape(LABEL_ID[label])}</h2>"
        f'<span style="font-size:13px;color:var(--ink-2)">{escape(DISPLAY[label])}</span>'
        f'<div class="rc-verdict-row"><span>MARGIN SVM</span>'
        f'<b data-score-to="{score:.4f}" data-final="{final_str}">{final_str}</b></div>'
        f'<div class="rc-plane-track" style="margin:12px 0 8px">'
        f'<div class="rc-plane-zero"></div>'
        f'<div class="rc-verdict-dot" data-target-left="{pos_pct:.1f}%" style="left:{pos_pct:.1f}%"></div>'
        f"</div>"
        f'<div class="rc-plane-labels"><span>← ASLI (−)</span><span>0,00</span><span>(+) SINTETIS →</span></div>'
        f"</div>"
    )


def analysis() -> None:
    clean_pagehead(
        "02",
        "Uji & analisis",
        "citra",
        "Demonstrasi inferensi model secara langsung.",
        "Pilih salah satu spesimen uji CIFAKE atau unggah berkas JPG/PNG untuk memindai fitur visual 512-D dan menghitung margin Linear SVM.",
    )

    source = st.radio(
        "Sumber gambar",
        ["Koleksi CIFAKE", "Gambar sendiri"],
        format_func=lambda s: "Sampel CIFAKE" if s == "Koleksi CIFAKE" else "Unggah Gambar",
        horizontal=True,
        key="source",
        label_visibility="collapsed",
    )

    col_in, col_view, col_out = st.columns([1.12, 1.04, 1.0], gap="medium")
    item = None
    image = None
    name = ""
    fingerprint = None
    i = 0

    with col_in:
        with st.container(border=True, key="studio_library"):
            html(
                f'<div class="rc-pane-head"><b>{"Pilih spesimen" if source == "Koleksi CIFAKE" else "Unggah berkas"}</b>'
                f'<span class="rc-index">01</span></div>'
            )
            if source == "Koleksi CIFAKE":
                if "selected_specimen" not in st.session_state:
                    st.session_state.selected_specimen = 3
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
                                f'<div class="rc-spec-card {"active" if is_sel else ""}" data-spec-idx="{idx}" role="button" tabindex="0">'
                                f'<div class="rc-spec-thumb">'
                                f'<img src="{img_uri}" alt="Spesimen {idx + 1:02d}">'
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
            else:
                upload = st.file_uploader(
                    "JPG atau PNG (maks. 10 MB)",
                    type=["jpg", "jpeg", "png"],
                    key="studio_upload",
                )
                if upload is not None:
                    try:
                        if upload.size > 10 * 1024 * 1024:
                            raise ValueError("Berkas melebihi 10 MB.")
                        with Image.open(upload) as raw:
                            if raw.width * raw.height > 20_000_000:
                                raise ValueError("Resolusi melebihi 20 MP.")
                            image = ImageOps.exif_transpose(raw).convert("RGB")
                        name = upload.name
                        fingerprint = hashlib.sha256(upload.getbuffer()).hexdigest()
                    except (OSError, ValueError, Image.DecompressionBombError) as exc:
                        st.error(f"Berkas tidak valid: {exc}")

    with col_view:
        with st.container(border=True, key="studio_preview"):
            html('<div class="rc-pane-head"><b>Pratinjau optik</b><span class="rc-index">02</span></div>')
            preview_slot = st.empty()
            if image is not None:
                preview_slot.markdown(_preview_markup(image, name, item is not None, scanning=False), unsafe_allow_html=True)
            else:
                preview_slot.markdown(
                    '<div style="height:294px;display:grid;place-items:center;background:var(--bg);border:1px solid var(--line);color:var(--muted);font-size:13px">'
                    "Unggah gambar untuk melihat pratinjau"
                    "</div>",
                    unsafe_allow_html=True,
                )

    with col_out:
        with st.container(border=True, key="studio_result"):
            html('<div class="rc-pane-head"><b>Hasil klasifikasi</b><span class="rc-index">03</span></div>')
            clicked = st.button(
                "Jalankan prediksi →",
                type="primary",
                width="stretch",
                disabled=image is None,
                key="run_prediction",
            )
            result_slot = st.empty()
            caption_slot = st.empty()

            if clicked and image is not None:
                st.session_state.pop("last_result", None)
                try:
                    # Activate optical ViT patch laser scan on Panel 02 + 3-stage live inference telemetry on Panel 03
                    preview_slot.markdown(_preview_markup(image, name, item is not None, scanning=True), unsafe_allow_html=True)

                    result_slot.markdown(_loader_card_markup(1, 32, "Memetakan patch visual ViT…"), unsafe_allow_html=True)
                    time.sleep(0.24)

                    result_slot.markdown(_loader_card_markup(2, 68, "Mengekstrak vektor 512-D…"), unsafe_allow_html=True)
                    vec = sample_features()[i : i + 1] if item is not None else extract(image)
                    if item is not None:
                        time.sleep(0.24)

                    result_slot.markdown(_loader_card_markup(3, 94, "Menghitung margin SVM…"), unsafe_allow_html=True)
                    pred_res = classify(vec)
                    time.sleep(0.20)

                    st.session_state.last_result = (fingerprint, pred_res)
                    preview_slot.markdown(_preview_markup(image, name, item is not None, scanning=False), unsafe_allow_html=True)
                except Exception as exc:
                    preview_slot.markdown(_preview_markup(image, name, item is not None, scanning=False), unsafe_allow_html=True)
                    st.error("Gagal menjalankan model.")
                    with st.expander("Detail"):
                        st.code(str(exc))

            saved = st.session_state.get("last_result")
            if image is not None and saved and saved[0] == fingerprint:
                result_slot.markdown(finding_markup(saved[1]), unsafe_allow_html=True)
                if item:
                    truth = item["label"]
                    status = "Sesuai label asli" if truth == saved[1][0] else "Kasus batas (dekat 0,00)"
                    caption_slot.caption(f"Label dataset: **{LABEL_ID[truth]}** · {status}")
            else:
                result_slot.markdown(
                    '<div style="margin-top:12px;padding:24px 18px;background:var(--bg);border:1px solid var(--line);font-size:13px;color:var(--muted);line-height:1.6">'
                    "Tekan <strong style='color:var(--ink)'>Jalankan prediksi</strong> untuk memindai citra dan menghitung skor margin SVM."
                    "</div>",
                    unsafe_allow_html=True,
                )


# ==============================================================================
# PAGE 03: HASIL EKSPERIMEN
# ==============================================================================
def evaluation() -> None:
    clean_pagehead(
        "03",
        "Hasil",
        "eksperimen",
        "Komparasi empiris pada 4.000 citra pengujian.",
        "Empat skenario dievaluasi pada pembagian dataset identik dengan pemilihan hiperparameter berdasarkan Macro-F1 validasi.",
    )

    err_res = 4000 - int(resnet_svm.tn + resnet_svm.tp)
    err_clip = 4000 - int(chosen.tn + chosen.tp)
    drop = ((err_res - err_clip) / err_res) * 100.0
    html(
        f'<div class="rc-kpi-row rc-fade">'
        f'<div class="rc-kpi-box"><span class="rc-index">MACRO-F1 UJI (S4)</span>'
        f'<strong data-count-to="{pct_num(chosen.test_macro_f1)}" data-decimals="2" data-suffix="%" data-final="{pct(chosen.test_macro_f1)}">{pct(chosen.test_macro_f1)}</strong>'
        f"<small>3.761 benar dari 4.000 citra uji</small></div>"
        f'<div class="rc-kpi-box"><span class="rc-index">MACRO-F1 VALIDASI</span>'
        f'<strong data-count-to="{pct_num(chosen.val_macro_f1)}" data-decimals="2" data-suffix="%" data-final="{pct(chosen.val_macro_f1)}">{pct(chosen.val_macro_f1)}</strong>'
        f"<small>Skor tertinggi penentu model terpilih</small></div>"
        f'<div class="rc-kpi-box"><span class="rc-index">REDUKSI ERROR UJI</span>'
        f"<strong>-{drop:.1f}%".replace(".", ",") + "</strong>"
        f"<small>Kesalahan turun dari {err_res} ke {err_clip} citra</small></div>"
        f"</div>"
    )

    section_head("01", "Komparasi", "empat skenario", "SKALA 0 – 100%")
    metric = st.radio(
        "Metrik",
        ["Macro-F1 uji", "Macro-F1 validasi", "Akurasi uji"],
        horizontal=True,
        key="eval_metric",
        label_visibility="collapsed",
    )
    field = {
        "Macro-F1 uji": "test_macro_f1",
        "Macro-F1 validasi": "val_macro_f1",
        "Akurasi uji": "test_accuracy",
    }[metric]

    rows, trs = [], []
    for idx_r, r in enumerate(DATA.itertuples(index=False), start=1):
        v = float(getattr(r, field))
        sel = r.scenario == CONFIG["model_key"]
        is_clip = r.backbone == "clip"
        rows.append(
            f'<div class="rc-scen-item {"active" if sel else ""}">'
            f'<span class="rc-scen-num">0{idx_r}</span>'
            f'<div style="font-size:15px;font-weight:{"600" if sel else "500"}">{escape(NAMES[r.scenario])}'
            + (' <span class="rc-pill fake" style="margin-left:8px">TERPILIH</span>' if sel else "")
            + "</div>"
            f'<div class="rc-bb-rail"><div class="rc-scen-bar {"clip" if is_clip else ""}" style="width:{v * 100:.2f}%"></div></div>'
            f'<div class="rc-scen-score">{pct(v)}</div>'
            f"</div>"
        )
        trs.append(
            f'<tr class="{"sel" if sel else ""}">'
            f"<td>{escape(NAMES[r.scenario])}</td>"
            f"<td>{pct(r.val_macro_f1)}</td>"
            f"<td>{pct(r.test_macro_f1)}</td>"
            f"<td>{pct(r.test_accuracy)}</td>"
            f"<td>C = {r.best_C:g}</td>"
            f"</tr>"
        )

    html(f'<div class="rc-scen-list rc-fade">{"".join(rows)}</div>')
    html(
        '<div style="margin-top:14px;overflow-x:auto">'
        '<table class="rc-clean-table rc-fade">'
        "<thead><tr><th>Skenario</th><th>Validasi F1</th><th>Uji F1</th><th>Akurasi Uji</th><th>Regulasi</th></tr></thead>"
        f'<tbody>{"".join(trs)}</tbody></table></div>'
    )

    section_head("02", "Matriks", "konfusi (S4)", "4.000 CITRA UJI")
    c_left, c_right = st.columns([1.1, 0.9], gap="large")
    with c_left:
        tn, fp, fn, tp = int(chosen.tn), int(chosen.fp), int(chosen.fn), int(chosen.tp)
        cells = [
            ("TRUE NEGATIVE", tn, tn / 2000 * 100, "Asli terprediksi Asli (94,35%)", False),
            ("FALSE POSITIVE", fp, fp / 2000 * 100, "Asli terprediksi Sintetis (5,65%)", True),
            ("FALSE NEGATIVE", fn, fn / 2000 * 100, "Sintetis terprediksi Asli (6,30%)", True),
            ("TRUE POSITIVE", tp, tp / 2000 * 100, "Sintetis terprediksi Sintetis (93,70%)", False),
        ]
        cm_html = "".join(
            f'<div class="rc-cm-cell {"err" if err else ""}">'
            f'<span class="rc-index">{lbl}</span>'
            f'<strong data-count-to="{val}" data-thousands="1" data-final="{val:,}'.replace(",", ".") + f'">{val:,}'.replace(",", ".") + "</strong>"
            f'<div class="rc-cm-mini-rail"><div class="rc-cm-mini-fill" style="width:{max(4.0, rate):.1f}%"></div></div>'
            f'<span style="font-size:13px;color:var(--muted)">{desc}</span></div>'
            for lbl, val, rate, desc, err in cells
        )
        html(f'<div class="rc-cm-grid rc-fade">{cm_html}</div>')
    with c_right:
        html(
            f'<div style="background:var(--surface);border:1px solid var(--line-strong);padding:28px;height:100%;display:flex;flex-direction:column;justify-content:center;gap:12px" class="rc-fade">'
            f'<span class="rc-index">KESEIMBANGAN KELAS</span>'
            f'<h3 style="font-size:28px!important;line-height:1.12!important;margin:0!important">Distribusi kesalahan simetris <em>tanpa bias kelas.</em></h3>'
            f'<p style="font-size:14px;line-height:1.65;color:var(--ink-2);margin:0">Selisih kesalahan antara positif palsu ({fp}) dan negatif palsu ({fn}) hanya {abs(fn - fp)} citra dari total 4.000 sampel pengujian.</p>'
            f"</div>"
        )


# ==============================================================================
# PAGE 04: METODOLOGI
# ==============================================================================
def methodology() -> None:
    clean_pagehead(
        "04",
        "Metodologi",
        "penelitian",
        "Desain data, ekstraksi fitur, dan kontrol validitas.",
        "Menjaga perbandingan objektif antara arsitektur CNN ResNet-18 dan Vision Transformer multimodal CLIP ViT-B/32 berbobot tetap.",
    )

    section_head("01", "Kumpulan data", "CIFAKE", "22.000 CITRA · 32 × 32 PX")
    uri_comp = data_uri("assets/plate_comparison.png", "image/png")
    html(f'<figure class="rc-plate rc-curtain"><img src="{uri_comp}" alt="Delapan spesimen uji CIFAKE"></figure>')
    html(
        '<div style="margin-top:14px">'
        '<table class="rc-clean-table rc-fade">'
        "<thead><tr><th>Pembagian Set</th><th>Asli (CIFAR-10)</th><th>Sintetis (SD 1.4)</th><th>Total</th></tr></thead>"
        "<tbody>"
        "<tr><td>Data Latih</td><td>8.000</td><td>8.000</td><td>16.000</td></tr>"
        "<tr><td>Data Validasi</td><td>1.000</td><td>1.000</td><td>2.000</td></tr>"
        "<tr class='sel'><td>Data Uji</td><td>2.000</td><td>2.000</td><td>4.000</td></tr>"
        "</tbody></table></div>"
    )

    section_head("02", "Skema", "transfer learning", "FROZEN ENCODER · 512-D")
    uri_arch = data_uri("assets/plate_architecture.png", "image/png")
    html(f'<figure class="rc-plate rc-curtain"><img src="{uri_arch}" alt="Skema empat skenario eksperimen"></figure>')

    section_head("03", "Protokol &", "batas validitas", "KONTROL ILMIAH")
    steps = [
        ("01 / ENCODER", "QuickGELU Asli", "Menara visual OpenAI CLIP ViT-B/32 dijalankan sesuai aktivasi pra-latih tanpa menara teks."),
        ("02 / NORMALISASI", "Bebas Kebocoran", "StandardScaler hanya di-fit pada 16.000 data latih sebelum diterapkan ke validasi & uji."),
        ("03 / SELEKSI", "Validasi Macro-F1", "Pencarian C ∈ {0,01; 0,1; 1; 10} dipilih murni dari skor validasi tertinggi."),
        ("04 / LINGKUP", "Distribusi CIFAKE", "Dievaluasi pada resolusi 32×32 px (CIFAR-10 vs SD 1.4, seed 42)."),
    ]
    items = "".join(
        f'<div class="rc-flow-item"><span>{escape(tag)}</span><b>{escape(ttl)}</b><p>{escape(desc)}</p></div>'
        for tag, ttl, desc in steps
    )
    html(f'<div class="rc-flow rc-fade">{items}</div>')


# ==============================================================================
# NAVIGATION SHELL
# ==============================================================================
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
        '<div class="rc-brand">'
        '<span class="rc-brand-sq" aria-hidden="true"></span>'
        '<span class="rc-brand-title">Ruang Citra</span>'
        '<span class="rc-brand-sub">CIFAKE · UMM</span>'
        "</div>",
        width="content",
    )
    st.segmented_control(
        "Navigasi",
        ["Overview", "Analisis gambar", "Hasil eksperimen", "Metodologi"],
        format_func=lambda name: {
            "Overview": "Beranda",
            "Analisis gambar": "Uji Gambar",
            "Hasil eksperimen": "Hasil",
            "Metodologi": "Metodologi",
        }[name],
        key="nav",
        on_change=navigate,
        label_visibility="collapsed",
        width="content",
    )
    st.button(
        "Mulai Uji →",
        type="primary",
        key="nav_launch",
        width="content",
        on_click=go_to_route,
        args=("Analisis gambar",),
    )

{
    "Overview": overview,
    "Analisis gambar": analysis,
    "Hasil eksperimen": evaluation,
    "Metodologi": methodology,
}[st.session_state.route]()

html(
    '<footer class="rc-footer">'
    '<span class="rc-meta">Ahmad Hamdan Hamidiy &amp; Asfa Ahmad · Informatika UMM</span>'
    '<span class="rc-meta">Ruang Citra · CLIP ViT-B/32 + Linear SVM</span>'
    "</footer>"
)

mount_motion_runtime()
