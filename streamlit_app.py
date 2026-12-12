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

DISPLAY = {
    "REAL": "Fotografi objek alami (CIFAR-10 · 32×32 RGB)",
    "FAKE": "Citra sintetis hasil difusi laten (Stable Diffusion 1.4)",
}
LABEL_ID = {"REAL": "Asli", "FAKE": "Sintetis"}
NAMES = {
    "resnet18_logreg": "ResNet-18 + Regresi Logistik",
    "resnet18_svm": "ResNet-18 + SVM Linear",
    "clip_logreg": "CLIP ViT-B/32 + Regresi Logistik",
    "clip_svm": "CLIP ViT-B/32 + SVM Linear",
}

st.set_page_config(
    page_title="Ruang Citra — Klasifikasi Citra Asli & Sintetis (CIFAKE)",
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


# Load Gold Front x Monument architectural editorial stylesheet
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
resnet_svm_row = DATA.set_index("scenario").loc["resnet18_svm"]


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
    return f"{(Decimal(str(v)) * 100).quantize(Decimal('.01'), rounding=ROUND_HALF_UP)}%".replace(".", ",")


def margin_pos_pct(score: float) -> float:
    return max(5.0, min(95.0, 50.0 + (score / 3.5) * 44.0))


def margin_tier(score: float) -> str:
    mag = abs(score)
    if mag >= 1.5:
        return "Margin kuat (jauh dari batas 0,00)"
    if mag >= 0.65:
        return "Margin moderat"
    return "Zona batas (dekat hyperplane 0,00)"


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


def section_bar(num: str, title: str, right: str = "CIFAKE · 2026") -> None:
    html(
        f'<div class="rc-sec-bar">'
        f'<span class="rc-sec-num">{escape(num)}</span>'
        f'<h2 class="rc-sec-title">{escape(title)}</h2>'
        f'<span class="rc-meta">{escape(right)}</span>'
        f"</div>"
    )


def page_heading(number: str, eyebrow: str, title: str, lead: str, description: str) -> None:
    html(
        f'<header class="rc-pagehead">'
        f'<div class="rc-pagehead-left">'
        f'<span class="rc-eyebrow">{escape(eyebrow)}</span>'
        f"<h1>{escape(title)}</h1>"
        f"</div>"
        f'<div class="rc-pagehead-right">'
        f"<div>"
        f'<p class="rc-serif-lead" style="margin-bottom:8px">{escape(lead)}</p>'
        f"<p>{escape(description)}</p>"
        f"</div>"
        f'<div class="rc-pagehead-idx"><span>HALAMAN AKTIF</span><b>{escape(number)} / 04</b></div>'
        f"</div>"
        f"</header>"
    )


def kpi_grid(items: list[tuple[str, str, str, str]]) -> None:
    """Render 4-column architectural ruled KPI strip: (label, value, note, tone_class)."""
    cells = "".join(
        f'<div class="rc-kpi-cell">'
        f'<span class="rc-label">{escape(lbl)}</span>'
        f'<strong class="{escape(tone)}">{escape(val)}</strong>'
        f"<small>{escape(note)}</small>"
        f"</div>"
        for lbl, val, note, tone in items
    )
    html(f'<section class="rc-kpi-grid" aria-label="Ringkasan indikator utama">{cells}</section>')


def research_ticker() -> None:
    items = [
        "DATASET CIFAKE · 22.000 CITRA RGB (32 × 32 PX)",
        "FROZEN ENCODER: RESNET-18 VS CLIP ViT-B/32 (512 DIMENSI)",
        f"MACRO-F1 VALIDASI MODEL TERPILIH: {pct(chosen.val_macro_f1)}",
        f"AKURASI DATA UJI: {pct(chosen.test_accuracy)} (3.761 / 4.000 BENAR)",
        "PENURUNAN ERROR KLASIFIKASI: -43,5% DIBANDING RESNET-18",
    ]
    pills = "".join(
        f'<span><i class="rc-ticker-dot" aria-hidden="true"></i>{escape(txt)}</span>'
        for txt in (items + items)
    )
    html(f'<div class="rc-ticker-wrap" aria-hidden="true"><div class="rc-ticker-track">{pills}</div></div>')


def hero_monument() -> None:
    evals = precompute_specimen_evaluations()
    mini_cards = []
    for sp in evals:
        uri = data_uri(f"samples/{sp['file']}", "image/jpeg")
        is_fake = sp["truth"] == "FAKE"
        pill_cls = "rc-mini-pill fake" if is_fake else "rc-mini-pill"
        lbl_short = "AI" if is_fake else "ASLI"
        status_mark = "✓" if sp["correct"] else "!"
        mini_cards.append(
            f'<div class="rc-mini-spec">'
            f'<div class="rc-mini-top"><span>#{sp["num"]}</span><span class="{pill_cls}">{lbl_short}</span></div>'
            f'<img src="{uri}" alt="Spesimen {sp["num"]}">'
            f'<div class="rc-mini-top"><span class="rc-mini-score">{sp["score"]:+.2f}</span><span>{status_mark}</span></div>'
            f"</div>"
        )

    html(
        f'<section class="rc-hero-grid" aria-label="Pengantar penelitian Ruang Citra">'
        f'<div class="rc-hero-left">'
        f"<div>"
        f'<span class="rc-eyebrow">PROYEK AKHIR PEMBELAJARAN MESIN · INFORMATIKA UMM</span>'
        f'<h1 class="rc-hero-title">DETEKSI CITRA ASLI ATAU <span class="accent">SINTETIS.</span></h1>'
        f'<p class="rc-serif-lead">Studi komparasi representasi visual frozen ResNet-18 dan CLIP ViT-B/32 pada dataset CIFAKE.</p>'
        f'<p class="rc-hero-sub">Membandingkan kualitas fitur visual 512 dimensi tanpa pelatihan ulang bobot encoder untuk memisahkan fotografi alami <strong>CIFAR-10</strong> dari citra difusi laten <strong>Stable Diffusion 1.4</strong> menggunakan pengklasifikasi linear.</p>'
        f"</div>"
        f'<div class="rc-hero-meta-strip">'
        f'<div class="rc-hero-meta-cell"><span>MODEL TERPILIH (S4)</span><b>CLIP ViT-B/32 + SVM</b></div>'
        f'<div class="rc-hero-meta-cell"><span>AKURASI UJI (4.000 CITRA)</span><b>{pct(chosen.test_accuracy)}</b></div>'
        f'<div class="rc-hero-meta-cell"><span>LONJAKAN MACRO-F1 CLIP</span><b>+4,58 Poin %</b></div>'
        f"</div>"
        f"</div>"
        f'<div class="rc-hero-right">'
        f'<div class="rc-hero-board-head"><span>PAPAN KONTAK 8 SPESIMEN UJI REPOSITORI</span><span>32 × 32 PX · MARGIN SVM</span></div>'
        f'<div class="rc-hero-board-grid">{"".join(mini_cards)}</div>'
        f'<div class="rc-hero-board-foot">'
        f'<span>SKOR (−) → KELAS ASLI · SKOR (+) → KELAS SINTETIS</span>'
        f'<span>6/8 TEPAT · 2 KASUS BATAS</span>'
        f"</div>"
        f"</div>"
        f"</section>"
    )

    c1, c2, _ = st.columns([0.24, 0.24, 0.52], gap="small")
    with c1:
        st.button(
            "Buka Studio Uji Gambar →",
            type="primary",
            width="stretch",
            key="hero_cta_test",
            on_click=go_to_route,
            args=("Analisis gambar",),
        )
    with c2:
        st.button(
            "Lihat Hasil 4 Skenario",
            type="secondary",
            width="stretch",
            key="hero_cta_eval",
            on_click=go_to_route,
            args=("Hasil eksperimen",),
        )


def _set_sec02_mode(mode_idx: int) -> None:
    st.session_state.sec02_mode = mode_idx


def _render_pair_stage(sp_left: dict, sp_right: dict, stage_label: str, right_tag: str, axis_caption: str) -> None:
    uri_l = data_uri(f"samples/{sp_left['file']}", "image/jpeg")
    uri_r = data_uri(f"samples/{sp_right['file']}", "image/jpeg")

    def card_html(sp: dict, uri: str, dark: bool) -> str:
        truth_txt = LABEL_ID[sp["truth"]].upper()
        pred_txt = LABEL_ID[sp["pred"]].upper()
        tag_cls = "rc-tag warn" if not sp["correct"] else ("rc-tag fake" if sp["truth"] == "FAKE" else "rc-tag real")
        badge_txt = f"SPESIMEN {sp['num']} · {'KASUS BATAS' if not sp['correct'] else truth_txt}"
        note_txt = (
            f"Aktual {LABEL_ID[sp['truth']]}, namun margin {sp['score']:+.3f} jatuh sangat dekat dengan batas 0,00 sehingga terdorong ke kelas {LABEL_ID[sp['pred']]}."
            if not sp["correct"]
            else (
                "Tekstur fotografi objek alami CIFAR-10 berada jauh di sisi negatif hyperplane SVM."
                if sp["truth"] == "REAL"
                else "Pola artefak semantik hasil difusi laten Stable Diffusion 1.4 terpisah kuat di sisi positif."
            )
        )
        return (
            f'<article class="rc-compare-card {"dark" if dark else ""}">'
            f'<div class="rc-compare-top"><span class="{tag_cls}">{escape(badge_txt)}</span><span>{escape(sp["source"])}</span></div>'
            f'<div class="rc-compare-body">'
            f'<img src="{uri}" alt="Spesimen {sp["num"]}">'
            f'<div class="rc-compare-metrics">'
            f"<small>MARGIN KEPUTUSAN SVM</small>"
            f'<strong>{sp["score"]:+.3f}</strong>'
            f"<small>AKTUAL: {truth_txt} · PREDIKSI: {pred_txt}</small>"
            f"</div></div>"
            f'<p class="rc-compare-note">{escape(note_txt)}</p>'
            f"</article>"
        )

    pos_l = margin_pos_pct(sp_left["score"])
    pos_r = margin_pos_pct(sp_right["score"])
    pin_l_cls = f"rc-axis-pin {'fake' if sp_left['truth'] == 'FAKE' else ''} {'err' if not sp_left['correct'] else ''}".strip()
    pin_r_cls = f"rc-axis-pin {'fake' if sp_right['truth'] == 'FAKE' else ''} {'err' if not sp_right['correct'] else ''}".strip()

    html(
        f'<div class="rc-stage-header">'
        f'<span class="rc-eyebrow">{escape(stage_label)}</span>'
        f'<span class="rc-meta">{escape(right_tag)}</span>'
        f"</div>"
        f'<div class="rc-pair-grid">'
        + card_html(sp_left, uri_l, dark=False)
        + card_html(sp_right, uri_r, dark=True)
        + "</div>"
        f'<div class="rc-axis-box">'
        f'<div class="rc-axis-head"><span>POSISI PADA HYPERPLANE LINEAR SVM (BATAS = 0,00)</span><span>{escape(axis_caption)}</span></div>'
        f'<div class="rc-axis-bar">'
        f'<div class="rc-axis-zero" title="Hyperplane 0.00"></div>'
        f'<div class="{pin_l_cls}" style="left:{pos_l:.1f}%" title="Spesimen {sp_left["num"]}: {sp_left["score"]:+.3f}">{sp_left["num"]}</div>'
        f'<div class="{pin_r_cls}" style="left:{pos_r:.1f}%" title="Spesimen {sp_right["num"]}: {sp_right["score"]:+.3f}">{sp_right["num"]}</div>'
        f"</div>"
        f'<div class="rc-axis-scale"><span>← ZONA ASLI (−3,5)</span><span>ZONA RAGU (±0,60)</span><span>0,00</span><span>ZONA SINTETIS (+3,5) →</span></div>'
        f"</div>"
    )


def interactive_comparison_findings() -> None:
    """Section 02: Gold Front-inspired interactive comparison & empirical findings inspector."""
    evals = precompute_specimen_evaluations()
    if "sec02_mode" not in st.session_state:
        st.session_state.sec02_mode = 0
    mode = int(st.session_state.sec02_mode)

    modes = [
        (
            "01  Kontras jelas: Asli vs Sintetis  →",
            "PEMISAHAN MARGIN KUAT",
            "Pada spesimen yang representatif, vektor fitur CLIP ViT-B/32 mendorong citra fotografi asli jauh ke arah negatif (−2,668) dan citra Stable Diffusion jauh ke arah positif (+3,034) dengan rentang pemisahan total 5,702 satuan margin.",
        ),
        (
            "02  Kasus batas: Mengapa model ragu?  →",
            "ANALISIS KESALAHAN DEKAT HYPERPLANE",
            "Dua kesalahan pada koleksi 8 sampel (Spesimen 01 dengan +0,262 dan Spesimen 07 dengan −0,553) keduanya berada di zona sempit |margin| < 0,60 tepat di sekitar batas 0,00 akibat resolusi ekstrem 32×32 piksel yang mengaburkan detail objek.",
        ),
        (
            "03  Peta sebaran 8 spesimen repositori  →",
            "POLA KONSISTENSI SKOR MARGIN",
            "Seluruh 6 spesimen yang terklasifikasi benar memiliki magnitudo |margin| > 1,22, sedangkan seluruh kasus meleset terkonsentrasi di dekat 0,00. Artinya jarak terhadap hyperplane SVM efektif mencerminkan tingkat kepastian visual model.",
        ),
        (
            "04  Lonjakan fitur: CLIP vs ResNet-18  →",
            "DAMPAK KUALITAS REPRESENTASI 512-D",
            "Tanpa melatih ulang satu pun bobot jaringan (frozen encoder), penggantian ResNet-18 ke CLIP ViT-B/32 memangkas jumlah kesalahan uji dari 423 citra menjadi 239 citra (−43,5% error) pada 4.000 data uji yang identik.",
        ),
    ]

    with st.container(key="sec02_shell"):
        left_col, right_col = st.columns([1.22, 0.88], gap="small")

        with left_col:
            if mode == 0:
                # Specimen 04 (idx 3: -2.668 REAL) vs Specimen 05 (idx 4: +3.034 FAKE)
                _render_pair_stage(
                    evals[3],
                    evals[4],
                    "BAB 01 · PERBANDINGAN SPESIMEN KONTRAS TINGGI",
                    "RENTANG PEMISAHAN: 5,702 SATUAN",
                    "KEDUA SPESIMEN BERADA JAUH DARI ZONA RAGU",
                )
            elif mode == 1:
                # Specimen 01 (idx 0: +0.262 FP) vs Specimen 07 (idx 6: -0.553 FN)
                _render_pair_stage(
                    evals[0],
                    evals[6],
                    "BAB 02 · INSPEKSI DUA KASUS BATAS (FP & FN)",
                    "ZONA DEKAT HYPERPLANE (|MARGIN| < 0,60)",
                    "KEDUA KASUS MELESET JATUH DI SEKITAR TITIK 0,00",
                )
            elif mode == 2:
                pins = []
                tiles = []
                for sp in evals:
                    pos = margin_pos_pct(sp["score"])
                    p_cls = f"rc-axis-pin {'fake' if sp['truth'] == 'FAKE' else ''} {'err' if not sp['correct'] else ''}".strip()
                    pins.append(
                        f'<div class="{p_cls}" style="left:{pos:.1f}%" title="#{sp["num"]} ({LABEL_ID[sp["truth"]]}): {sp["score"]:+.3f}">{sp["num"]}</div>'
                    )
                    uri = data_uri(f"samples/{sp['file']}", "image/jpeg")
                    tiles.append(
                        f'<div class="rc-spec8-item {"err" if not sp["correct"] else ""}">'
                        f'<div class="rc-spec8-meta"><span>#{sp["num"]} · {LABEL_ID[sp["truth"]].upper()}</span><span>{"✓" if sp["correct"] else "BATAS"}</span></div>'
                        f'<img src="{uri}" alt="Spesimen {sp["num"]}">'
                        f'<div class="rc-spec8-meta"><span>SVM</span><span>{sp["score"]:+.3f}</span></div>'
                        f"</div>"
                    )
                html(
                    '<div class="rc-stage-header">'
                    '<span class="rc-eyebrow">BAB 03 · DISTRIBUSI 8 SPESIMEN PADA SUMBU SVM</span>'
                    '<span class="rc-meta">6 BENAR (|MARGIN| > 1,22) · 2 BATAS</span>'
                    "</div>"
                    f'<div class="rc-spec8-grid">{"".join(tiles)}</div>'
                    '<div class="rc-axis-box">'
                    '<div class="rc-axis-head"><span>PETA SEBARAN MARGIN 8 SPESIMEN (01 – 08)</span><span>GARIS TENGAH = BATAS KEPUTUSAN 0,00</span></div>'
                    f'<div class="rc-axis-bar"><div class="rc-axis-zero"></div>{"".join(pins)}</div>'
                    '<div class="rc-axis-scale"><span>← ASLI KUAT (−3,5)</span><span>ZONA RAGU (±0,60)</span><span>0,00</span><span>SINTETIS KUAT (+3,5) →</span></div>'
                    "</div>"
                )
            else:
                rows_html = []
                for r in DATA.itertuples(index=False):
                    errors = 4000 - int(r.tn + r.tp)
                    is_sel = r.scenario == CONFIG["model_key"]
                    is_clip = r.backbone == "clip"
                    tag = " · MODEL TERPILIH" if is_sel else ""
                    rows_html.append(
                        f'<div class="rc-bb-card {"highlight" if is_sel else ""}">'
                        f'<div class="rc-bb-top"><b>{escape(NAMES[r.scenario])}{tag}</b><span>{pct(r.test_macro_f1)}</span></div>'
                        f'<div class="rc-bb-bar"><div class="rc-bb-fill {"clip" if is_clip else ""}" style="width:{float(r.test_macro_f1) * 100:.2f}%"></div></div>'
                        f'<div class="rc-bb-sub"><span>VALIDASI MACRO-F1: {pct(r.val_macro_f1)} · C = {r.best_C:g}</span><span>SALAH UJI: {errors} / 4.000 CITRA</span></div>'
                        f"</div>"
                    )
                err_res = 4000 - int(resnet_svm_row.tn + resnet_svm_row.tp)
                err_clip = 4000 - int(chosen.tn + chosen.tp)
                saved_cnt = err_res - err_clip
                html(
                    '<div class="rc-stage-header">'
                    '<span class="rc-eyebrow">BAB 04 · KOMPARASI BACKBONE PADA 4.000 CITRA UJI</span>'
                    f'<span class="rc-meta">{saved_cnt} KESALAHAN BERHASIL DIKURANGI</span>'
                    "</div>"
                    f'<div class="rc-backbone-compare">{"".join(rows_html)}</div>'
                )

        with right_col:
            html(
                '<div class="rc-gf-head">'
                '<span class="rc-label">PILIH TOPIK TEMUAN INTERAKTIF</span>'
                f'<span class="rc-meta">0{mode + 1} / 04</span>'
                "</div>"
            )
            with st.container(key="gf_nav_list"):
                for idx_m, (btn_label, _, _) in enumerate(modes):
                    st.button(
                        btn_label,
                        key=f"gf_mode_btn_{idx_m}",
                        type="primary" if mode == idx_m else "secondary",
                        width="stretch",
                        on_click=_set_sec02_mode,
                        args=(idx_m,),
                    )

            _, summary_title, summary_body = modes[mode]
            html(
                f'<div class="rc-gf-summary">'
                f'<span class="rc-eyebrow">INTISARI TEMUAN 0{mode + 1}</span>'
                f"<h4>{escape(summary_title)}</h4>"
                f"<p>{escape(summary_body)}</p>"
                f"</div>"
            )

            if mode == 0:
                b1, b2 = st.columns(2, gap="small")
                with b1:
                    st.button(
                        "Uji Spesimen 04 →",
                        type="primary",
                        width="stretch",
                        key="sec02_jump_04",
                        on_click=go_to_route,
                        args=("Analisis gambar", 3, True),
                    )
                with b2:
                    st.button(
                        "Uji Spesimen 05 →",
                        type="secondary",
                        width="stretch",
                        key="sec02_jump_05",
                        on_click=go_to_route,
                        args=("Analisis gambar", 4, True),
                    )
            elif mode == 1:
                b1, b2 = st.columns(2, gap="small")
                with b1:
                    st.button(
                        "Inspeksi Kasus 01 →",
                        type="primary",
                        width="stretch",
                        key="sec02_jump_01",
                        on_click=go_to_route,
                        args=("Analisis gambar", 0, True),
                    )
                with b2:
                    st.button(
                        "Inspeksi Kasus 07 →",
                        type="secondary",
                        width="stretch",
                        key="sec02_jump_07",
                        on_click=go_to_route,
                        args=("Analisis gambar", 6, True),
                    )
            elif mode == 2:
                st.button(
                    "Buka Koleksi 8 Spesimen di Studio Uji →",
                    type="primary",
                    width="stretch",
                    key="sec02_jump_studio",
                    on_click=go_to_route,
                    args=("Analisis gambar", 3, True),
                )
            else:
                st.button(
                    "Buka Tabel & Matriks Konfusi Lengkap →",
                    type="primary",
                    width="stretch",
                    key="sec02_jump_eval",
                    on_click=go_to_route,
                    args=("Hasil eksperimen",),
                )


def pipeline() -> None:
    stages = [
        (
            "01",
            "32×32 RGB / JPG·PNG",
            "Citra masukan",
            "Menerima spesimen uji CIFAKE 32×32 piksel atau unggahan citra eksternal yang dipraproses secara bicubic ke 224×224 piksel.",
        ),
        (
            "02",
            "ViT-B/32 · FROZEN",
            "Ekstraktor visual CLIP",
            "Cabang visual OpenAI CLIP ViT-B/32 (QuickGELU) berbobot tetap memetakan struktur semantik & artefak citra tanpa fine-tuning.",
        ),
        (
            "03",
            "VEKTOR ℝ⁵¹² · Z-SCORE",
            "Normalisasi fitur",
            "Vektor embedding 512 dimensi distandarisasi menggunakan parameter rata-rata dan simpangan baku dari data latih.",
        ),
        (
            "04",
            "LINEAR SVM · C = 1,0",
            "Keputusan hyperplane",
            "Menghitung skor margin f(x) = wᵀx + b: nilai negatif ditetapkan sebagai ASLI dan nilai positif sebagai SINTETIS.",
        ),
    ]
    cards = "".join(
        f'<div class="rc-step">'
        f'<div class="rc-step-head"><span class="rc-step-num">TAHAP {n}</span><span class="rc-step-spec">{escape(spec)}</span></div>'
        f"<div><b>{escape(title)}</b><p>{escape(desc)}</p></div>"
        f"</div>"
        for n, spec, title, desc in stages
    )
    html(f'<div class="rc-pipeline">{cards}</div>')


def panel_heading(title: str, tag: str) -> None:
    html(f'<div class="rc-panel-title"><b>{escape(title)}</b><span>{escape(tag)}</span></div>')


def preview(image: Image.Image, name: str, pixelated: bool) -> None:
    thumb = image.copy()
    thumb.thumbnail((900, 650))
    buf = io.BytesIO()
    thumb.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    mode_tag = "PIKSEL ASLI 32×32" if pixelated else f"{image.width} × {image.height} PX · RGB"
    html(
        f'<figure class="rc-viewer">'
        f'<div class="rc-canvas">'
        f'<img class="{"pixel" if pixelated else "photo"}" alt="Pratinjau gambar" src="data:image/png;base64,{encoded}">'
        f"</div>"
        f"<figcaption><strong>{escape(name)}</strong><span>{escape(mode_tag)}</span></figcaption>"
        f"</figure>"
    )


def finding(result, item) -> None:
    label, score = result
    pos_pct = margin_pos_pct(score)
    tier = margin_tier(score)
    html(
        f'<div class="rc-reading {"fake" if label == "FAKE" else "real"}">'
        f'<div class="rc-label">KEPUTUSAN KLASIFIKASI MODEL</div>'
        f"<h2>{LABEL_ID[label].upper()}</h2>"
        f'<div class="rc-reading-sub">{escape(DISPLAY[label])}</div>'
        f'<div class="rc-score-grid">'
        f'<div><span>SKOR MARGIN SVM f(x)</span><b>{score:+.3f}</b></div>'
        f'<div><span>JARAK HYPERPLANE</span><b style="font-size:12.5px">{escape(tier)}</b></div>'
        f"</div>"
        f'<div class="rc-margin-gauge" aria-label="Posisi margin SVM terhadap batas nol">'
        f'<div class="rc-margin-track">'
        f'<div class="rc-margin-zero"></div>'
        f'<div class="rc-margin-dot" style="left:{pos_pct:.1f}%"></div>'
        f"</div>"
        f'<div class="rc-margin-scale"><span>← ASLI (−)</span><span>BATAS 0,00</span><span>(+) SINTETIS →</span></div>'
        f"</div>"
        f"</div>"
    )
    if item:
        truth = item["label"]
        match_txt = (
            "Prediksi SESUAI dengan label ground-truth dataset."
            if truth == label
            else "KASUS BATAS — prediksi berbeda dari label asli karena skor berada dekat titik 0,00."
        )
        html(
            f'<div class="rc-spec-summary">'
            f'<span>GROUND-TRUTH: <strong>{escape(LABEL_ID[truth].upper())}</strong></span>'
            f"<span>{escape(match_txt)}</span>"
            f"</div>"
        )
    st.caption(
        "Catatan: Skor negatif mengarah ke kelas Asli; skor positif ke kelas Sintetis. Margin SVM mengukur jarak ke bidang pemisah, bukan persentase probabilitas."
    )


def idle_visual() -> None:
    html(
        '<div class="rc-idle">'
        '<svg viewBox="0 0 244 96" role="img" aria-label="Diagram alur piksel ke vektor fitur 512-D dan batas keputusan SVM">'
        '<rect x="6" y="20" width="56" height="56" fill="none" stroke="#121315" stroke-width="1.2"/>'
        '<rect x="96" y="20" width="48" height="56" fill="none" stroke="#121315" stroke-width="1.2"/>'
        '<rect x="178" y="20" width="60" height="56" fill="none" stroke="#121315" stroke-width="1.2"/>'
        '<rect x="14" y="28" width="16" height="16" fill="#14634A"/><rect x="36" y="28" width="18" height="16" fill="#D64527"/>'
        '<rect x="14" y="50" width="16" height="18" fill="#121315"/><rect x="36" y="50" width="18" height="18" fill="#B9B4A8"/>'
        '<line x1="106" y1="34" x2="134" y2="34" stroke="#121315" stroke-width="2"/>'
        '<line x1="106" y1="48" x2="128" y2="48" stroke="#D64527" stroke-width="2"/>'
        '<line x1="106" y1="62" x2="136" y2="62" stroke="#14634A" stroke-width="2"/>'
        '<line x1="62" y1="48" x2="96" y2="48" stroke="#121315" stroke-dasharray="3 3"/>'
        '<line x1="144" y1="48" x2="178" y2="48" stroke="#121315" stroke-dasharray="3 3"/>'
        '<line x1="186" y1="68" x2="230" y2="28" stroke="#121315" stroke-width="1.4"/>'
        '<circle cx="196" cy="38" r="3.2" fill="#14634A"/><circle cx="220" cy="60" r="3.2" fill="#D64527"/>'
        '<g fill="#6E7178" font-size="7" font-family="monospace" text-anchor="middle">'
        '<text x="34" y="13">CITRA</text><text x="120" y="13">CLIP 512-D</text><text x="208" y="13">MARGIN SVM</text>'
        "</g></svg>"
        "<strong>Siap menjalankan klasifikasi</strong>"
        "<p>Pilih spesimen atau unggah gambar, kemudian tekan <b>Jalankan prediksi</b> untuk menghitung kelas serta posisi margin SVM.</p>"
        "</div>"
    )


def research_plate(rel_path: str, alt: str, left_cap: str, right_cap: str) -> None:
    if not (ROOT / rel_path).is_file():
        return
    uri = data_uri(rel_path, "image/png")
    html(
        f'<figure class="rc-plate-card">'
        f'<img src="{uri}" alt="{escape(alt)}">'
        f"<figcaption><span>{escape(left_cap)}</span><span>{escape(right_cap)}</span></figcaption>"
        f"</figure>"
    )


# ==============================================================================
# PAGE 01: BERANDA (OVERVIEW)
# ==============================================================================
def overview() -> None:
    hero_monument()
    research_ticker()

    section_bar("01", "Ringkasan metrik eksperimen", "EVALUASI DATA UJI · 4.000 CITRA")
    err_res = 4000 - int(resnet_svm_row.tn + resnet_svm_row.tp)
    err_clip = 4000 - int(chosen.tn + chosen.tp)
    err_drop_pct = ((err_res - err_clip) / err_res) * 100.0
    kpi_grid(
        [
            (
                "AKURASI PENGUJIAN (S4)",
                pct(chosen.test_accuracy),
                f"{int(chosen.tn + chosen.tp):,}".replace(",", ".") + " prediksi benar dari 4.000 citra uji terpisah",
                "emerald",
            ),
            (
                "MACRO-F1 VALIDASI",
                pct(chosen.val_macro_f1),
                "Skor tertinggi penentu pemilihan model CLIP + Linear SVM",
                "",
            ),
            (
                "REDUKSI KESALAHAN UJI",
                f"-{err_drop_pct:.1f}%".replace(".", ","),
                f"Kesalahan turun dari {err_res} (ResNet-18) menjadi {err_clip} citra (CLIP)",
                "accent",
            ),
            (
                "TOTAL SAMPEL PENELITIAN",
                "22.000",
                "16.000 data latih · 2.000 validasi · 4.000 pengujian seimbang",
                "",
            ),
        ]
    )

    section_bar("02", "Visualisasi perbandingan & temuan", "INSPEKTOR INTERAKTIF · KLIK TOPIK DI KANAN")
    interactive_comparison_findings()

    section_bar("03", "Arsitektur pemrosesan model", "ALUR INFERENSI PIKSEL KE HYPERPLANE")
    pipeline()

    section_bar("04", "Intisari ilmiah & batas ruang lingkup", "KESIMPULAN RISET CIFAKE")
    html(
        '<section class="rc-monument-split">'
        '<div class="rc-monument-left">'
        "<div>"
        '<span class="rc-eyebrow">TEMUAN KUNCI PENELITIAN</span>'
        '<p class="rc-serif-lead" style="margin-top:10px">Mengapa frozen CLIP ViT-B/32 jauh melampaui ResNet-18 pada citra 32×32 piksel?</p>'
        "</div>"
        '<span class="rc-meta">PROYEK AKHIR ML · SEED 42 · DATA SEIMBANG 50:50</span>'
        "</div>"
        '<div class="rc-monument-right">'
        "<p>Pra-pelatihan multimodal <strong>CLIP ViT-B/32</strong> pada ratusan juta pasangan citra-teks menghasilkan ruang fitur 512 dimensi yang menangkap koherensi semantik global sekaligus ketidakkonsistenan artefak difusi, bukan sekadar tekstur lokal objek seperti pada <strong>ResNet-18</strong> (ImageNet). Hasilnya, Macro-F1 melonjak <strong>+4,55 hingga +4,60 poin persentase</strong> tanpa mengubah satu pun bobot encoder.</p>"
        '<div class="rc-callout-strip"><strong>Batas Validitas Demo:</strong> Sistem ini dirancang untuk mendemonstrasikan hasil eksperimen akademik pada distribusi dataset CIFAKE (CIFAR-10 vs Stable Diffusion 1.4 beresolusi 32×32 px), bukan sebagai pendeteksi forensik universal untuk seluruh generator gambar modern.</div>'
        "</div>"
        "</section>"
    )


# ==============================================================================
# PAGE 02: UJI GAMBAR (LIVE DEMO WORKBENCH)
# ==============================================================================
def _select_specimen(idx: int) -> None:
    st.session_state.selected_specimen = idx


def analysis() -> None:
    page_heading(
        "02",
        "STUDIO DEMO KLASIFIKASI LANGSUNG",
        "Uji & analisis gambar.",
        "Demonstrasikan alur inferensi CLIP ViT-B/32 + Linear SVM secara langsung.",
        "Gunakan delapan spesimen asli repositori CIFAKE (termasuk kasus kontras tinggi & kasus batas) atau unggah berkas citra JPG/PNG eksternal.",
    )

    source = st.radio(
        "Sumber masukan citra",
        ["Koleksi CIFAKE", "Gambar sendiri"],
        format_func=lambda s: "Koleksi Uji CIFAKE (8 Spesimen)" if s == "Koleksi CIFAKE" else "Unggah Gambar Sendiri (JPG / PNG)",
        horizontal=True,
        key="source",
        label_visibility="collapsed",
    )

    library, viewer, output = st.columns([1.15, 1.05, 1.05], gap="medium")
    item = None
    image = None
    name = ""
    fingerprint = None
    i = 0

    with library:
        with st.container(border=True, key="studio_library"):
            panel_heading(
                "Koleksi spesimen uji" if source == "Koleksi CIFAKE" else "Unggah berkas citra",
                "LANGKAH 01 / MASUKAN",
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
                    f'<span><strong>SPESIMEN {i + 1:02d}</strong> · LABEL ASLI: {escape(LABEL_ID[item["label"]].upper())}</span>'
                    f"<span>{escape(name)}</span>"
                    f"</div>"
                )
                st.caption("Tips demo: Spesimen 04 & 05 menunjukkan pemisahan kuat; Spesimen 01 & 07 menunjukkan kasus batas dekat hyperplane 0,00.")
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
                            raise ValueError("Berkas melebihi batas 10 MB.")
                        with Image.open(upload) as raw:
                            if raw.width * raw.height > 20_000_000:
                                raise ValueError("Resolusi melebihi 20 megapiksel.")
                            image = ImageOps.exif_transpose(raw).convert("RGB")
                        name = upload.name
                        fingerprint = hashlib.sha256(upload.getbuffer()).hexdigest()
                    except (OSError, ValueError, Image.DecompressionBombError) as exc:
                        st.error(f"Gambar tidak dapat dibaca: {exc}")
                st.caption(
                    "Unggahan dipraproses dengan transformasi OpenCLIP 224×224, diekstrak ke vektor 512-D, lalu dievaluasi oleh StandardScaler + Linear SVM."
                )

    with viewer:
        with st.container(border=True, key="studio_preview"):
            panel_heading("Kanvas pratinjau optik", "LANGKAH 02 / INSPEKSI")
            if image is not None:
                preview(image, name, item is not None)
            else:
                html(
                    '<div class="rc-idle" style="min-height:310px;display:grid;place-items:center;text-align:center">'
                    "<div>"
                    "<strong>MENUNGGU CITRA MASUKAN</strong>"
                    "<p>Unggah berkas JPG atau PNG pada panel kiri untuk menampilkan pratinjau optik dan dimensi piksel.</p>"
                    "</div></div>"
                )

    with output:
        with st.container(border=True, key="studio_result"):
            panel_heading("Keputusan & margin SVM", "LANGKAH 03 / PREDIKSI")
            if st.button(
                "Jalankan prediksi model →",
                type="primary",
                width="stretch",
                disabled=image is None,
                key="run_prediction",
            ):
                st.session_state.pop("last_result", None)
                try:
                    with st.spinner(
                        "Menghitung margin hyperplane SVM…"
                        if item is not None
                        else "Mengekstrak fitur visual CLIP 512-D & menjalankan SVM…"
                    ):
                        vec = sample_features()[i : i + 1] if item is not None else extract(image)
                        st.session_state.last_result = (fingerprint, classify(vec))
                except Exception as exc:
                    st.error("Analisis gagal dijalankan. Periksa model atau koneksi unduhan bobot CLIP.")
                    with st.expander("Detail teknis"):
                        st.code(str(exc))

            saved = st.session_state.get("last_result")
            if image is not None and saved and saved[0] == fingerprint:
                finding(saved[1], item)
            else:
                idle_visual()

            st.caption(
                "Sumber fitur: vektor 512-D terverifikasi dari repositori eksperimen."
                if item is not None
                else "Sumber fitur: ekstraksi langsung melalui cabang visual OpenAI CLIP ViT-B/32."
            )

    section_bar("02", "Tahapan inferensi yang dijalankan", "ARSITEKTUR MODEL TERPILIH (S4)")
    pipeline()


# ==============================================================================
# PAGE 03: HASIL EKSPERIMEN (EVALUATION)
# ==============================================================================
def evaluation() -> None:
    page_heading(
        "03",
        "EVALUASI EMPIRIS EMPAT SKENARIO",
        "Hasil eksperimen.",
        "Perbandingan objektif ResNet-18 dan CLIP ViT-B/32 pada pembagian data identik.",
        "Seluruh pengklasifikasi dipilih berdasarkan Macro-F1 set validasi (2.000 citra) sebelum diuji satu kali pada set pengujian terpisah (4.000 citra).",
    )

    kpi_grid(
        [
            (
                "MACRO-F1 DATA UJI (S4)",
                pct(chosen.test_macro_f1),
                "CLIP ViT-B/32 + Linear SVM pada 4.000 citra uji",
                "emerald",
            ),
            (
                "MACRO-F1 VALIDASI (S4)",
                pct(chosen.val_macro_f1),
                "Tertinggi di antara 4 skenario (dasar penetapan model final)",
                "",
            ),
            (
                "TOTAL PREDIKSI BENAR",
                f"{int(chosen.tn + chosen.tp):,}".replace(",", "."),
                f"{int(chosen.tn):,}".replace(",", ".") + f" Asli (TN) + {int(chosen.tp):,}".replace(",", ".") + " Sintetis (TP) tepat",
                "",
            ),
            (
                "WAKTU LATIH SVM LINEAR",
                f"{float(chosen.train_seconds):.2f} dtk".replace(".", ","),
                "Pelatihan cepat pada matriks fitur 16.000 × 512 dimensi",
                "accent",
            ),
        ]
    )

    section_bar("01", "Peringkat & komparasi empat skenario", "SKALA METRIK 0 – 100%")
    metric = st.radio(
        "Metrik evaluasi",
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

    scen_rows = []
    table_trs = []
    for idx_r, r in enumerate(DATA.itertuples(index=False), start=1):
        v = float(getattr(r, field))
        is_sel = r.scenario == CONFIG["model_key"]
        is_clip = r.backbone == "clip"
        badge = '<span class="rc-badge-selected">Model Terpilih</span>' if is_sel else ""
        errors = 4000 - int(r.tn + r.tp)
        scen_rows.append(
            f'<div class="rc-scen-row {"selected" if is_sel else ""}">'
            f'<span class="rc-scen-idx">0{idx_r}</span>'
            f'<div class="rc-scen-name"><b>{escape(NAMES[r.scenario])}{badge}</b>'
            f"<small>BACKBONE: {escape(r.backbone.upper())} · C TERBAIK: {r.best_C:g} · SALAH UJI: {errors}</small></div>"
            f'<div class="rc-track"><div class="rc-fill {"clip" if is_clip else ""}" style="width:{v * 100:.3f}%"></div></div>'
            f'<div class="rc-scen-val">{pct(v)}</div>'
            f"</div>"
        )
        table_trs.append(
            f'<tr class="{"active-row" if is_sel else ""}">'
            f"<td>0{idx_r} · {escape(NAMES[r.scenario])}</td>"
            f"<td>{pct(r.val_macro_f1)}</td>"
            f"<td>{pct(r.test_macro_f1)}</td>"
            f"<td>{pct(r.test_accuracy)}</td>"
            f"<td>{r.best_C:g}</td>"
            f"<td>{int(r.tn + r.tp):,}".replace(",", ".") + f" / 4.000</td>"
            f"<td>{float(r.train_seconds):.2f} dtk".replace(".", ",") + "</td>"
            f"</tr>"
        )

    html(f'<div class="rc-scen-table">{"".join(scen_rows)}</div>')
    html(
        '<div style="margin-top:12px;overflow-x:auto">'
        '<table class="rc-data-table">'
        "<thead><tr>"
        "<th>Skenario Eksperimen</th><th>Macro-F1 Validasi</th><th>Macro-F1 Uji</th>"
        "<th>Akurasi Uji</th><th>C Terbaik</th><th>Benar Uji</th><th>Waktu Latih</th>"
        "</tr></thead>"
        f'<tbody>{"".join(table_trs)}</tbody>'
        "</table></div>"
    )
    st.caption(
        "Catatan protokol: Meskipun CLIP + Regresi Logistik mencatat Macro-F1 uji 0,05 poin % lebih tinggi (94,07% vs 94,02%), pemilihan model wajib ditentukan dari data validasi (94,30% unggul pada CLIP + SVM) agar bebas dari bias kebocoran data uji."
    )

    section_bar("02", "Matriks konfusi & keseimbangan kelas (S4)", "4.000 CITRA UJI (2.000 ASLI · 2.000 SINTETIS)")
    left_m, right_m = st.columns([1.1, 0.9], gap="medium")
    with left_m:
        tn, fp, fn, tp = int(chosen.tn), int(chosen.fp), int(chosen.fn), int(chosen.tp)
        cells = [
            ("TRUE NEGATIVE (TN)", f"{(tn / 2000) * 100:.2f}%".replace(".", ","), tn, "Aktual Asli → Diprediksi Asli", False),
            ("FALSE POSITIVE (FP)", f"{(fp / 2000) * 100:.2f}%".replace(".", ","), fp, "Aktual Asli → Diprediksi Sintetis", True),
            ("FALSE NEGATIVE (FN)", f"{(fn / 2000) * 100:.2f}%".replace(".", ","), fn, "Aktual Sintetis → Diprediksi Asli", True),
            ("TRUE POSITIVE (TP)", f"{(tp / 2000) * 100:.2f}%".replace(".", ","), tp, "Aktual Sintetis → Diprediksi Sintetis", False),
        ]
        html(
            '<div class="rc-matrix">'
            + "".join(
                f'<div class="rc-cell {"err" if is_err else ""}">'
                f'<div class="rc-cell-top"><span>{escape(code)}</span><span>{escape(rate)}</span></div>'
                f'<strong>{val:,}'.replace(",", ".") + "</strong>"
                f"<span>{escape(desc)}</span>"
                f"</div>"
                for code, rate, val, desc, is_err in cells
            )
            + "</div>"
        )
    with right_m:
        html(
            f'<div class="rc-monument-split" style="grid-template-columns:1fr;height:100%">'
            f'<div class="rc-monument-right">'
            f'<span class="rc-eyebrow">INTERPRETASI MATRIKS KONFUSI</span>'
            f'<p class="rc-serif-lead">Distribusi kesalahan sangat simetris di kedua kelas.</p>'
            f"<p>Dari 2.000 citra fotografi asli CIFAR-10, hanya <strong>{fp} citra (5,65%)</strong> yang keliru ditandai sebagai sintetis. Sebaliknya, dari 2.000 citra Stable Diffusion 1.4, hanya <strong>{fn} citra (6,30%)</strong> yang lolos sebagai asli.</p>"
            f'<div class="rc-callout-strip">Selisih kesalahan antar-kelas hanya <strong>{abs(fn - fp)} citra</strong> dari total 4.000 sampel uji, membuktikan bahwa batas hyperplane Linear SVM (C = 1,0) tidak condong secara ekstrem ke salah satu kelas.</div>'
            f"</div></div>"
        )


# ==============================================================================
# PAGE 04: METODOLOGI (METHODOLOGY)
# ==============================================================================
def methodology() -> None:
    page_heading(
        "04",
        "PROTOKOL ILMIAH & DESAIN EKSPERIMEN",
        "Metodologi penelitian.",
        "Komposisi data CIFAKE, ekstraksi fitur berbobot tetap, dan kontrol validitas.",
        "Menjaga perbandingan yang adil (apple-to-apple) antara arsitektur konvolusional klasik ResNet-18 dan arsitektur vision transformer multimodal CLIP ViT-B/32.",
    )

    section_bar("01", "Komposisi kumpulan data CIFAKE", "22.000 CITRA RGB SEIMBANG · 32 × 32 PIKSEL")
    html(
        '<section class="rc-monument-split" style="margin-bottom:14px">'
        '<div class="rc-monument-left">'
        "<div>"
        '<span class="rc-eyebrow">SUMBER & PEMBAGIAN DATA</span>'
        '<p class="rc-serif-lead" style="margin-top:10px">Proporsi 50% CIFAR-10 (Asli) dan 50% Stable Diffusion v1.4 (Sintetis).</p>'
        "</div>"
        '<span class="rc-meta">SEED ACAK TETAP: 42 · BEBAS TUMPANG TINDIH</span>'
        "</div>"
        '<div class="rc-monument-right">'
        "<p>Dari korpus CIFAKE berjumlah 120.000 citra, penelitian ini mengambil subset terstratifikasi sebanyak <strong>22.000 citra</strong> agar setiap kelas terwakili tepat seimbang pada tahap pelatihan, validasi, maupun pengujian akhir.</p>"
        '<table class="rc-data-table">'
        "<thead><tr><th>Pembagian Set</th><th>Asli (CIFAR-10)</th><th>Sintetis (SD 1.4)</th><th>Total Citra</th><th>Proporsi</th></tr></thead>"
        "<tbody>"
        "<tr><td>Data Latih (Train)</td><td>8.000</td><td>8.000</td><td>16.000</td><td>72,73%</td></tr>"
        "<tr><td>Data Validasi (Validation)</td><td>1.000</td><td>1.000</td><td>2.000</td><td>9,09%</td></tr>"
        "<tr class='active-row'><td>Data Uji Terpisah (Test)</td><td>2.000</td><td>2.000</td><td>4.000</td><td>18,18%</td></tr>"
        "</tbody></table>"
        "</div>"
        "</section>"
    )
    research_plate(
        "assets/plate_comparison.png",
        "Lembar kontak delapan spesimen CIFAKE asli dan sintetis beserta skor margin SVM",
        "LEMBAR KONTAK 8 SPESIMEN KOLEKSI UJI REPOSITORI",
        "CIFAR-10 (ASLI) VS STABLE DIFFUSION 1.4 (SINTETIS)",
    )

    section_bar("02", "Skema pembelajaran transfer berbobot tetap", "FROZEN ENCODER · 512 DIMENSI")
    research_plate(
        "assets/plate_architecture.png",
        "Diagram skema eksperimen empat skenario ResNet-18 dan CLIP ViT-B/32 berbobot tetap",
        "SKEMA EMPAT SKENARIO EKSPERIMEN · BOBOT ENCODER TETAP (512-D)",
        "PEMILIHAN HIPERPARAMETER C BERDASARKAN MACRO-F1 VALIDASI",
    )
    html(
        '<section class="rc-monument-split" style="margin-top:14px">'
        '<div class="rc-monument-left">'
        "<div>"
        '<span class="rc-eyebrow">KONTROL EKSPERIMEN</span>'
        '<p class="rc-serif-lead" style="margin-top:10px">Pencegahan kebocoran data & kesesuaian aktivasi QuickGELU.</p>'
        "</div>"
        '<span class="rc-meta">KANDIDAT C ∈ {0,01; 0,1; 1; 10}</span>'
        "</div>"
        '<div class="rc-monument-right">'
        "<p><strong>1. Paritas Checkpoint Asli:</strong> Cabang visual OpenAI CLIP ViT-B/32 dimuat menggunakan aktivasi <code>QuickGELU</code> sesuai konfigurasi pra-latih aslinya tanpa memuat menara teks ke memori RAM.</p>"
        "<p><strong>2. Anti Data-Leakage:</strong> Transformasi <code>StandardScaler</code> hanya di-<em>fit</em> pada 16.000 vektor fitur data latih, lalu diterapkan ke data validasi dan data uji.</p>"
        "<p><strong>3. Seleksi Hiperparameter:</strong> Nilai regulasi <code>C</code> terbaik untuk Regresi Logistik dan Linear SVM dipilih murni berdasarkan skor <strong>Macro-F1 validasi</strong> tertinggi.</p>"
        "</div>"
        "</section>"
    )

    section_bar("03", "Batas validitas & keterbatasan penelitian", "CATATAN KRITIS AKADEMIK")
    kpi_grid(
        [
            (
                "01 · RESOLUSI RENDAH",
                "32×32 px",
                "Evaluasi terbatas pada resolusi CIFAR/CIFAKE; belum menguji foto kamera resolusi penuh",
                "",
            ),
            (
                "02 · GENERATOR TUNGGAL",
                "SD v1.4",
                "Citra sintetis berasal dari Stable Diffusion 1.4; belum mencakup Midjourney/Flux/SDXL",
                "",
            ),
            (
                "03 · BENIH EKSPERIMEN",
                "Seed 42",
                "Menggunakan satu pembagian acak terkontrol tanpa rata-rata k-fold cross-validation",
                "",
            ),
            (
                "04 · INTERPRETASI SKOR",
                "Margin SVM",
                "Output f(x) adalah jarak geometris ke hyperplane, bukan probabilitas terkalibrasi",
                "accent",
            ),
        ]
    )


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
        '<div class="rc-nav-brand">'
        '<span class="rc-nav-mark" aria-hidden="true">RC</span>'
        '<span class="rc-nav-word">ruang.citra</span>'
        '<span class="rc-nav-sub">PROYEK AKHIR ML · UMM</span>'
        "</div>",
        width="content",
    )
    st.segmented_control(
        "Navigasi",
        ["Overview", "Analisis gambar", "Hasil eksperimen", "Metodologi"],
        format_func=lambda name: {
            "Overview": "01 Beranda",
            "Analisis gambar": "02 Uji Gambar",
            "Hasil eksperimen": "03 Hasil Eksperimen",
            "Metodologi": "04 Metodologi",
        }[name],
        key="nav",
        on_change=navigate,
        label_visibility="collapsed",
        width="content",
    )
    st.button(
        "Mulai Demo →",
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
    '<span class="rc-meta">AHMAD HAMDAN HAMIDIY &amp; ASFA AHMAD<br>PROYEK AKHIR PEMBELAJARAN MESIN · INFORMATIKA UMM</span>'
    '<span class="rc-meta" style="text-align:right">RUANG.CITRA · STUDI KOMPARASI CIFAKE<br>CLIP ViT-B/32 + LINEAR SVM (AKURASI UJI 94,03%)</span>'
    "</footer>"
)

mount_motion_runtime()
