"""Ruang Citra – UI refresh. Existing corrected CIFAKE model and data are unchanged."""
from pathlib import Path
import base64, hashlib, io, json
from html import escape
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
SAMPLES, MODELS, ASSETS = (ROOT / name for name in ('samples', 'models', 'assets'))
RESULTS = ROOT / 'results' / 'hasil_4_skenario_corrected.csv'
DISPLAY = {'REAL': 'Gambar asli', 'FAKE': 'Gambar buatan AI'}
NAMES = {'resnet18_logreg':'ResNet-18 + LR','resnet18_svm':'ResNet-18 + SVM',
         'clip_logreg':'CLIP + LR','clip_svm':'CLIP + SVM'}
st.set_page_config(page_title='Ruang Citra — Image intelligence', page_icon='◈', layout='wide')

def html(markup):
    st.markdown(markup, unsafe_allow_html=True)

def uri(path, mime):
    return f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode('ascii')

html('<style>'+ (ASSETS/'style.css').read_text(encoding='utf-8') + '</style>')
html('<div class="rc-brand"><div class="rc-wordmark"><span class="rc-mark">◈</span>ruang.citra</div><div class="rc-meta">Visual intelligence lab / 194–203<br>Final Project · Informatika UMM</div></div>')
required = [MODELS/'selected_model.json', MODELS/'clip_svm.joblib', SAMPLES/'index.json', SAMPLES/'features.npy', RESULTS, ROOT/'vision.py']
missing = [str(x.relative_to(ROOT)) for x in required if not x.is_file()]
if missing:
    st.error('Paket UI belum digabungkan dengan repository asli. File yang belum ada: '+', '.join(missing))
    st.stop()
CONFIG = json.loads((MODELS/'selected_model.json').read_text())
INDEX = json.loads((SAMPLES/'index.json').read_text())
DATA = pd.read_csv(RESULTS)
if CONFIG.get('model_key') != 'clip_svm' or CONFIG.get('clip_variant') != 'corrected' or CONFIG.get('label_map') != {'0':'REAL','1':'FAKE'}:
    st.error('Metadata model tidak cocok dengan eksperimen CLIP + SVM corrected. Gunakan model asli.'); st.stop()
chosen = DATA.set_index('scenario').loc[CONFIG['model_key']]

@st.cache_resource
def classifier():
    return joblib.load(MODELS/'clip_svm.joblib')

@st.cache_resource
def encoder():
    from vision import load_visual
    return load_visual()

@st.cache_data
def sample_features():
    arr=np.load(SAMPLES/'features.npy',allow_pickle=False)
    if arr.shape != (len(INDEX),512) or not np.isfinite(arr).all():
        raise ValueError('Cache fitur tidak sesuai dengan indeks sampel.')
    return arr

def extract(image):
    import torch
    visual, preprocess = encoder()
    with torch.inference_mode():
        return visual(preprocess(image).unsqueeze(0)).float().cpu().numpy()

def classify(vec):
    clf=classifier()
    return CONFIG['label_map'][str(int(clf.predict(vec)[0]))], float(clf.decision_function(vec)[0])

def hero_motion():
    video=uri(ASSETS/'visual_loop.mp4','video/mp4')
    poster=uri(ASSETS/'visual_poster.jpg','image/jpeg')
    # Standalone iframe: pointer interactions stay in the hero; no parent DOM injection.
    components.html('''<!DOCTYPE html><html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
    *{box-sizing:border-box}body{margin:0;background:transparent;font-family:Arial,sans-serif;color:#e8eddf}.frame{height:338px;position:relative;border:1px solid #47513f;border-radius:17px;overflow:hidden;background:#101310;--x:50%;--y:50%;isolation:isolate}.frame video{width:100%;height:100%;object-fit:contain;display:block}.frame:after{content:"";position:absolute;inset:0;background:radial-gradient(circle at var(--x) var(--y),#c9f76b25,transparent 32%);pointer-events:none;opacity:0;transition:opacity .2s}.frame:hover:after{opacity:1}.cursor{pointer-events:none;position:absolute;width:44px;height:44px;border:1px solid #d2ff85;border-radius:50%;left:var(--x);top:var(--y);transform:translate(-50%,-50%);opacity:0;z-index:2}.frame:hover .cursor{opacity:1}.controls{position:absolute;right:12px;bottom:12px;z-index:4}button{border:1px solid #9aaa89;background:#141912;color:#eaf3df;border-radius:100px;font:600 12px Arial;padding:9px 13px;cursor:pointer}button:focus-visible{outline:2px solid #c9f76b}.caption{padding:9px 2px;color:#aeb8a8;font:11px monospace;letter-spacing:.02em}@media(pointer:coarse),(prefers-reduced-motion:reduce){.cursor,.frame:after{display:none!important}}@media(max-width:430px){.frame{height:250px}}</style></head><body><div class="frame" id="frame"><video id="vid" muted loop playsinline preload="metadata" poster="POSTER"><source src="VIDEO" type="video/mp4"></video><div class="cursor"></div><div class="controls"><button id="toggle" type="button" aria-label="Putar atau jeda animasi">Putar</button></div></div><div class="caption">MOTION STUDY / DATASET ASLI · ILUSTRASI SCANNING, BUKAN XAI</div><script>
    const frame=document.querySelector('#frame'),v=document.querySelector('#vid'),b=document.querySelector('#toggle');const reduced=matchMedia('(prefers-reduced-motion: reduce)');let userPaused=reduced.matches;function update(){b.textContent=v.paused?'Putar':'Jeda'}function play(){v.play().catch(()=>{});}v.addEventListener('play',update);v.addEventListener('pause',update);b.addEventListener('click',()=>{userPaused=!v.paused;if(userPaused)v.pause();else play()});frame.addEventListener('pointermove',e=>{const r=frame.getBoundingClientRect();frame.style.setProperty('--x',`${e.clientX-r.left}px`);frame.style.setProperty('--y',`${e.clientY-r.top}px`)});document.addEventListener('visibilitychange',()=>{if(document.hidden)v.pause();else if(!userPaused)play()});if(!userPaused)play();update();</script></body></html>'''.replace('POSTER',poster).replace('VIDEO',video),height=372,scrolling=False)

def stat(label,value,note):
    html(f'<div class="rc-stat rc-reveal"><div class="rc-label">{label}</div><strong>{value}</strong><small>{note}</small></div>')

def pct(v):
    from decimal import Decimal, ROUND_HALF_UP
    return f'{(Decimal(str(v))*100).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)}%'

def section(num,title):
    html(f'<div class="rc-rule rc-reveal"><span class="rc-kicker">{num} / {title}</span><span class="rc-meta">CIFAKE study · 2026</span></div>')

def pipeline():
    stages=[('01','Input image','CIFAKE / JPG & PNG'),('02','Visual encoder','CLIP ViT-B/32 · frozen'),('03','Embedding','512 fitur · StandardScaler'),('04','Linear SVM','REAL / FAKE · C = 1')]
    html('<div class="rc-pipeline rc-reveal">'+''.join(f'<div class="rc-step"><span class="rc-label">{n}</span><b>{title}</b><p>{description}</p></div>' for n,title,description in stages)+'</div>')

def overview():
    a,b=st.columns([1.03,1],gap='large')
    with a:
        html('<div class="rc-hero"><div class="rc-kicker">01 / IMAGE SOURCE CLASSIFICATION</div><div class="rc-hero-title">Beyond<br>what you <em>see.</em></div><p class="rc-copy">Eksperimen untuk membedakan gambar asli dan buatan AI melalui representasi visual ResNet-18 dan CLIP. Model terpilih: CLIP ViT-B/32 + Linear SVM.</p><div class="rc-note">CIFAKE benchmark · frozen feature extraction · binary classification</div></div>')
        if st.button('Mulai analisis gambar  ↗',type='primary',key='start_analysis',width='stretch'):
            st.session_state.route='Analisis gambar'
            st.rerun()
    with b: hero_motion()
    a,b,c=st.columns(3,gap='medium')
    with a:stat('Test accuracy',pct(chosen.test_accuracy),'Model terpilih · 4.000 gambar uji')
    with b:stat('Validation macro-F1',pct(chosen.val_macro_f1),'Dasar pemilihan model')
    with c:stat('Dataset subset','22.000','16.000 latih / 2.000 val / 4.000 uji')
    section('02','How it works');pipeline()
    section('03','Research scope')
    st.markdown('**Mengapa CLIP?** Pada eksperimen ini, pergantian encoder dari ResNet-18 ke CLIP memberi selisih Macro-F1 sekitar 4,55–4,60 poin persentase. Bobot encoder dibekukan; hanya classifier linear yang dilatih.')
    st.caption('Model merupakan prototipe penelitian pada CIFAKE (32 × 32 piksel), bukan alat autentikasi universal.')

def preview(image,name,pixelated):
    thumb=image.copy();thumb.thumbnail((900,650));buf=io.BytesIO();thumb.save(buf,format='PNG')
    encoded=base64.b64encode(buf.getvalue()).decode('ascii')
    html(f'<figure class="rc-viewer"><div class="rc-canvas"><img class="{"pixel" if pixelated else "photo"}" alt="Pratinjau gambar" src="data:image/png;base64,{encoded}"></div><figcaption><strong>{escape(name)}</strong><span>{image.width} × {image.height} px · RGB</span></figcaption></figure>')

def finding(result,item):
    label,score=result
    html(f'<div class="rc-reading {"fake" if label=="FAKE" else "real"}"><div class="rc-label">OUTPUT / PREDIKSI MODEL</div><h2>{label}</h2><div>{DISPLAY[label]}</div><div class="rc-score"><span>Signed SVM margin</span><b>{score:+.3f}</b></div></div>')
    if item:
        truth=item['label'];st.write(f'Label dataset: **{truth}** · '+('prediksi sesuai' if truth==label else 'prediksi berbeda'))
    st.caption('Skor positif mengarah ke FAKE; skor negatif ke REAL. Margin SVM bukan probabilitas.')

def analysis():
    st.title('Image analysis.')
    st.markdown('Pilih spesimen CIFAKE atau unggah gambar sendiri untuk menjalankan classifier yang telah dilatih.')
    source=st.radio('Sumber gambar',['Koleksi CIFAKE','Gambar sendiri'],horizontal=True,key='source')
    item=None
    if source=='Koleksi CIFAKE':
        cols=st.columns(4)
        for j,entry in enumerate(INDEX):
            with cols[j%4]:
                st.image(str(SAMPLES/entry['file']),width=92,caption=f'{j+1:02d} · {entry["label"]}')
        i=st.selectbox('Pilih spesimen',range(len(INDEX)),index=1,format_func=lambda j:f'{j+1:02d} — {INDEX[j]["source"]} / {INDEX[j]["label"]}')
        item=INDEX[i];name=item['source'];fingerprint=f'cifake:{i}'
        with Image.open(SAMPLES/item['file']) as raw:image=raw.convert('RGB')
    else:
        upload=st.file_uploader('Unggah JPG atau PNG',type=['jpg','jpeg','png'],help='Maksimal 10 MB dan 20 megapiksel.')
        if upload is None:
            st.info('Pilih gambar untuk mulai. Unggahan pertama membutuhkan unduhan bobot CLIP jika belum tersedia.');pipeline();return
        try:
            if upload.size>10*1024*1024:raise ValueError('File lebih dari 10 MB.')
            with Image.open(upload) as raw:
                if raw.width*raw.height>20_000_000:raise ValueError('Ukuran lebih dari 20 megapiksel.')
                image=ImageOps.exif_transpose(raw).convert('RGB')
        except (OSError,ValueError,Image.DecompressionBombError) as exc:
            st.error(f'Gambar tidak dapat dibaca: {exc}');return
        name=upload.name;fingerprint=hashlib.sha256(upload.getbuffer()).hexdigest()
    a,b=st.columns([1.1,1],gap='large')
    with a:preview(image,name,item is not None)
    with b:
        html('<div class="rc-kicker">LIVE CLASSIFICATION / CLIP + SVM</div>')
        if st.button('Jalankan prediksi  ↗',type='primary',width='stretch'):
            st.session_state.pop('last_result',None)
            try:
                with st.spinner('Mengambil embedding dan menjalankan SVM…' if item else 'Mengekstrak fitur CLIP dan menjalankan SVM…'):
                    vec=sample_features()[i:i+1] if item else extract(image)
                    st.session_state.last_result=(fingerprint,classify(vec))
            except Exception as exc:
                st.error('Analisis gagal. Periksa model, cache fitur, dan akses unduhan bobot CLIP.')
                with st.expander('Detail teknis'):st.code(str(exc))
        saved=st.session_state.get('last_result')
        if saved and saved[0]==fingerprint:finding(saved[1],item)
        else:st.markdown('**Siap dianalisis.** Tekan tombol prediksi untuk melihat label dan margin SVM.')
        st.caption('Sumber fitur: cache embedding CIFAKE asli (tanpa unduhan encoder).' if item else 'Sumber fitur: piksel unggahan melalui encoder visual asli. Tidak ada pelatihan ulang.')
    section('02','Inference pipeline');pipeline()
    st.caption('Animasi scanning hanya dekorasi, bukan heatmap atau bukti forensik. Prediksi di luar distribusi CIFAKE belum tervalidasi.')

def evaluation():
    st.title('Research results.')
    st.markdown('Empat skenario pada data uji yang sama. Pemilihan aplikasi berdasarkan Macro-F1 validasi, bukan nilai uji tertinggi.')
    a,b,c=st.columns(3)
    with a:stat('Test Macro-F1',pct(chosen.test_macro_f1),'CLIP + Linear SVM')
    with b:stat('Correct predictions',f'{int(chosen.tn+chosen.tp):,}'.replace(',','.'),'Dari 4.000 citra uji')
    with c:stat('Validation Macro-F1',pct(chosen.val_macro_f1),'Tertinggi pada validasi')
    section('01','Compare four scenarios')
    metric=st.radio('Metrik',['Macro-F1 uji','Macro-F1 validasi','Accuracy uji'],horizontal=True)
    field={'Macro-F1 uji':'test_macro_f1','Macro-F1 validasi':'val_macro_f1','Accuracy uji':'test_accuracy'}[metric]
    for r in DATA.itertuples(index=False):
        v=float(getattr(r,field)); selected=' · model terpilih' if r.scenario==CONFIG['model_key'] else ''
        html(f'<div class="rc-bar-row"><div class="rc-bar-head"><span>{NAMES[r.scenario]}{selected}</span><strong>{pct(v)}</strong></div><div class="rc-track"><div class="rc-fill {"clip" if r.backbone=="clip" else ""}" style="width:{100*v:.3f}%"></div></div></div>')
    st.caption('Skala 0–100%. CLIP + LR mendapat Macro-F1 uji tertinggi (94,07%); CLIP + SVM menang pada validasi (94,30%).')
    table=DATA[['scenario','val_macro_f1','test_macro_f1','test_accuracy','best_C','train_seconds']].copy();table['scenario']=table['scenario'].map(NAMES)
    for col in ['val_macro_f1','test_macro_f1','test_accuracy']:table[col]=table[col].map(pct)
    table['train_seconds']=table['train_seconds'].round(2)
    table.columns=['Skenario','F1 validasi','F1 uji','Accuracy uji','C','Fit (s)'];st.dataframe(table,hide_index=True,width='stretch')
    st.caption('Fit (s) adalah waktu melatih classifier terpilih pada embedding yang sudah diekstrak, bukan latensi aplikasi.')
    section('02','Confusion matrix / selected S4')
    a,b=st.columns([1,1])
    with a:
        cells=[('Aktual REAL → Prediksi REAL',chosen.tn,False),('Aktual REAL → Prediksi FAKE',chosen.fp,True),('Aktual FAKE → Prediksi REAL',chosen.fn,True),('Aktual FAKE → Prediksi FAKE',chosen.tp,False)]
        html('<div class="rc-matrix">'+''.join(f'<div class="rc-cell {"err" if err else ""}"><strong>{int(v):,}</strong><span>{label}</span></div>' for label,v,err in cells)+'</div>')
    with b:
        st.markdown(f'**{int(chosen.fp)} false positives** — gambar REAL diprediksi FAKE.\n\n**{int(chosen.fn)} false negatives** — gambar FAKE diprediksi REAL.\n\nKedua jenis kesalahan menunjukkan model tidak dapat menjamin keaslian gambar.')
    st.caption('Sumber: hasil_4_skenario_corrected.csv · seed 42 · evaluasi held-out CIFAKE.')

def methodology():
    st.title('Inside the experiment.')
    st.markdown('**Comparison of ResNet-18 and CLIP Visual Representations for Real and AI-Generated Image Classification.**')
    section('01','Dataset');html('<div class="rc-gallery rc-reveal">'+''.join(f'<figure><img src="{uri(ASSETS/name,"image/jpeg")}" alt="Contoh {label}"><figcaption>{label}</figcaption></figure>' for name,label in [('cifake_0_1.jpg','REAL / Mobil'),('cifake_1_1.jpg','FAKE / Mobil'),('cifake_2_4.jpg','REAL / Truk'),('cifake_3_4.jpg','FAKE / Truk')])+'</div>')
    st.caption('Visual dipotong dari Fig. 1 artikel proyek; hanya ilustrasi dataset, bukan file input evaluasi.')
    st.markdown('CIFAKE: 120.000 gambar RGB 32 × 32. Penelitian menggunakan subset seimbang 22.000 gambar. REAL berasal dari CIFAR-10, FAKE dari Stable Diffusion 1.4.')
    st.dataframe(pd.DataFrame({'Split':['Train','Validation','Test'],'REAL':[8000,1000,2000],'FAKE':[8000,1000,2000],'Total':[16000,2000,4000]}),hide_index=True,width='stretch')
    section('02','Transfer learning');pipeline()
    st.markdown('ResNet-18 dan CLIP ViT-B/32 dipakai sebagai frozen feature extractors (masing-masing 512 dimensi). Tidak ada fine-tuning backbone. StandardScaler di-fit pada fitur train. Logistic Regression dan Linear SVM dilatih dengan C = 0,01; 0,1; 1; 10. Pemilihan didasarkan pada Macro-F1 validasi.')
    section('03','Limitations')
    st.markdown('Evaluasi satu dataset dan satu seed. Belum ada evaluasi generator lain, audit duplikasi tingkat konten secara menyeluruh, kalibrasi probabilitas, atau benchmark latensi lintas perangkat.')

if 'route' not in st.session_state:st.session_state.route='Overview'
# Widget state is changed via callback before render, not after widget instantiation.
def navigate():
    st.session_state.route=st.session_state.nav or 'Overview'
if st.session_state.get('nav') != st.session_state.route:
    st.session_state.nav=st.session_state.route
st.segmented_control('Navigasi',['Overview','Analisis gambar','Hasil eksperimen','Metodologi'],key='nav',on_change=navigate,label_visibility='collapsed')
{'Overview':overview,'Analisis gambar':analysis,'Hasil eksperimen':evaluation,'Metodologi':methodology}[st.session_state.route]()
html('<div class="rc-rule"><span class="rc-meta">Ahmad Hamdan Hamidiy &amp; Asfa Ahmad<br>Final Project Pembelajaran Mesin / UMM</span><span class="rc-meta">RUANG.CITRA / 2026</span></div>')
