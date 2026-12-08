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
SAMPLES, MODELS = (ROOT / name for name in ('samples', 'models'))
RESULTS = ROOT / 'results' / 'hasil_4_skenario_corrected.csv'
DISPLAY = {'REAL': 'Gambar asli', 'FAKE': 'Gambar buatan AI'}
NAMES = {'resnet18_logreg':'ResNet-18 + LR','resnet18_svm':'ResNet-18 + SVM',
         'clip_logreg':'CLIP + LR','clip_svm':'CLIP + SVM'}
st.set_page_config(page_title='Ruang Citra — Image intelligence', page_icon='◈', layout='wide')

def html(markup):
    st.markdown(markup, unsafe_allow_html=True)

def uri(path, mime):
    return f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode('ascii')

html('<style>:root{--ink:#1d1d1f;--paper:#f5f5f7;--white:#fff;--muted:#6e6e73;--line:#dcdce1;--blue:#2447de;--orange:#a83d25}\n.stApp{background:var(--paper);color:var(--ink);font-family:Arial,Helvetica,sans-serif} [data-testid="stHeader"]{background:#f5f5f7e8}.block-container{max-width:1440px;padding:2.7rem 3.2rem 3rem}h1,h2,h3{font-family:Arial,Helvetica,sans-serif!important;letter-spacing:-.055em!important;color:var(--ink)!important;font-weight:550!important}h1{font-size:clamp(2.7rem,6vw,5rem)!important;line-height:1!important}h2{font-size:clamp(1.5rem,3vw,2.35rem)!important}\n.rc-brand{display:flex;justify-content:space-between;align-items:center;padding:10px 16px;border:1px solid var(--line);border-radius:100px;background:#ffffffb8;gap:12px}.rc-wordmark{display:flex;align-items:center;gap:9px;font-size:21px;font-weight:750;letter-spacing:-.075em}.rc-mark{display:grid;place-items:center;width:31px;height:31px;background:var(--ink);border-radius:9px;color:white}.rc-mark svg{width:23px;height:23px}.rc-meta,.rc-kicker,.rc-label{color:var(--muted);font:500 11px/1.5 ui-monospace,monospace;letter-spacing:.06em;text-transform:uppercase}.rc-kicker{margin:10px 0;color:var(--blue)}.rc-copy{font-size:17px;max-width:560px;line-height:1.55;color:var(--muted)}.rc-rule{margin:42px 0 16px;border-top:1px solid var(--line);display:flex;justify-content:space-between;align-items:center;padding-top:12px;gap:10px}.rc-stat{border-top:1px solid var(--ink);padding:16px 4px 14px;min-height:125px}.rc-stat strong{display:block;font-size:clamp(34px,5vw,64px);letter-spacing:-.08em;line-height:1.08;color:var(--ink);font-weight:500;margin:9px 0}.rc-stat small{font-size:12px;color:var(--muted)}\n[data-testid="stSegmentedControl"] button{min-height:42px;border-radius:100px!important;font-weight:500}[data-testid="stButton"] button{border-radius:100px;min-height:48px;transition:transform .22s ease,background .22s ease;letter-spacing:-.01em}[data-testid="stButton"] button:hover{transform:translateY(-2px)}[data-testid="stBaseButton-primary"]{background:var(--ink)!important;border-color:var(--ink)!important;color:white!important}[data-testid="stBaseButton-primary"] p{color:white!important;font-weight:600}[data-testid="stBaseButton-primary"]:hover{background:var(--blue)!important;border-color:var(--blue)!important}[data-testid="stFileUploaderDropzone"]{border:1px dashed #b5b5bc!important;border-radius:14px;background:#fff!important;padding:20px}[data-testid="stVerticalBlockBorderWrapper"]{border-color:var(--line)!important;border-radius:16px!important}\n.rc-viewer{margin:0;border:1px solid var(--line);border-radius:14px;overflow:hidden;background:white}.rc-canvas{height:345px;display:grid;place-items:center;position:relative;overflow:hidden;background:linear-gradient(135deg,#e6e6eb,#f9f9fa)}.rc-canvas img{max-width:92%;max-height:310px;object-fit:contain}.rc-canvas .pixel{width:256px;height:256px;image-rendering:pixelated}.rc-viewer figcaption{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;padding:15px;font:12px ui-monospace,monospace;color:var(--muted);overflow-wrap:anywhere}.rc-reading{padding:24px;border-radius:14px;background:white;border:1px solid var(--line);animation:enter .4s ease-out}.rc-reading h2{font-size:clamp(42px,6vw,70px)!important;color:var(--blue)!important;margin:6px 0!important}.rc-reading.fake h2{color:var(--orange)!important}.rc-score{display:flex;align-items:center;justify-content:space-between;border-top:1px solid var(--line);padding-top:15px;margin-top:20px;font:12px ui-monospace,monospace}.rc-score b{font-size:24px}.rc-pipeline{display:grid;grid-template-columns:repeat(4,1fr);gap:0;border-block:1px solid var(--line)}.rc-step{padding:24px 16px;border-right:1px solid var(--line)}.rc-step:last-child{border-right:0}.rc-step svg{width:32px;height:32px;display:block;margin-bottom:20px;color:var(--ink)}.rc-step b{display:block;font-size:21px;letter-spacing:-.04em;margin:9px 0;font-weight:550}.rc-step p{font-size:13px;color:var(--muted);line-height:1.5;margin:0}.rc-bar-row{margin:16px 0}.rc-bar-head{display:flex;justify-content:space-between;font-size:13px;gap:10px;margin-bottom:6px}.rc-track{height:10px;background:#e0e0e5;border-radius:3px;overflow:hidden}.rc-fill{height:100%;background:#96969f;transform-origin:left;animation:bar .7s ease-out}.rc-fill.clip{background:var(--blue)}.rc-matrix{display:grid;grid-template-columns:1fr 1fr;gap:8px}.rc-cell{background:#e5eafe;padding:20px;border-radius:8px}.rc-cell.err{background:#f1dfda}.rc-cell strong{display:block;font-size:36px;letter-spacing:-.05em;color:var(--blue);font-weight:550}.rc-cell.err strong{color:var(--orange)}.rc-cell span{font-size:12px;color:var(--muted)}.rc-gallery{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.rc-gallery figure{margin:0;transition:transform .3s}.rc-gallery figure:hover{transform:translateY(-5px)}.rc-gallery img{width:100%;aspect-ratio:1;object-fit:cover;image-rendering:pixelated;border-radius:3px}.rc-gallery figcaption{padding:8px 0;font-size:11px;color:var(--muted)}.rc-story{background:#1d1d1f;color:white;padding:42px;border-radius:16px;overflow:hidden}.rc-story h2{color:white!important;font-size:clamp(30px,5vw,63px)!important;line-height:1.02}.rc-story p{color:#c9c9ce;max-width:600px}.rc-story .rc-gallery{margin-top:28px}.rc-story .rc-gallery figcaption{color:#c9c9ce}\n@keyframes enter{from{opacity:.2;transform:translateY(9px)}to{opacity:1;transform:none}}@keyframes bar{from{transform:scaleX(0)}to{transform:scaleX(1)}}@supports(animation-timeline:view()){.rc-reveal{animation:reveal linear both;animation-timeline:view();animation-range:entry 0% entry 95%}.rc-story .rc-gallery figure{animation:arrive linear both;animation-timeline:view();animation-range:entry 0% cover 38%}.rc-story .rc-gallery figure:nth-child(even){animation-name:arrive2}@keyframes reveal{from{opacity:.35;transform:translateY(28px)}to{opacity:1;transform:none}}@keyframes arrive{from{transform:translateY(75px) rotate(-10deg);opacity:.3}to{transform:none;opacity:1}}@keyframes arrive2{from{transform:translateY(115px) rotate(10deg);opacity:.3}to{transform:none;opacity:1}}}\n@media(max-width:760px){.block-container{padding:2.8rem 1rem 2rem}.rc-brand .rc-meta{font-size:9px;text-align:right}.rc-pipeline,.rc-gallery{grid-template-columns:repeat(2,1fr)}.rc-step:nth-child(2){border-right:0}.rc-canvas{height:245px}.rc-canvas .pixel{width:184px;height:184px}.rc-canvas img{max-height:220px}.rc-story{padding:20px}.rc-stat{min-height:90px}}@media(prefers-reduced-motion:reduce){*,*:before,*:after{animation:none!important;transition:none!important;scroll-behavior:auto!important}}\n</style>')
html('''<style>
:root{--ink:#151820;--paper:#f6f6f8;--white:#fff;--muted:#626773;--line:#dedfe5;--blue:#2447de;--orange:#a83d25}
.block-container{max-width:1380px;padding:2.3rem 2.5rem 2.6rem}
[data-testid="stHeader"]{background:#f6f6f8eb}
.rc-brand{padding:9px 13px;border-radius:14px;background:#fff;min-height:50px}
.rc-wordmark{font-size:22px}
.st-key-nav [data-testid="stSegmentedControl"]{margin:8px 0 4px}
.st-key-nav [role="group"]{gap:5px;flex-wrap:wrap}
.st-key-nav button{border:1px solid var(--line)!important;border-radius:7px!important;min-height:38px!important;padding:5px 15px!important;transition:background .18s,color .18s,transform .18s}
.st-key-nav button:hover{transform:translateY(-1px)}
.st-key-nav button[aria-pressed="true"],.st-key-nav button[data-testid*="Active"]{background:#151820!important;color:white!important;border-color:#151820!important}
.st-key-nav button[aria-pressed="true"] p,.st-key-nav button[data-testid*="Active"] p{color:white!important}
.rc-pagehead{display:flex;align-items:flex-end;justify-content:space-between;gap:24px;border-bottom:1px solid var(--line);padding:18px 0 20px;margin-bottom:4px}
.rc-pagehead h1{font-size:clamp(36px,4.6vw,68px)!important;line-height:1!important;margin:0 0 8px!important;letter-spacing:-.065em!important}
.rc-pagehead p{font-size:14px;line-height:1.55;max-width:660px;margin:0;color:var(--muted)}
.rc-pagehead .rc-page-index{font:11px/1.6 ui-monospace,monospace;white-space:nowrap;text-align:right;color:var(--muted)}
.rc-pagehead .rc-page-index b{font-size:30px;font-weight:500;letter-spacing:-.07em;color:var(--ink);display:block}
.rc-panel-title{display:flex;align-items:center;justify-content:space-between;gap:8px;margin:0 0 8px}
.rc-panel-title b{font-size:16px;font-weight:650;letter-spacing:-.025em}
.rc-panel-title span{font:10px ui-monospace,monospace;color:var(--muted);white-space:nowrap}
.st-key-studio_library,.st-key-studio_preview,.st-key-studio_result{min-width:0}
[data-testid="stVerticalBlockBorderWrapper"]:has(.st-key-studio_library),[data-testid="stVerticalBlockBorderWrapper"]:has(.st-key-studio_preview),[data-testid="stVerticalBlockBorderWrapper"]:has(.st-key-studio_result){border-color:var(--line)}
.st-key-specimen_picker [role="radiogroup"]{display:grid!important;grid-template-columns:repeat(4,minmax(0,1fr));gap:7px!important;width:100%}
.st-key-specimen_picker [role="radiogroup"] label{min-width:0;margin:0!important;padding:5px!important;border:1px solid var(--line);border-radius:9px;background:white;position:relative;display:flex!important;flex-direction:column!important;align-items:stretch!important;gap:0!important;cursor:pointer;transition:transform .18s,border-color .18s,box-shadow .18s}
.st-key-specimen_picker [role="radiogroup"] label:hover{transform:translateY(-2px);border-color:#9ca9e7}
.st-key-specimen_picker [role="radiogroup"] label:has(input:checked){border:2px solid var(--blue);padding:4px!important;background:#eef1ff;box-shadow:0 0 0 1px #2447de15}
.st-key-specimen_picker label:focus-within{outline:2px solid var(--blue);outline-offset:2px}
.st-key-specimen_picker label>div:first-child{position:absolute!important;top:7px;right:7px;z-index:1;transform:scale(.7);transform-origin:top right}
.st-key-specimen_picker label [data-testid="stMarkdownContainer"]{width:100%;min-width:0}
.st-key-specimen_picker label p{font:600 10px/1.35 ui-monospace,monospace!important;text-align:center;white-space:normal;overflow-wrap:anywhere;margin:0!important}
.st-key-specimen_picker label img{display:block!important;width:100%!important;max-width:100%!important;height:auto!important;max-height:none!important;aspect-ratio:1;object-fit:cover;border-radius:5px;image-rendering:pixelated;margin-bottom:6px}
.rc-viewer{border-radius:10px;box-shadow:none}
.rc-canvas{height:260px;background-color:#eceef2;background-image:linear-gradient(#dadde680 1px,transparent 1px),linear-gradient(90deg,#dadde680 1px,transparent 1px);background-size:18px 18px}
.rc-canvas img{max-height:230px;max-width:92%}
.rc-canvas .pixel{width:192px;height:192px}
.rc-viewer figcaption{font-size:11px;padding:10px 12px}
.rc-reading{padding:18px;border-radius:11px;box-shadow:none;overflow-wrap:anywhere}
.rc-reading h2{font-size:clamp(40px,5vw,65px)!important}
.rc-score{margin-top:12px;padding-top:12px;gap:8px}
.rc-score b{font-size:20px}
.rc-idle{background:#f5f6f9;border:1px solid var(--line);border-radius:10px;padding:14px;overflow:hidden}
.rc-idle svg{width:100%;height:auto;display:block}
.rc-idle strong{font-size:15px;display:block;margin:9px 0 4px}
.rc-idle p{font-size:12px;color:var(--muted);line-height:1.5;margin:0}
.rc-idle .signal{stroke-dasharray:5 6;animation:rcflow 2s linear infinite}
.rc-idle .node{animation:rcpulse 2.8s ease-in-out infinite;transform-box:fill-box;transform-origin:center}
.rc-idle .node:nth-of-type(2n){animation-delay:.4s}
.rc-research-graphic{margin:12px 0 20px;border:1px solid var(--line);border-radius:12px;background:#fff;padding:18px}
.rc-research-graphic svg{display:block;width:100%;height:auto}
.rc-research-graphic .edge{stroke-dasharray:5 5;animation:rcflow 4s linear infinite}
.rc-research-graphic .rc-label{margin-top:9px}
.rc-pipeline{border:1px solid var(--line);border-radius:12px;background:#fff;overflow:hidden}
.rc-step{padding:20px 16px}
.rc-step svg{width:32px;height:32px;margin-bottom:12px;transition:transform .22s}
.rc-step:hover svg{transform:translateY(-4px) rotate(-5deg);color:var(--blue)}
.rc-step b{font-size:18px}
.rc-rule{margin:26px 0 12px}
.rc-stat{min-height:100px;padding:12px 4px}
.rc-stat strong{font-size:clamp(32px,4.4vw,58px)}
.rc-gallery{gap:8px}
.rc-gallery figure{min-width:0}
.rc-gallery img{max-height:210px;object-fit:contain;background:#e9ebf0}
.rc-story .rc-gallery img{background:#303139}
.rc-story{padding:28px}
.rc-story .rc-gallery{margin-top:18px}
.rc-bar-row{margin:12px 0}
.rc-matrix{gap:7px}
.rc-cell{padding:15px}
@keyframes rcflow{to{stroke-dashoffset:-44}}
@keyframes rcpulse{50%{opacity:.45;transform:scale(.86)}}
@media(max-width:950px){.block-container{padding:2.5rem 1rem 2rem}.st-key-specimen_picker [role="radiogroup"]{grid-template-columns:repeat(2,minmax(0,1fr))}.rc-canvas{height:225px}.rc-canvas .pixel{width:160px;height:160px}.rc-canvas img{max-height:200px}.rc-pagehead{align-items:flex-start}.rc-pagehead .rc-page-index{display:none}}
@media(max-width:640px){.rc-brand{border-radius:10px}.rc-brand .rc-meta{font-size:8px}.rc-wordmark{font-size:19px}.st-key-specimen_picker [role="radiogroup"]{grid-template-columns:repeat(4,minmax(0,1fr))}.rc-pagehead h1{font-size:39px!important}.rc-pagehead p{font-size:13px}.rc-pipeline{grid-template-columns:repeat(2,1fr)}.rc-step{border-bottom:1px solid var(--line)}.rc-step:nth-child(even){border-right:0}.rc-step:nth-child(n+3){border-bottom:0}.rc-cell strong{font-size:27px}}
@media(prefers-reduced-motion:reduce){.rc-idle .node,.rc-idle .signal,.rc-research-graphic .edge{animation:none!important}.st-key-specimen_picker label{transition:none!important}}
</style>''')
html('<div class="rc-brand"><div class="rc-wordmark"><span class="rc-mark"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M3 9V3h6m6 0h6v6m0 6v6h-6M9 21H3v-6"/><circle cx="12" cy="12" r="4"/></svg></span>ruang.citra</div><div class="rc-meta">Visual intelligence lab / 194–203<br>Final Project · Informatika UMM</div></div>')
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
    positions=[(14,36,-12,.9),(37,24,12,.6),(55,39,-10,1.1),(75,33,11,.7),(5,62,-15,1.2),(30,61,8,.8),(57,63,-8,.7),(82,58,13,.9)]
    tiles=[]
    for i,item in enumerate(INDEX[:8]):
        x,y,r,d=positions[i]
        image=uri(SAMPLES/item['file'],'image/jpeg')
        tiles.append(f'<figure class="tile" style="--left:{x}%;--top:{y}%;--r:{r}deg;--d:{d};--delay:{-i*.7}s"><div class="tile-inner"><img src="{image}" alt="CIFAKE {escape(item["label"])}"><figcaption><span>{escape(item["label"])}</span><span>{i+1:02d}</span></figcaption></div></figure>')
    components.html('<!doctype html><html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>\n*{box-sizing:border-box}body{margin:0;color:#1d1d1f;font-family:Arial,Helvetica,sans-serif}.stage{height:520px;position:relative;isolation:isolate;overflow:hidden;background:#f5f5f7;border-radius:12px;--mx:0px;--my:0px}.overline{position:absolute;left:2%;top:4%;font:11px monospace;letter-spacing:.08em;color:#6e6e73}.headline{position:absolute;top:12%;left:2%;right:2%;display:flex;justify-content:space-between;align-items:flex-start;font-size:clamp(55px,8.6vw,130px);font-weight:500;line-height:.91;letter-spacing:-.085em;pointer-events:none;z-index:3}.headline span:last-child{text-align:right}.headline em{font-style:normal;color:#2447de}.tile{position:absolute;left:var(--left);top:var(--top);width:clamp(62px,10.8vw,142px);margin:0;z-index:2;transform:translate(calc(var(--mx)*var(--d)),calc(var(--my)*var(--d))) rotate(var(--r));transition:transform .12s ease-out;will-change:transform}.tile-inner{padding:5px;background:white;box-shadow:0 12px 30px #16162018;animation:float 7s ease-in-out infinite alternate;animation-delay:var(--delay);transform-origin:center;}.tile img{width:100%;aspect-ratio:1;object-fit:cover;image-rendering:pixelated;display:block}.tile figcaption{display:flex;justify-content:space-between;gap:4px;font:9px monospace;padding:6px 1px 2px;color:#414148}.tile:nth-of-type(3n) .tile-inner{background:#202127;color:white}.tile:nth-of-type(3n) figcaption{color:white}.tile:hover{z-index:6;transform:translate(calc(var(--mx)*var(--d)),calc(var(--my)*var(--d))) rotate(0) scale(1.12)}.tile:hover .tile-inner{animation-play-state:paused}.footer{position:absolute;bottom:3%;left:2%;right:2%;display:flex;justify-content:space-between;align-items:center;z-index:7;gap:12px}.footer p{font-size:12px;line-height:1.4;max-width:310px;color:#6e6e73;margin:0}.pill{background:#1d1d1f;border:0;color:#fff;border-radius:100px;padding:11px 17px;font:12px Arial;cursor:pointer;transition:transform .2s,background .2s;display:flex;align-items:center;gap:10px}.pill:hover{background:#2447de;transform:scale(1.05)}.pill:focus-visible{outline:2px solid #2447de;outline-offset:3px}.cursor{position:absolute;z-index:8;pointer-events:none;display:grid;place-items:center;width:50px;height:50px;border-radius:50%;background:#1d1d1f;color:white;font:10px monospace;opacity:0;transform:translate(-50%,-50%) scale(.65);transition:opacity .18s,scale .18s}.stage:hover .cursor{opacity:1;scale:1.2}.stage.paused .tile-inner{animation-play-state:paused}@keyframes float{from{transform:translateY(-9px) rotate(-3deg)}to{transform:translateY(12px) rotate(3deg)}}@media(max-width:650px){.stage{height:520px}.headline{font-size:clamp(40px,10vw,64px);top:10%}.tile{width:clamp(58px,18vw,96px);top:calc(var(--top) + 3%)}.footer p{max-width:220px;font-size:10px}}@media(pointer:coarse),(prefers-reduced-motion:reduce){.cursor{display:none}}@media(prefers-reduced-motion:reduce){.tile-inner{animation:none}.tile,.pill{transition:none}}\n</style></head><body><main class="stage" id="stage"><div class="overline">RUANG CITRA / 01 — VISUAL SOURCE STUDY</div><div class="headline"><span>Looks<br>real.</span><span>But is it<br><em>real?</em></span></div>__TILES__<div class="footer"><p>Delapan contoh CIFAKE asli dari koleksi uji.<br>Motion study — bukan penjelasan keputusan model.</p><button class="pill" id="pause" type="button">Jeda motion <span>Ⅱ</span></button></div><div class="cursor" id="cursor" aria-hidden="true">VIEW</div></main><script>\nconst s=document.querySelector(\'#stage\'),cursor=document.querySelector(\'#cursor\'),b=document.querySelector(\'#pause\'),reduced=matchMedia(\'(prefers-reduced-motion: reduce)\');let x=0,y=0,tx=0,ty=0,raf=0,paused=reduced.matches;function paint(){x+=(tx-x)*.11;y+=(ty-y)*.11;s.style.setProperty(\'--mx\',x+\'px\');s.style.setProperty(\'--my\',y+\'px\');if(Math.abs(tx-x)+Math.abs(ty-y)>.2)raf=requestAnimationFrame(paint);else raf=0}function move(){if(!raf)raf=requestAnimationFrame(paint)}function setPause(){s.classList.toggle(\'paused\',paused);b.innerHTML=paused?\'Putar motion <span>▷</span>\':\'Jeda motion <span>Ⅱ</span>\';b.setAttribute(\'aria-pressed\',String(paused))}setPause();s.addEventListener(\'pointermove\',e=>{if(reduced.matches||e.pointerType===\'touch\'||paused)return;const r=s.getBoundingClientRect();tx=(e.clientX-r.left-r.width/2)*.10;ty=(e.clientY-r.top-r.height/2)*.10;cursor.style.left=(e.clientX-r.left)+\'px\';cursor.style.top=(e.clientY-r.top)+\'px\';move()});s.addEventListener(\'pointerleave\',()=>{tx=ty=0;move()});b.addEventListener(\'click\',()=>{paused=!paused;setPause();if(paused){tx=ty=0;move()}});document.addEventListener(\'visibilitychange\',()=>s.classList.toggle(\'paused\',paused||document.hidden));</script></body></html>\n'.replace('__TILES__',''.join(tiles)),height=525,scrolling=False)

def gallery(indices):
    return '<div class="rc-gallery">'+''.join(f'<figure><img src="{uri(SAMPLES/INDEX[i]["file"],"image/jpeg")}" alt="CIFAKE {escape(INDEX[i]["label"])}"><figcaption>{escape(INDEX[i]["label"])} / {i+1:02d}</figcaption></figure>' for i in indices if i<len(INDEX))+'</div>'

def stat(label,value,note):
    html(f'<div class="rc-stat rc-reveal"><div class="rc-label">{label}</div><strong>{value}</strong><small>{note}</small></div>')

def pct(v):
    from decimal import Decimal, ROUND_HALF_UP
    return f'{(Decimal(str(v))*100).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)}%'

def section(num,title):
    html(f'<div class="rc-rule rc-reveal"><span class="rc-kicker">{num} / {title}</span><span class="rc-meta">CIFAKE study · 2026</span></div>')

def pipeline():
    icons=['<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8" cy="8" r="2"/><path d="m3 17 6-6 4 4 3-3 5 5"/>','<rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 1v4m6-4v4M9 19v4m6-4v4M1 9h4m-4 6h4m14-6h4m-4 6h4"/>','<path d="M4 4h16M4 10h10M4 16h16M4 22h10"/>','<path d="m4 20 16-16M4 8h4m-2-2v4m10 8h4m-2-2v4"/>']
    stages=[('01','Input image','CIFAKE / JPG & PNG'),('02','Visual encoder','CLIP ViT-B/32 · frozen'),('03','Embedding','512 fitur · StandardScaler'),('04','Linear SVM','REAL / FAKE · C = 1')]
    html('<div class="rc-pipeline rc-reveal">'+''.join(f'<div class="rc-step"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round">{icon}</svg><span class="rc-label">{n}</span><b>{title}</b><p>{description}</p></div>' for (n,title,description),icon in zip(stages,icons))+'</div>')

def overview():
    hero_motion()
    a,b=st.columns([1.4,1],gap='large')
    with a:
        st.markdown('**A study of what images are made of.**  \nPerbandingan representasi visual ResNet-18 dan CLIP untuk klasifikasi citra asli dan buatan AI.')
    with b:
        if st.button('Buka studio analisis  ↗',type='primary',key='start_analysis',width='stretch'):
            st.session_state.route='Analisis gambar'
            st.rerun()
    section('01','Research in numbers')
    a,b,c=st.columns(3,gap='medium')
    with a:stat('Test accuracy',pct(chosen.test_accuracy),'Model terpilih · 4.000 gambar uji')
    with b:stat('Validation macro-F1',pct(chosen.val_macro_f1),'Dasar pemilihan model')
    with c:stat('Dataset subset','22.000','16.000 latih / 2.000 val / 4.000 uji')
    section('02','A closer look')
    html('<section class="rc-story"><div class="rc-label" style="color:#b6b6bd">CIFAKE / SPECIMEN ARCHIVE</div><h2>Same format.<br>Different sources.</h2><p>Gambar beresolusi asli 32 × 32. Label mengikuti dataset, bukan sertifikasi asal gambar.</p>'+gallery([0,4,1,5])+'</section>')
    section('03','From pixels to prediction');pipeline()
    section('04','Research scope')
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


def page_heading(number,title,description):
    html(f'<header class="rc-pagehead"><div><div class="rc-kicker">RUANG CITRA / RESEARCH STUDIO</div><h1>{escape(title)}</h1><p>{escape(description)}</p></div><div class="rc-page-index"><b>{number}</b> / 04 · CIFAKE</div></header>')

def panel_heading(title,tag):
    html(f'<div class="rc-panel-title"><b>{escape(title)}</b><span>{escape(tag)}</span></div>')

def idle_visual():
    # Original vector illustration of the inference flow, not an observed feature plot.
    pixels=''.join(f'<rect x="{14+c*11}" y="{36+r*11}" width="9" height="9" rx="1" fill="{["#2447de","#a9b8ed","#d3d9eb","#151820"][((r*7+c*3)%4)]}"/>' for r in range(4) for c in range(4))
    nodes=''.join(f'<circle class="node" cx="{110+c*10}" cy="{34+r*12}" r="3" fill="{("#2447de" if (c+r)%3 else "#a9b8ed")}"/>' for r in range(4) for c in range(3))
    html('<div class="rc-idle"><svg viewBox="0 0 244 105" role="img" aria-label="Ilustrasi piksel, embedding visual dan batas klasifikasi SVM"><g fill="none" stroke="#c8cddb"><rect x="7" y="27" width="58" height="58" rx="5"/><rect x="101" y="26" width="43" height="58" rx="5"/><rect x="177" y="26" width="60" height="58" rx="5"/></g>'+pixels+nodes+'<g fill="none" stroke="#2447de" stroke-width="1.3"><path class="signal" d="M65 56H100M144 56h33"/><path d="m94 52 6 4-6 4m77-8 6 4-6 4M186 76l42-42"/></g><g fill="#2447de"><circle cx="190" cy="40" r="3"/><circle cx="200" cy="48" r="3"/><circle cx="192" cy="54" r="3"/></g><g fill="#a83d25"><circle cx="224" cy="62" r="3"/><circle cx="214" cy="70" r="3"/><circle cx="227" cy="73" r="3"/></g><g fill="#626773" font-size="7" font-family="Arial" text-anchor="middle"><text x="36" y="17">PIXELS</text><text x="122" y="17">EMBEDDING</text><text x="207" y="17">SVM</text><text x="36" y="98">IMAGE</text><text x="122" y="98">512 FEATURES</text><text x="207" y="98">REAL / FAKE</text></g></svg><strong>Siap dianalisis</strong><p>Jalankan prediksi untuk melihat label dan margin keputusan. Ilustrasi di atas bukan heatmap atau plot fitur aktual.</p></div>')

def comparison_visual():
    html('''<figure class="rc-research-graphic"><svg viewBox="0 0 680 210" role="img" aria-label="Dua encoder beku, dua classifier linear masing-masing, empat skenario">
    <g fill="none" stroke="#aab3c8" stroke-width="1.6" stroke-linecap="round"><path class="edge" d="M130 105h35V50h40M165 105v55h40M350 50h30v-22h50M380 50v24h50M350 160h30v-24h50M380 160v24h50"/></g>
    <g fill="#f4f5f8" stroke="#d9dce5"><rect x="12" y="73" width="118" height="64" rx="7"/><rect x="205" y="19" width="145" height="62" rx="7"/><rect x="205" y="129" width="145" height="62" rx="7"/><rect x="430" y="6" width="170" height="43" rx="7"/><rect x="430" y="53" width="170" height="43" rx="7"/><rect x="430" y="114" width="170" height="43" rx="7"/></g>
    <rect x="430" y="161" width="170" height="43" rx="7" fill="#e7ecff" stroke="#2447de"/>
    <g font-family="Arial" fill="#151820" font-size="13" text-anchor="middle"><text x="71" y="101">CIFAKE</text><text x="71" y="116" font-size="10" fill="#626773">same image split</text><text x="277" y="45">ResNet-18</text><text x="277" y="61" font-size="10" fill="#626773">frozen · 512D</text><text x="277" y="155">CLIP ViT-B/32</text><text x="277" y="171" font-size="10" fill="#626773">frozen · 512D</text><text x="515" y="32">Logistic regression</text><text x="515" y="79">Linear SVM</text><text x="515" y="140">Logistic regression</text><text x="515" y="187" fill="#2447de">Linear SVM</text></g>
    <g font-family="monospace" font-size="10" fill="#626773"><text x="617" y="32">S1</text><text x="617" y="79">S2</text><text x="617" y="140">S3</text><text x="617" y="187" fill="#2447de">S4</text></g></svg><figcaption class="rc-label">Skema konseptual · StandardScaler di-fit pada data latih masing-masing skenario · S4 dipilih berdasarkan Macro-F1 validasi</figcaption></figure>''')

def analysis():
    page_heading('02','Image analysis.','Pilih sampel atau unggah gambar, lalu jalankan model CLIP + Linear SVM yang sudah dilatih.')
    source=st.radio('Sumber gambar',['Koleksi CIFAKE','Gambar sendiri'],horizontal=True,key='source',width='stretch')
    library, viewer, output = st.columns([1.05,1.20,1.0],gap='medium')
    item=None
    image=None
    name=''
    fingerprint=None
    with library:
        with st.container(border=True,key='studio_library'):
            panel_heading('Koleksi gambar' if source=='Koleksi CIFAKE' else 'Unggah gambar','01 / INPUT')
            if source=='Koleksi CIFAKE':
                def specimen_label(j):
                    entry=INDEX[j]
                    return f'![Sampel {j+1}]({uri(SAMPLES/entry["file"],"image/jpeg")}) {j+1:02d} · {entry["label"]}'
                i=st.radio('Pilih spesimen',list(range(len(INDEX))),index=min(1,len(INDEX)-1),format_func=specimen_label,key='specimen_picker',horizontal=True,label_visibility='collapsed',width='stretch')
                item=INDEX[i]
                name=item['source']
                fingerprint=f'cifake:{i}'
                with Image.open(SAMPLES/item['file']) as raw:
                    image=raw.convert('RGB')
                st.caption(f'Spesimen {i+1:02d} · {item["label"]} · {name}')
                st.caption('CIFAKE beresolusi asli 32 × 32 piksel. Tampilan diperbesar tanpa mengubah data.')
            else:
                upload=st.file_uploader('Pilih JPG atau PNG',type=['jpg','jpeg','png'],help='Maksimal 10 MB dan 20 megapiksel.',key='studio_upload')
                if upload is not None:
                    try:
                        if upload.size>10*1024*1024:raise ValueError('File lebih dari 10 MB.')
                        with Image.open(upload) as raw:
                            if raw.width*raw.height>20_000_000:raise ValueError('Ukuran lebih dari 20 megapiksel.')
                            image=ImageOps.exif_transpose(raw).convert('RGB')
                        name=upload.name
                        fingerprint=hashlib.sha256(upload.getbuffer()).hexdigest()
                    except (OSError,ValueError,Image.DecompressionBombError) as exc:
                        st.error(f'Gambar tidak dapat dibaca: {exc}')
                st.caption('Unggahan pertama dapat membutuhkan unduhan bobot CLIP jika belum tersedia.')
    with viewer:
        with st.container(border=True,key='studio_preview'):
            panel_heading('Pratinjau','02 / VIEW')
            if image is not None:
                preview(image,name,item is not None)
            else:
                html('<div class="rc-idle" style="min-height:260px;display:grid;place-items:center;text-align:center"><div><svg viewBox="0 0 80 80" style="width:64px;margin:auto" fill="none" stroke="#626773" stroke-width="1.5"><rect x="12" y="12" width="56" height="56" rx="6"/><circle cx="28" cy="29" r="6"/><path d="m12 58 19-20 11 11 9-9 17 18"/></svg><strong>Belum ada gambar</strong><p>Unggah file untuk membuka pratinjau.</p></div></div>')
    with output:
        with st.container(border=True,key='studio_result'):
            panel_heading('Prediksi model','03 / OUTPUT')
            html('<div class="rc-kicker">CLIP ViT-B/32 + LINEAR SVM</div>')
            if st.button('Jalankan prediksi ↗',type='primary',width='stretch',disabled=image is None,key='run_prediction'):
                st.session_state.pop('last_result',None)
                try:
                    with st.spinner('Mengambil embedding dan menjalankan SVM…' if item is not None else 'Mengekstrak fitur CLIP dan menjalankan SVM…'):
                        vec=sample_features()[i:i+1] if item is not None else extract(image)
                        st.session_state.last_result=(fingerprint,classify(vec))
                except Exception as exc:
                    st.error('Analisis gagal. Periksa model, cache fitur, dan akses unduhan bobot CLIP.')
                    with st.expander('Detail teknis'):st.code(str(exc))
            saved=st.session_state.get('last_result')
            if image is not None and saved and saved[0]==fingerprint:
                finding(saved[1],item)
            else:
                idle_visual()
            st.caption('Sumber fitur: cache embedding CIFAKE asli.' if item is not None else 'Sumber fitur: piksel unggahan melalui encoder asli.')
    section('02','Inference pipeline');pipeline()
    st.caption('Prediksi di luar distribusi CIFAKE belum tervalidasi; label dan margin SVM bukan bukti autentikasi atau probabilitas.')

def evaluation():
    page_heading('03','Research results.','Empat skenario pada data uji yang sama. Model dipilih berdasarkan Macro-F1 validasi, bukan nilai uji tertinggi.')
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
    page_heading('04','Inside the experiment.','Dataset, representasi visual, model klasifikasi, dan batas evaluasi penelitian.')
    st.markdown('**Comparison of ResNet-18 and CLIP Visual Representations for Real and AI-Generated Image Classification.**')
    section('01','Dataset');html(gallery([0,4,1,5]))
    st.caption('Empat spesimen dari koleksi CIFAKE pada repository proyek.')
    st.markdown('CIFAKE: 120.000 gambar RGB 32 × 32. Penelitian menggunakan subset seimbang 22.000 gambar. REAL berasal dari CIFAR-10, FAKE dari Stable Diffusion 1.4.')
    st.dataframe(pd.DataFrame({'Split':['Train','Validation','Test'],'REAL':[8000,1000,2000],'FAKE':[8000,1000,2000],'Total':[16000,2000,4000]}),hide_index=True,width='stretch')
    section('02','Transfer learning');comparison_visual()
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
