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
DISPLAY = {'REAL': 'Gambar asli', 'FAKE': 'Gambar sintetis buatan AI'}
LABEL_ID = {'REAL':'Asli','FAKE':'Sintetis'}
NAMES = {'resnet18_logreg':'ResNet-18 + LR','resnet18_svm':'ResNet-18 + SVM',
         'clip_logreg':'CLIP + LR','clip_svm':'CLIP + SVM'}
st.set_page_config(page_title='Ruang Citra — Klasifikasi citra', page_icon='◈', layout='wide')

def html(markup):
    st.markdown(markup, unsafe_allow_html=True)

def uri(path, mime):
    return f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode('ascii')

st.html('<style>:root{--ink:#1d1d1f;--paper:#f5f5f7;--white:#fff;--muted:#6e6e73;--line:#dcdce1;--blue:#2447de;--orange:#a83d25}\n.stApp{background:var(--paper);color:var(--ink);font-family:Arial,Helvetica,sans-serif} [data-testid="stHeader"]{background:#f5f5f7e8}.block-container{max-width:1440px;padding:2.7rem 3.2rem 3rem}h1,h2,h3{font-family:Arial,Helvetica,sans-serif!important;letter-spacing:-.055em!important;color:var(--ink)!important;font-weight:550!important}h1{font-size:clamp(2.7rem,6vw,5rem)!important;line-height:1!important}h2{font-size:clamp(1.5rem,3vw,2.35rem)!important}\n.rc-brand{display:flex;justify-content:space-between;align-items:center;padding:10px 16px;border:1px solid var(--line);border-radius:100px;background:#ffffffb8;gap:12px}.rc-wordmark{display:flex;align-items:center;gap:9px;font-size:21px;font-weight:750;letter-spacing:-.075em}.rc-mark{display:grid;place-items:center;width:31px;height:31px;background:var(--ink);border-radius:9px;color:white}.rc-mark svg{width:23px;height:23px}.rc-meta,.rc-kicker,.rc-label{color:var(--muted);font:500 11px/1.5 ui-monospace,monospace;letter-spacing:.06em;text-transform:uppercase}.rc-kicker{margin:10px 0;color:var(--blue)}.rc-copy{font-size:17px;max-width:560px;line-height:1.55;color:var(--muted)}.rc-rule{margin:42px 0 16px;border-top:1px solid var(--line);display:flex;justify-content:space-between;align-items:center;padding-top:12px;gap:10px}.rc-stat{border-top:1px solid var(--ink);padding:16px 4px 14px;min-height:125px}.rc-stat strong{display:block;font-size:clamp(34px,5vw,64px);letter-spacing:-.08em;line-height:1.08;color:var(--ink);font-weight:500;margin:9px 0}.rc-stat small{font-size:12px;color:var(--muted)}\n[data-testid="stSegmentedControl"] button{min-height:42px;border-radius:100px!important;font-weight:500}[data-testid="stButton"] button{border-radius:100px;min-height:48px;transition:transform .22s ease,background .22s ease;letter-spacing:-.01em}[data-testid="stButton"] button:hover{transform:translateY(-2px)}[data-testid="stBaseButton-primary"]{background:var(--ink)!important;border-color:var(--ink)!important;color:white!important}[data-testid="stBaseButton-primary"] p{color:white!important;font-weight:600}[data-testid="stBaseButton-primary"]:hover{background:var(--blue)!important;border-color:var(--blue)!important}[data-testid="stFileUploaderDropzone"]{border:1px dashed #b5b5bc!important;border-radius:14px;background:#fff!important;padding:20px}[data-testid="stVerticalBlockBorderWrapper"]{border-color:var(--line)!important;border-radius:16px!important}\n.rc-viewer{margin:0;border:1px solid var(--line);border-radius:14px;overflow:hidden;background:white}.rc-canvas{height:345px;display:grid;place-items:center;position:relative;overflow:hidden;background:linear-gradient(135deg,#e6e6eb,#f9f9fa)}.rc-canvas img{max-width:92%;max-height:310px;object-fit:contain}.rc-canvas .pixel{width:256px;height:256px;image-rendering:pixelated}.rc-viewer figcaption{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;padding:15px;font:12px ui-monospace,monospace;color:var(--muted);overflow-wrap:anywhere}.rc-reading{padding:24px;border-radius:14px;background:white;border:1px solid var(--line);animation:enter .4s ease-out}.rc-reading h2{font-size:clamp(42px,6vw,70px)!important;color:var(--blue)!important;margin:6px 0!important}.rc-reading.fake h2{color:var(--orange)!important}.rc-score{display:flex;align-items:center;justify-content:space-between;border-top:1px solid var(--line);padding-top:15px;margin-top:20px;font:12px ui-monospace,monospace}.rc-score b{font-size:24px}.rc-pipeline{display:grid;grid-template-columns:repeat(4,1fr);gap:0;border-block:1px solid var(--line)}.rc-step{padding:24px 16px;border-right:1px solid var(--line)}.rc-step:last-child{border-right:0}.rc-step svg{width:32px;height:32px;display:block;margin-bottom:20px;color:var(--ink)}.rc-step b{display:block;font-size:21px;letter-spacing:-.04em;margin:9px 0;font-weight:550}.rc-step p{font-size:13px;color:var(--muted);line-height:1.5;margin:0}.rc-bar-row{margin:16px 0}.rc-bar-head{display:flex;justify-content:space-between;font-size:13px;gap:10px;margin-bottom:6px}.rc-track{height:10px;background:#e0e0e5;border-radius:3px;overflow:hidden}.rc-fill{height:100%;background:#96969f;transform-origin:left;animation:bar .7s ease-out}.rc-fill.clip{background:var(--blue)}.rc-matrix{display:grid;grid-template-columns:1fr 1fr;gap:8px}.rc-cell{background:#e5eafe;padding:20px;border-radius:8px}.rc-cell.err{background:#f1dfda}.rc-cell strong{display:block;font-size:36px;letter-spacing:-.05em;color:var(--blue);font-weight:550}.rc-cell.err strong{color:var(--orange)}.rc-cell span{font-size:12px;color:var(--muted)}.rc-gallery{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.rc-gallery figure{margin:0;transition:transform .3s}.rc-gallery figure:hover{transform:translateY(-5px)}.rc-gallery img{width:100%;aspect-ratio:1;object-fit:cover;image-rendering:pixelated;border-radius:3px}.rc-gallery figcaption{padding:8px 0;font-size:11px;color:var(--muted)}.rc-story{background:#1d1d1f;color:white;padding:42px;border-radius:16px;overflow:hidden}.rc-story h2{color:white!important;font-size:clamp(30px,5vw,63px)!important;line-height:1.02}.rc-story p{color:#c9c9ce;max-width:600px}.rc-story .rc-gallery{margin-top:28px}.rc-story .rc-gallery figcaption{color:#c9c9ce}\n@keyframes enter{from{opacity:.2;transform:translateY(9px)}to{opacity:1;transform:none}}@keyframes bar{from{transform:scaleX(0)}to{transform:scaleX(1)}}@supports(animation-timeline:view()){.rc-reveal{animation:reveal linear both;animation-timeline:view();animation-range:entry 0% entry 95%}.rc-story .rc-gallery figure{animation:arrive linear both;animation-timeline:view();animation-range:entry 0% cover 38%}.rc-story .rc-gallery figure:nth-child(even){animation-name:arrive2}@keyframes reveal{from{opacity:.35;transform:translateY(28px)}to{opacity:1;transform:none}}@keyframes arrive{from{transform:translateY(75px) rotate(-10deg);opacity:.3}to{transform:none;opacity:1}}@keyframes arrive2{from{transform:translateY(115px) rotate(10deg);opacity:.3}to{transform:none;opacity:1}}}\n@media(max-width:760px){.block-container{padding:2.8rem 1rem 2rem}.rc-brand .rc-meta{font-size:9px;text-align:right}.rc-pipeline,.rc-gallery{grid-template-columns:repeat(2,1fr)}.rc-step:nth-child(2){border-right:0}.rc-canvas{height:245px}.rc-canvas .pixel{width:184px;height:184px}.rc-canvas img{max-height:220px}.rc-story{padding:20px}.rc-stat{min-height:90px}}@media(prefers-reduced-motion:reduce){*,*:before,*:after{animation:none!important;transition:none!important;scroll-behavior:auto!important}}\n</style>')
st.html('''<style>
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
st.html('''<style>
/* Studio navigation: one quiet surface, compact at every viewport. */
.block-container{max-width:1320px;padding:2.45rem clamp(.8rem,3vw,2.5rem) 2.4rem!important;min-width:0}
.stApp,.stMain,.stMainBlockContainer{min-width:0}
.st-key-site_header{border:1px solid #dedfe5;border-radius:14px;background:#ffffffeb;padding:9px 13px!important;box-sizing:border-box;min-width:0}
.st-key-site_header [data-testid="stHorizontalBlock"]{gap:12px;align-items:center;flex-wrap:wrap;min-width:0}
.st-key-site_header [data-testid="stColumn"]{min-width:0!important}
.st-key-site_header [data-testid="stVerticalBlock"]{gap:0!important}
.st-key-site_header [data-testid="stElementContainer"]{min-width:0}
.rc-nav-brand{display:flex;align-items:center;gap:9px;min-width:0;white-space:nowrap;color:#151820}
.rc-nav-mark{display:grid;place-items:center;width:32px;height:32px;flex:0 0 32px;border-radius:7px;background:#151820;color:white}
.rc-nav-mark svg{width:23px;height:23px;display:block}
.rc-nav-word{font-size:20px;line-height:1.1;font-weight:750;letter-spacing:-.065em}
.rc-nav-brand small{display:block;font:9px/1.2 ui-monospace,monospace;letter-spacing:.05em;color:#626773;margin-top:3px}
.st-key-site_header .st-key-nav{min-width:0}
.st-key-site_header [data-testid="stSegmentedControl"]{margin:0!important;min-width:0;width:100%}
.st-key-site_header [data-testid="stSegmentedControl"] [role="group"]{display:flex!important;justify-content:flex-end;flex-wrap:wrap!important;gap:4px!important;width:100%;min-width:0}
.st-key-site_header .st-key-nav button{min-height:33px!important;max-width:100%;border:1px solid transparent!important;border-radius:6px!important;background:transparent!important;color:#454852!important;padding:5px 10px!important;box-shadow:none!important;transition:background .2s,color .2s,transform .2s}
.st-key-site_header .st-key-nav button p{font-size:13px!important;line-height:1.25!important;font-weight:500!important;color:inherit!important;white-space:normal!important;overflow-wrap:anywhere}
.st-key-site_header .st-key-nav button:hover{background:#eeeff3!important;color:#151820!important;transform:translateY(-1px)}
.st-key-site_header .st-key-nav button[aria-pressed="true"],.st-key-site_header .st-key-nav button[data-testid*="Active"]{background:#151820!important;color:#fff!important;border-color:#151820!important}
.st-key-site_header .st-key-nav button:focus-visible{outline:2px solid #2447de!important;outline-offset:2px}
.rc-pagehead{padding:12px 0 15px;margin-bottom:0}
.rc-pagehead h1{font-size:clamp(32px,4.5vw,62px)!important}
.rc-kicker{margin:6px 0 8px}
.rc-pagehead p{overflow-wrap:anywhere}
.rc-pagehead .rc-page-index{flex-shrink:0}
.rc-editorial-intro{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,.85fr);gap:24px;align-items:end;border-bottom:1px solid #dedfe5;padding:20px 0 18px}
.rc-editorial-intro h1{font-size:clamp(40px,6.3vw,86px)!important;line-height:.95!important;font-weight:550!important;margin:0!important}
.rc-editorial-intro h1 em{font-style:normal;color:#2447de}
.rc-editorial-intro p{margin:0;color:#626773;line-height:1.55;font-size:15px}
.rc-editorial-intro .rc-label{margin-bottom:10px}
.rc-gallery figure{overflow:hidden}
.rc-gallery img{transition:transform .55s cubic-bezier(.2,.7,.2,1)}
.rc-gallery figure:hover img{transform:scale(1.045)}
@supports(animation-timeline:view()){
 .rc-reveal{animation:rcEditorialReveal linear both;animation-timeline:view();animation-range:entry 0% entry 80%}
 .rc-story .rc-gallery figure{animation:rcEditorialImage linear both;animation-timeline:view();animation-range:entry 0% cover 30%}
 .rc-story .rc-gallery figure:nth-child(even){animation-name:rcEditorialImageAlt}
 @keyframes rcEditorialReveal{from{transform:translateY(12px)}to{transform:none}}
 @keyframes rcEditorialImage{from{transform:translateY(45px) rotate(-3deg);clip-path:inset(0 0 15% 0)}to{transform:none;clip-path:inset(0)}}
 @keyframes rcEditorialImageAlt{from{transform:translateY(65px) rotate(3deg);clip-path:inset(0 0 20% 0)}to{transform:none;clip-path:inset(0)}}
}
@media(max-width:850px){
 .st-key-site_header{padding:10px!important}
 .st-key-site_header [data-testid="stHorizontalBlock"]{flex-direction:column!important;align-items:stretch!important;gap:8px!important}
 .st-key-site_header [data-testid="stColumn"]{width:100%!important;flex:1 1 100%!important}
 .st-key-site_header [data-testid="stSegmentedControl"] [role="group"]{justify-content:flex-start!important}
 .st-key-site_header .st-key-nav button{padding:5px 9px!important}
 .rc-editorial-intro{grid-template-columns:1fr;gap:12px;padding:16px 0}
 .rc-editorial-intro p{font-size:13px}
}
@media(max-width:390px){
 .st-key-site_header [data-testid="stSegmentedControl"] [role="group"]{display:grid!important;grid-template-columns:repeat(2,minmax(0,1fr))}
 .st-key-site_header .st-key-nav button{width:100%!important}
 .rc-nav-brand small{font-size:8px}
}
@media(prefers-reduced-motion:reduce){.rc-gallery figure,.rc-gallery img,.rc-reveal,.st-key-site_header .st-key-nav button{animation:none!important;transition:none!important;transform:none!important;clip-path:none!important}}
</style>''')
st.html('''<style>
/* Compact editorial layout; style-only st.html elements consume no main-page space. */
[data-testid="stMainBlockContainer"],.block-container{
 box-sizing:border-box!important;width:100%!important;max-width:1240px!important;
 padding:3rem clamp(18px,3.5vw,48px) 2.5rem!important;margin-inline:auto!important;min-width:0!important
}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"]{gap:.85rem!important}
.st-key-editorial_nav{box-sizing:border-box;min-width:0;max-width:100%;background:#fff;border:1px solid #dedfe5;border-radius:10px;padding:9px 16px!important}
.st-key-editorial_nav [data-testid="stHorizontalBlock"],.st-key-editorial_nav[data-testid="stHorizontalBlock"]{min-width:0;align-items:center!important;gap:10px 20px!important;flex-wrap:wrap!important}
.st-key-editorial_nav [data-testid="stElementContainer"]{min-width:0!important;max-width:100%;flex:0 1 auto!important}
.st-key-editorial_nav [data-testid="stHtml"]{max-width:100%}
.rc-nav-brand{gap:9px;line-height:1;white-space:nowrap;min-height:34px}
.rc-nav-mark{width:31px;height:31px;flex:0 0 31px;border-radius:6px}
.rc-nav-mark svg{width:21px;height:21px}
.rc-nav-word{font-size:19px!important;line-height:1!important;letter-spacing:-.055em}
.rc-nav-brand small{font-size:8px;line-height:1.15;margin-top:4px;letter-spacing:.055em}
.st-key-editorial_nav .st-key-nav,.st-key-editorial_nav [data-testid="stSegmentedControl"],.st-key-editorial_nav [data-testid="stButtonGroup"]{
 min-width:0!important;width:fit-content!important;max-width:100%!important;margin:0!important
}
.st-key-editorial_nav .st-key-nav [role="group"],.st-key-editorial_nav [data-testid="stButtonGroup"] [role="group"]{
 display:flex!important;gap:3px!important;flex-wrap:wrap!important;justify-content:flex-start!important;width:fit-content!important;max-width:100%!important;overflow:visible!important
}
.st-key-editorial_nav .st-key-nav button{
 position:relative;flex:0 0 auto!important;width:auto!important;min-width:0!important;max-width:100%;
 min-height:35px!important;height:auto!important;padding:7px 12px!important;
 border:1px solid transparent!important;border-radius:5px!important;box-shadow:none!important;
 color:#646872!important;background:transparent!important;transform:none!important;transition:color .18s ease,background .18s ease
}
.st-key-editorial_nav .st-key-nav button p,.st-key-editorial_nav .st-key-nav button span{
 font-size:13px!important;line-height:1.25!important;font-weight:500!important;
 color:inherit!important;white-space:nowrap!important;margin:0!important;padding:0!important
}
.st-key-editorial_nav .st-key-nav button:hover{color:#151820!important;background:#f1f2f5!important}
.st-key-editorial_nav .st-key-nav button[aria-pressed="true"],.st-key-editorial_nav .st-key-nav button[aria-selected="true"],.st-key-editorial_nav .st-key-nav button[data-testid*="Active"]{
 background:transparent!important;color:#151820!important;border-color:transparent!important
}
.st-key-editorial_nav .st-key-nav button[aria-pressed="true"] p,.st-key-editorial_nav .st-key-nav button[aria-selected="true"] p,.st-key-editorial_nav .st-key-nav button[data-testid*="Active"] p{color:#151820!important;font-weight:650!important}
.st-key-editorial_nav .st-key-nav button[aria-pressed="true"]::after,.st-key-editorial_nav .st-key-nav button[aria-selected="true"]::after,.st-key-editorial_nav .st-key-nav button[data-testid*="Active"]::after{
 content:"";position:absolute;bottom:1px;left:12px;right:12px;height:2px;background:#2447de;border-radius:2px;animation:rcNavIn .22s ease-out both
}
.st-key-editorial_nav .st-key-nav button:focus-visible{outline:2px solid #2447de!important;outline-offset:2px}
@keyframes rcNavIn{from{transform:scaleX(.4);opacity:.35}to{transform:scaleX(1);opacity:1}}
.rc-pagehead{display:flex;align-items:flex-end;gap:16px;padding:15px 0 16px!important;margin:0!important}
.rc-pagehead .rc-kicker{margin:0 0 10px!important;font-size:10px;line-height:1.3}
.rc-pagehead h1{font-size:clamp(32px,4.2vw,54px)!important;line-height:1.04!important;padding:0!important;margin:0 0 10px!important;letter-spacing:-.06em!important}
.rc-pagehead p{font-size:14px;line-height:1.45;padding:0!important;margin:0!important;max-width:700px}
.rc-pagehead .rc-page-index b{font-size:26px;line-height:1.1}
.rc-editorial-intro{padding:18px 0 16px}
.rc-editorial-intro h1{padding:0!important;font-size:clamp(39px,6vw,76px)!important}
.rc-panel-title b{font-size:15px;line-height:1.25}
.st-key-studio_library,.st-key-studio_preview,.st-key-studio_result{min-width:0;max-width:100%;background:#fff;border-radius:10px}
.rc-canvas{height:236px}.rc-canvas img{max-height:212px}.rc-canvas .pixel{width:min(192px,85%);height:auto;aspect-ratio:1}
.rc-viewer figcaption{overflow-wrap:anywhere}
.st-key-specimen_picker [role="radiogroup"]{gap:6px!important}
.st-key-specimen_picker label p{font-size:10px!important}
.rc-rule{margin:22px 0 10px}
[data-testid="stHorizontalBlock"]:has(.st-key-studio_library):has(.st-key-studio_preview):has(.st-key-studio_result){gap:14px!important;min-width:0}
@media(max-width:1000px){
 [data-testid="stHorizontalBlock"]:has(.st-key-studio_library):has(.st-key-studio_preview):has(.st-key-studio_result){flex-wrap:wrap!important}
 [data-testid="stHorizontalBlock"]:has(.st-key-studio_library):has(.st-key-studio_preview):has(.st-key-studio_result)>[data-testid="stColumn"]{flex:1 1 calc(50% - 14px)!important;min-width:0!important;width:auto!important}
 [data-testid="stHorizontalBlock"]:has(.st-key-studio_library):has(.st-key-studio_preview):has(.st-key-studio_result)>[data-testid="stColumn"]:last-child{flex:1 1 100%!important}
 .st-key-specimen_picker [role="radiogroup"]{grid-template-columns:repeat(4,minmax(0,1fr))}
}
@media(max-width:640px){
 [data-testid="stMainBlockContainer"],.block-container{padding:2.8rem 16px 2rem!important}
 .st-key-editorial_nav{padding:10px 11px!important}
 .st-key-editorial_nav [data-testid="stHorizontalBlock"],.st-key-editorial_nav[data-testid="stHorizontalBlock"]{justify-content:flex-start!important;gap:6px!important}
 .st-key-editorial_nav .st-key-nav button{padding:6px 8px!important;min-height:32px!important}
 .st-key-editorial_nav .st-key-nav button p,.st-key-editorial_nav .st-key-nav button span{font-size:12px!important}
 .st-key-editorial_nav .st-key-nav button::after{left:8px!important;right:8px!important}
 .rc-pagehead{padding:9px 0 12px!important}
 .rc-pagehead h1{font-size:36px!important}
 .rc-pagehead p{font-size:13px}
 [data-testid="stHorizontalBlock"]:has(.st-key-studio_library):has(.st-key-studio_preview):has(.st-key-studio_result)>[data-testid="stColumn"]{flex:1 1 100%!important;width:100%!important}
 .rc-canvas{height:220px}.rc-canvas img{max-height:195px}
}
@media(max-width:375px){.st-key-editorial_nav .st-key-nav button{padding:6px 6px!important}.rc-pagehead h1{font-size:32px!important}}
@media(prefers-reduced-motion:reduce){.st-key-editorial_nav .st-key-nav button,.st-key-editorial_nav .st-key-nav button::after{transition:none!important;animation:none!important}}
</style>''')
st.html('''<style>
/* Floating editorial navigation, with native Streamlit controls. */
.st-key-editorial_nav{background:rgba(250,250,252,.82)!important;border:1px solid rgba(145,148,159,.25)!important;border-radius:100px!important;padding:7px 10px 7px 17px!important;min-height:54px;box-shadow:0 5px 22px #191b2510;backdrop-filter:blur(20px) saturate(1.3);-webkit-backdrop-filter:blur(20px) saturate(1.3);position:relative;z-index:20}
[data-testid="stVerticalBlock"]>[data-testid="stLayoutWrapper"]:has(>.st-key-editorial_nav){position:sticky;top:3.75rem;z-index:30;overflow:visible!important}
[data-testid="stVerticalBlock"]>.st-key-editorial_nav{position:sticky;top:3.75rem;z-index:30}
.st-key-editorial_nav [data-testid="stHorizontalBlock"],.st-key-editorial_nav[data-testid="stHorizontalBlock"]{gap:5px 14px!important;align-items:center!important;justify-content:space-between!important}
.st-key-editorial_nav .rc-nav-brand{min-height:30px;gap:7px}
.st-key-editorial_nav .rc-nav-mark{width:26px;height:26px;flex-basis:26px;border-radius:6px}
.st-key-editorial_nav .rc-nav-mark svg{width:18px;height:18px}
.st-key-editorial_nav .rc-nav-word{font-size:19px!important;letter-spacing:-.065em}
.st-key-editorial_nav .rc-nav-brand small{display:none}
.st-key-editorial_nav .st-key-nav [role="group"]{gap:2px!important}
.st-key-editorial_nav .st-key-nav button{padding:8px 11px!important;min-height:34px!important;border-radius:100px!important}
.st-key-editorial_nav .st-key-nav button p,.st-key-editorial_nav .st-key-nav button span{font-size:13px!important}
.st-key-editorial_nav .st-key-nav button[aria-pressed="true"],.st-key-editorial_nav .st-key-nav button[aria-selected="true"],.st-key-editorial_nav .st-key-nav button[data-testid*="Active"]{color:#151820!important;background:#e5e6eb9e!important}
.st-key-editorial_nav .st-key-nav button::after{display:none!important}
.st-key-editorial_nav .st-key-nav_launch button{border-radius:100px!important;min-height:37px!important;padding:8px 15px!important;width:auto!important;white-space:nowrap;box-shadow:none!important}
.st-key-editorial_nav .st-key-nav_launch button p{font-size:12px!important;line-height:1.2!important}
.st-key-editorial_nav .st-key-nav_launch button:hover{transform:none!important;background:#2447de!important;border-color:#2447de!important}
.st-key-editorial_nav .st-key-nav_launch button:focus-visible{outline:2px solid #2447de;outline-offset:2px}
.rc-motion-story{display:grid;grid-template-columns:minmax(0,1.06fr) minmax(0,.94fr);min-height:480px;border-radius:12px;overflow:hidden;background:#fff;border:1px solid #dedfe5;align-items:stretch;margin:6px 0 12px}
.rc-motion-media{position:relative;isolation:isolate;height:480px;min-height:0;overflow:hidden;background:#e6e7eb;display:grid;place-items:center;view-timeline-name:--rcMedia;view-timeline-axis:block}
.rc-motion-field{position:absolute;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;width:145%;max-width:900px;transform:rotate(-17deg) translateY(0) scale(1.02);transform-origin:center;will-change:transform}
.rc-motion-tile{min-width:0;aspect-ratio:.77;background:#fff;padding:7px;margin:0;box-shadow:0 3px 10px #1618201a;overflow:hidden;display:flex;flex-direction:column;gap:7px}
.rc-motion-tile:nth-child(4n+2){background:#2447de;color:white}
.rc-motion-tile:nth-child(4n+4){background:#20232c;color:white}
.rc-motion-tile:nth-child(3n){transform:translateY(18px)}
.rc-motion-tile img{display:block;aspect-ratio:1;width:100%;object-fit:contain;image-rendering:pixelated;background:#e5e7ed}
.rc-motion-tile figcaption{font:600 10px/1.15 ui-monospace,monospace;display:flex;justify-content:space-between;gap:4px;color:inherit;white-space:nowrap;overflow:hidden}
.rc-motion-tile .rc-motion-type{font:650 clamp(17px,2.6vw,36px)/.92 Arial,sans-serif;letter-spacing:-.07em;margin:auto 0 1px}
.rc-motion-overlay{position:absolute;z-index:2;bottom:12px;left:12px;right:12px;display:flex;justify-content:space-between;align-items:center;gap:10px;color:#fff;background:#151820dd;border-radius:5px;padding:9px 12px;font:10px/1.4 ui-monospace,monospace;pointer-events:none}
.rc-motion-progress{height:2px;width:55px;background:#ffffff40;display:block;flex-shrink:0}
.rc-motion-progress i{display:block;width:100%;height:2px;background:#fff;transform-origin:left}
.rc-motion-copy{padding:clamp(24px,4.2vw,60px);display:flex;flex-direction:column;justify-content:center;gap:20px;min-width:0}
.rc-motion-copy .rc-motion-heading{font:550 clamp(37px,4.9vw,76px)/.98 Arial,sans-serif;letter-spacing:-.075em;color:#151820;margin:0}
.rc-motion-copy p{font-size:15px;line-height:1.5;color:#626773;margin:0;max-width:370px}
.rc-motion-copy .rc-motion-secondary{align-self:flex-end;max-width:220px;border-top:1px solid #dedfe5;padding-top:10px;font-size:13px}
.rc-motion-link{display:inline-flex;align-items:center;gap:8px;font:500 12px/1.4 ui-monospace,monospace;color:#2447de}
@supports(animation-timeline:view()){
 .rc-motion-field{animation:rcMediaTravel linear both;animation-timeline:--rcMedia;animation-range:entry 0% exit 100%}
 .rc-motion-progress i{animation:rcMediaProgress linear both;animation-timeline:--rcMedia;animation-range:entry 0% exit 100%}
 @keyframes rcMediaTravel{from{transform:rotate(-17deg) translate(-6%,-15%) scale(1.08)}to{transform:rotate(-9deg) translate(5%,16%) scale(1.03)}}
 @keyframes rcMediaProgress{from{transform:scaleX(0)}to{transform:scaleX(1)}}
}
@media(max-width:850px){
 .st-key-editorial_nav{border-radius:18px!important;padding:9px 12px!important}
 .st-key-editorial_nav [data-testid="stHorizontalBlock"],.st-key-editorial_nav[data-testid="stHorizontalBlock"]{gap:6px 10px!important}
 .st-key-editorial_nav .st-key-nav button{padding:6px 8px!important}
 .rc-motion-story{grid-template-columns:1fr;min-height:0}
 .rc-motion-media{height:340px}
 .rc-motion-copy{padding:26px;gap:14px}
 .rc-motion-copy .rc-motion-secondary{align-self:flex-start}
}
@media(max-width:540px){
 .st-key-editorial_nav{border-radius:13px!important}
 [data-testid="stVerticalBlock"]>[data-testid="stLayoutWrapper"]:has(>.st-key-editorial_nav),[data-testid="stVerticalBlock"]>.st-key-editorial_nav{position:relative;top:auto}
 .st-key-editorial_nav .st-key-nav button{padding:5px 7px!important}
 .st-key-editorial_nav .st-key-nav button p,.st-key-editorial_nav .st-key-nav button span{font-size:11px!important}
 .st-key-editorial_nav .st-key-nav_launch button{min-height:32px!important;padding:6px 10px!important}
 .rc-motion-media{height:285px}
 .rc-motion-field{width:153%;gap:6px}
 .rc-motion-tile{padding:5px;gap:4px}
 .rc-motion-tile figcaption{font-size:8px}
 .rc-motion-copy{padding:20px}
}
@media(prefers-reduced-motion:reduce){.rc-motion-field,.rc-motion-progress i{animation:none!important;will-change:auto}.st-key-editorial_nav *{transition:none!important}}
</style>''')
st.html('''<style>
/* Motion edition: a tighter page rhythm and quieter controls. */
[data-testid="stMainBlockContainer"],.block-container{max-width:1320px!important;padding-inline:clamp(16px,3vw,44px)!important}
.st-key-editorial_nav{padding:7px 10px 7px 16px!important;box-shadow:0 4px 16px #1518200b!important}
.st-key-editorial_nav .rc-nav-brand{gap:8px}
.st-key-editorial_nav .st-key-nav button{font-weight:500!important}
.st-key-editorial_nav .st-key-nav button:hover{background:#e8e9ef!important}
.rc-rule{margin:20px 0 10px}
.rc-stat strong{font-variant-numeric:tabular-nums;letter-spacing:-.065em}
.rc-stat{padding-top:15px}
[data-testid="stIFrame"]{border:0;border-radius:0;max-width:100%}
@media(max-width:540px){.st-key-editorial_nav{padding:9px 10px!important}}
</style>''')
st.html('''<style>
.st-key-editorial_nav .rc-nav-mark{position:relative}
.st-key-editorial_nav .rc-nav-mark::before{content:"";position:absolute;inset:5px;border:1.5px solid #fff;border-radius:3px}
.st-key-editorial_nav .rc-nav-mark::after{content:"";position:absolute;width:7px;height:7px;border:1.5px solid #fff;border-radius:50%;top:50%;left:50%;transform:translate(-50%,-50%)}
.st-key-editorial_nav .rc-nav-mark svg{display:none}
.st-key-editorial_nav{margin-bottom:7px!important}
</style>''')
required = [MODELS/'selected_model.json', MODELS/'clip_svm.joblib', SAMPLES/'index.json', SAMPLES/'features.npy', RESULTS, ROOT/'vision.py']
missing = [str(x.relative_to(ROOT)) for x in required if not x.is_file()]
if missing:
    st.error('Paket UI belum digabungkan dengan repository asli. Berkas yang belum ada: '+', '.join(missing))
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
    real=[x for x in INDEX if x['label']=='REAL']
    fake=[x for x in INDEX if x['label']=='FAKE']
    count=min(len(real),len(fake))
    if not count:
        st.caption('Koleksi CIFAKE belum memiliki kedua kelas.')
        return
    frames=[]
    for a,b in zip(real,fake):
        frames.append([{'image':uri(SAMPLES/x['file'],'image/jpeg'),'name':x['source'],'label':LABEL_ID[x['label']]} for x in (a,b)])
    payload=json.dumps(frames,ensure_ascii=True).replace('<',r'\u003c')
    markup='''<!doctype html>
<html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><style>
*{box-sizing:border-box}body{margin:0;font-family:Arial,Helvetica,sans-serif;color:#151820;background:#f6f6f8}
.stage{position:relative;height:360px;display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:2px;border-radius:10px;overflow:hidden;background:#dedfe5;isolation:isolate;--mx:0px;--my:0px}
.frame{position:relative;overflow:hidden;background:#20242e;min-width:0;isolation:isolate}.frame:nth-child(2){background:#393d47}
.layer{position:absolute;inset:0;display:grid;place-items:center;opacity:0;clip-path:inset(0 100% 0 0);transition:opacity .65s ease,clip-path .85s cubic-bezier(.2,.7,.15,1)}
.frame:nth-child(2) .layer{clip-path:inset(0 0 0 100%)}.layer.on,.frame:nth-child(2) .layer.on{opacity:1;clip-path:inset(0)}
.layer::before{content:"";position:absolute;inset:0;background:var(--texture) center/cover;filter:blur(34px) saturate(.65);transform:scale(1.25);opacity:.42}
.layer::after{content:"";position:absolute;inset:0;background:linear-gradient(135deg,#10131c45,#10131c10 55%,#10131c70);pointer-events:none}
.layer img{display:block;width:min(65%,230px);aspect-ratio:1;object-fit:contain;image-rendering:pixelated;position:relative;z-index:1;box-shadow:0 16px 36px #11141e40;transform:translate(var(--mx),var(--my)) scale(.97);transition:transform .65s cubic-bezier(.2,.7,.15,1)}
.layer.on img{transform:translate(var(--mx),var(--my)) scale(1)}
.meta{position:absolute;inset:15px 15px auto;z-index:3;display:flex;justify-content:space-between;align-items:start;gap:6px;color:white;font:10px/1.4 monospace;letter-spacing:.06em}
.meta strong{font:500 16px Arial;letter-spacing:-.03em}.source{position:absolute;left:15px;right:15px;bottom:15px;color:white;font:10px/1.4 monospace;z-index:3;overflow-wrap:anywhere}
.cursor{position:absolute;width:52px;height:52px;display:grid;place-items:center;border:1px solid #ffffffad;background:#151820b8;color:white;font:9px monospace;border-radius:50%;pointer-events:none;z-index:5;opacity:0;transform:translate(-50%,-50%) scale(.85);transition:opacity .2s,transform .2s}
.stage:hover .cursor{opacity:1;transform:translate(-50%,-50%) scale(1)}
.controls{min-height:58px;display:flex;align-items:center;justify-content:space-between;gap:12px;border-bottom:1px solid #dedfe5;padding:8px 2px}
.detail{display:flex;align-items:center;gap:12px;min-width:0}.count{font:500 17px Arial;white-space:nowrap}.count small{font-size:11px;color:#626773}
.progress{height:2px;width:clamp(24px,12vw,130px);background:#dedfe5;overflow:hidden}.progress i{display:block;height:100%;width:0;background:#2447de;transform-origin:left}
.note{font:10px/1.35 monospace;color:#626773;max-width:260px}
.actions{display:flex;gap:4px;align-items:center;flex-shrink:0}.actions button{border:1px solid #dedfe5;border-radius:100px;background:white;min-width:32px;height:32px;color:#151820;cursor:pointer;font:13px Arial;transition:background .2s,transform .2s;display:grid;place-items:center}
.actions button:hover{background:#151820;color:#fff;transform:translateY(-1px)}.actions button:focus-visible{outline:2px solid #2447de;outline-offset:2px}
@media(max-width:640px){.stage{height:360px}.layer img{width:min(78%,180px)}.meta{inset:12px 9px auto;font-size:8px}.meta strong{font-size:13px}.source{left:9px;right:9px;font-size:8px}.controls{gap:5px}.detail{gap:7px}.note{display:none}}
@media(max-width:330px){.progress{display:none}.count{font-size:13px}.actions button{min-width:28px;height:28px}}
@media(pointer:coarse),(prefers-reduced-motion:reduce){.cursor{display:none}}
@media(prefers-reduced-motion:reduce){.layer,.layer img,.actions button{transition:none!important;transform:none!important}}
</style></head><body>
<main class="stage" id="stage" aria-label="Perbandingan sampel CIFAKE asli dan sintetis">
<section class="frame" id="real"><div class="meta"><strong>ASLI</strong><span>01 / SUMBER</span></div><div class="source"></div></section>
<section class="frame" id="fake"><div class="meta"><strong>SINTETIS</strong><span>02 / SUMBER</span></div><div class="source"></div></section>
<div class="cursor" id="cursor" aria-hidden="true">LIHAT</div></main>
<div class="controls"><div class="detail"><span class="count" id="count" aria-live="polite"></span><div class="progress" aria-hidden="true"><i id="progress"></i></div><span class="note">CIFAKE / sampel asli 32 × 32 piksel</span></div><div class="actions"><button id="prev" aria-label="Pasangan sebelumnya">←</button><button id="play" aria-label="Jeda animasi" aria-pressed="false">Ⅱ</button><button id="next" aria-label="Pasangan berikutnya">→</button></div></div>
<script>
const frames=__DATA__,stage=document.querySelector('#stage'),panels=[document.querySelector('#real'),document.querySelector('#fake')],count=document.querySelector('#count'),progress=document.querySelector('#progress'),play=document.querySelector('#play'),cursor=document.querySelector('#cursor'),reduce=matchMedia('(prefers-reduced-motion: reduce)');
let index=0,paused=reduce.matches,visible=true,elapsed=0,last=0;
const duration=5200;
function makeLayer(item){const layer=document.createElement('div');layer.className='layer';layer.style.setProperty('--texture','url("'+item.image+'")');const img=document.createElement('img');img.src=item.image;img.alt='CIFAKE '+item.label+' '+item.name;layer.append(img);return layer}
function show(next){index=(next+frames.length)%frames.length;elapsed=0;panels.forEach((panel,i)=>{const item=frames[index][i],old=panel.querySelectorAll('.layer'),layer=makeLayer(item);old.forEach(x=>{x.classList.remove('on');setTimeout(()=>x.remove(),900)});panel.prepend(layer);panel.querySelector('.source').textContent=item.name+' · 32 × 32';requestAnimationFrame(()=>requestAnimationFrame(()=>layer.classList.add('on')))});count.textContent=String(index+1).padStart(2,'0')+' / '+String(frames.length).padStart(2,'0');progress.style.width='0%'}
function sync(){play.textContent=paused?'▷':'Ⅱ';play.setAttribute('aria-label',paused?'Putar animasi':'Jeda animasi');play.setAttribute('aria-pressed',String(paused))}
function loop(t){if(!last)last=t;const dt=Math.min(t-last,100);last=t;if(!paused&&visible&&!document.hidden){elapsed+=dt;if(elapsed>=duration)show(index+1);progress.style.width=(elapsed/duration*100)+'%'}requestAnimationFrame(loop)}
document.querySelector('#prev').onclick=()=>show(index-1);document.querySelector('#next').onclick=()=>show(index+1);play.onclick=()=>{paused=!paused;sync()};reduce.addEventListener('change',e=>{paused=e.matches;sync()});if('IntersectionObserver' in window)new IntersectionObserver(entries=>{visible=entries[0].isIntersecting},{threshold:.05}).observe(stage);
let tx=0,ty=0,x=0,y=0,raf=0;function paint(){x+=(tx-x)*.12;y+=(ty-y)*.12;stage.style.setProperty('--mx',x+'px');stage.style.setProperty('--my',y+'px');if(Math.abs(tx-x)+Math.abs(ty-y)>.1){raf=requestAnimationFrame(paint)}else{raf=0}}function schedule(){if(!raf)raf=requestAnimationFrame(paint)}
stage.addEventListener('pointermove',e=>{if(reduce.matches||e.pointerType==='touch')return;const r=stage.getBoundingClientRect();tx=(e.clientX-r.left-r.width/2)*.028;ty=(e.clientY-r.top-r.height/2)*.045;cursor.style.left=(e.clientX-r.left)+'px';cursor.style.top=(e.clientY-r.top)+'px';schedule()});stage.addEventListener('pointerleave',()=>{tx=ty=0;schedule()});show(0);sync();requestAnimationFrame(loop);
</script></body></html>'''
    components.html(markup.replace('__DATA__',payload),height=425,scrolling=False)


def gallery(indices):
    return '<div class="rc-gallery">'+''.join(f'<figure><img src="{uri(SAMPLES/INDEX[i]["file"],"image/jpeg")}" alt="CIFAKE {escape(LABEL_ID[INDEX[i]["label"]])}"><figcaption>{escape(LABEL_ID[INDEX[i]["label"]])} / {i+1:02d}</figcaption></figure>' for i in indices if i<len(INDEX))+'</div>'

def stat(label,value,note):
    html(f'<div class="rc-stat rc-reveal"><div class="rc-label">{label}</div><strong>{value}</strong><small>{note}</small></div>')

def pct(v):
    from decimal import Decimal, ROUND_HALF_UP
    return f'{(Decimal(str(v))*100).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)}%'

def section(num,title):
    html(f'<div class="rc-rule rc-reveal"><span class="rc-kicker">{num} / {title}</span><span class="rc-meta">Penelitian CIFAKE · 2026</span></div>')

def pipeline():
    icons=['<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8" cy="8" r="2"/><path d="m3 17 6-6 4 4 3-3 5 5"/>','<rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 1v4m6-4v4M9 19v4m6-4v4M1 9h4m-4 6h4m14-6h4m-4 6h4"/>','<path d="M4 4h16M4 10h10M4 16h16M4 22h10"/>','<path d="m4 20 16-16M4 8h4m-2-2v4m10 8h4m-2-2v4"/>']
    stages=[('01','Citra masukan','CIFAKE / JPG & PNG'),('02','Ekstraktor visual','CLIP ViT-B/32 · bobot tetap'),('03','Vektor fitur','512 fitur · StandardScaler'),('04','SVM linear','ASLI / SINTETIS · C = 1')]
    html('<div class="rc-pipeline rc-reveal">'+''.join(f'<div class="rc-step"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round">{icon}</svg><span class="rc-label">{n}</span><b>{title}</b><p>{description}</p></div>' for (n,title,description),icon in zip(stages,icons))+'</div>')

def scroll_motion_story():
    scene=ROOT/'assets'/'scroll_motion.html'
    if not scene.is_file() or not INDEX:
        hero_motion()
        return
    cards=[]
    for j in [0,4,2,6,5,1,7,3,2,7,0,5,6,3,4,1]:
        item=INDEX[j % len(INDEX)]
        label=escape(LABEL_ID[item['label']])
        cards.append(f'<figure><img src="{uri(SAMPLES/item["file"],"image/jpeg")}" alt="CIFAKE: {label}"><figcaption>{j+1:02d} / {label.upper()}</figcaption></figure>')
    st.html(scene.read_text(encoding='utf-8').replace('__CARDS__',''.join(cards)))

def overview():
    scroll_motion_story()
    section('01','Ringkasan penelitian')
    a,b,c=st.columns(3,gap='medium')
    with a:stat('Akurasi pengujian',pct(chosen.test_accuracy),'Model terpilih · 4.000 gambar uji')
    with b:stat('Macro-F1 validasi',pct(chosen.val_macro_f1),'Dasar pemilihan model')
    with c:stat('Jumlah data penelitian','22.000','16.000 latih / 2.000 val / 4.000 uji')
    section('02','Perbandingan citra asli dan sintetis')
    hero_motion()
    section('03','Dari piksel ke prediksi');pipeline()
    section('04','Ruang lingkup penelitian')
    st.markdown('**Mengapa CLIP?** Pada eksperimen ini, pergantian encoder dari ResNet-18 ke CLIP memberi selisih Macro-F1 sekitar 4,55–4,60 poin persentase. Bobot ekstraktor fitur tidak diubah; hanya pengklasifikasi linear yang dilatih.')
    st.caption('Model merupakan prototipe penelitian pada CIFAKE (32 × 32 piksel), bukan alat autentikasi universal.')

def preview(image,name,pixelated):
    thumb=image.copy();thumb.thumbnail((900,650));buf=io.BytesIO();thumb.save(buf,format='PNG')
    encoded=base64.b64encode(buf.getvalue()).decode('ascii')
    html(f'<figure class="rc-viewer"><div class="rc-canvas"><img class="{"pixel" if pixelated else "photo"}" alt="Pratinjau gambar" src="data:image/png;base64,{encoded}"></div><figcaption><strong>{escape(name)}</strong><span>{image.width} × {image.height} px · RGB</span></figcaption></figure>')

def finding(result,item):
    label,score=result
    html(f'<div class="rc-reading {"fake" if label=="FAKE" else "real"}"><div class="rc-label">HASIL / PREDIKSI MODEL</div><h2>{LABEL_ID[label].upper()}</h2><div>{DISPLAY[label]}</div><div class="rc-score"><span>Margin keputusan SVM</span><b>{score:+.3f}</b></div></div>')
    if item:
        truth=item['label'];st.write(f'Label data: **{LABEL_ID[truth]}** · '+('prediksi sesuai' if truth==label else 'prediksi berbeda'))
    st.caption('Skor positif mengarah ke kelas sintetis; skor negatif ke kelas asli. Margin SVM bukan probabilitas.')


def page_heading(number,title,description):
    html(f'<header class="rc-pagehead"><div><div class="rc-kicker">RUANG CITRA / STUDIO PENELITIAN</div><h1>{escape(title)}</h1><p>{escape(description)}</p></div><div class="rc-page-index"><b>{number}</b> / 04 · CIFAKE</div></header>')

def panel_heading(title,tag):
    html(f'<div class="rc-panel-title"><b>{escape(title)}</b><span>{escape(tag)}</span></div>')

def idle_visual():
    # Original vector illustration of the inference flow, not an observed feature plot.
    pixels=''.join(f'<rect x="{14+c*11}" y="{36+r*11}" width="9" height="9" rx="1" fill="{["#2447de","#a9b8ed","#d3d9eb","#151820"][((r*7+c*3)%4)]}"/>' for r in range(4) for c in range(4))
    nodes=''.join(f'<circle class="node" cx="{110+c*10}" cy="{34+r*12}" r="3" fill="{("#2447de" if (c+r)%3 else "#a9b8ed")}"/>' for r in range(4) for c in range(3))
    html('<div class="rc-idle"><svg viewBox="0 0 244 105" role="img" aria-label="Ilustrasi piksel, vektor fitur visual dan batas klasifikasi SVM"><g fill="none" stroke="#c8cddb"><rect x="7" y="27" width="58" height="58" rx="5"/><rect x="101" y="26" width="43" height="58" rx="5"/><rect x="177" y="26" width="60" height="58" rx="5"/></g>'+pixels+nodes+'<g fill="none" stroke="#2447de" stroke-width="1.3"><path class="signal" d="M65 56H100M144 56h33"/><path d="m94 52 6 4-6 4m77-8 6 4-6 4M186 76l42-42"/></g><g fill="#2447de"><circle cx="190" cy="40" r="3"/><circle cx="200" cy="48" r="3"/><circle cx="192" cy="54" r="3"/></g><g fill="#a83d25"><circle cx="224" cy="62" r="3"/><circle cx="214" cy="70" r="3"/><circle cx="227" cy="73" r="3"/></g><g fill="#626773" font-size="7" font-family="Arial" text-anchor="middle"><text x="36" y="17">PIKSEL</text><text x="122" y="17">VEKTOR FITUR</text><text x="207" y="17">SVM</text><text x="36" y="98">CITRA</text><text x="122" y="98">512 FITUR</text><text x="207" y="98">ASLI / SINTETIS</text></g></svg><strong>Siap dianalisis</strong><p>Jalankan prediksi untuk melihat label dan margin keputusan. Ilustrasi di atas bukan peta panas atau sebaran fitur aktual.</p></div>')

def comparison_visual():
    html('''<figure class="rc-research-graphic"><svg viewBox="0 0 680 210" role="img" aria-label="Dua ekstraktor fitur berbobot tetap, masing-masing dua pengklasifikasi linear, empat skenario">
    <g fill="none" stroke="#aab3c8" stroke-width="1.6" stroke-linecap="round"><path class="edge" d="M130 105h35V50h40M165 105v55h40M350 50h30v-22h50M380 50v24h50M350 160h30v-24h50M380 160v24h50"/></g>
    <g fill="#f4f5f8" stroke="#d9dce5"><rect x="12" y="73" width="118" height="64" rx="7"/><rect x="205" y="19" width="145" height="62" rx="7"/><rect x="205" y="129" width="145" height="62" rx="7"/><rect x="430" y="6" width="170" height="43" rx="7"/><rect x="430" y="53" width="170" height="43" rx="7"/><rect x="430" y="114" width="170" height="43" rx="7"/></g>
    <rect x="430" y="161" width="170" height="43" rx="7" fill="#e7ecff" stroke="#2447de"/>
    <g font-family="Arial" fill="#151820" font-size="13" text-anchor="middle"><text x="71" y="101">CIFAKE</text><text x="71" y="116" font-size="10" fill="#626773">pembagian data sama</text><text x="277" y="45">ResNet-18</text><text x="277" y="61" font-size="10" fill="#626773">bobot tetap · 512D</text><text x="277" y="155">CLIP ViT-B/32</text><text x="277" y="171" font-size="10" fill="#626773">bobot tetap · 512D</text><text x="515" y="32">Regresi logistik</text><text x="515" y="79">SVM linear</text><text x="515" y="140">Regresi logistik</text><text x="515" y="187" fill="#2447de">SVM linear</text></g>
    <g font-family="monospace" font-size="10" fill="#626773"><text x="617" y="32">S1</text><text x="617" y="79">S2</text><text x="617" y="140">S3</text><text x="617" y="187" fill="#2447de">S4</text></g></svg><figcaption class="rc-label">Skema konseptual · StandardScaler disesuaikan pada data latih masing-masing skenario · S4 dipilih berdasarkan Macro-F1 validasi</figcaption></figure>''')

def analysis():
    page_heading('02','Analisis gambar','Pilih sampel atau unggah gambar, lalu jalankan model CLIP + SVM linear yang sudah dilatih.')
    source=st.radio('Sumber gambar',['Koleksi CIFAKE','Gambar sendiri'],horizontal=True,key='source',width='stretch')
    library, viewer, output = st.columns([1.05,1.20,1.0],gap='medium')
    item=None
    image=None
    name=''
    fingerprint=None
    with library:
        with st.container(border=True,key='studio_library'):
            panel_heading('Koleksi gambar' if source=='Koleksi CIFAKE' else 'Unggah gambar','01 / MASUKAN')
            if source=='Koleksi CIFAKE':
                def specimen_label(j):
                    entry=INDEX[j]
                    return f'![Sampel {j+1}]({uri(SAMPLES/entry["file"],"image/jpeg")}) {j+1:02d} · {LABEL_ID[entry["label"]]}'
                i=st.radio('Pilih spesimen',list(range(len(INDEX))),index=min(1,len(INDEX)-1),format_func=specimen_label,key='specimen_picker',horizontal=True,label_visibility='collapsed',width='stretch')
                item=INDEX[i]
                name=item['source']
                fingerprint=f'cifake:{i}'
                with Image.open(SAMPLES/item['file']) as raw:
                    image=raw.convert('RGB')
                st.caption(f'Spesimen {i+1:02d} · {LABEL_ID[item["label"]]} · {name}')
                st.caption('CIFAKE beresolusi asli 32 × 32 piksel. Tampilan diperbesar tanpa mengubah data.')
            else:
                upload=st.file_uploader('Pilih JPG atau PNG',type=['jpg','jpeg','png'],help='Maksimal 10 MB dan 20 megapiksel.',key='studio_upload')
                if upload is not None:
                    try:
                        if upload.size>10*1024*1024:raise ValueError('Berkas lebih dari 10 MB.')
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
            panel_heading('Pratinjau','02 / PRATINJAU')
            if image is not None:
                preview(image,name,item is not None)
            else:
                html('<div class="rc-idle" style="min-height:260px;display:grid;place-items:center;text-align:center"><div><svg viewBox="0 0 80 80" style="width:64px;margin:auto" fill="none" stroke="#626773" stroke-width="1.5"><rect x="12" y="12" width="56" height="56" rx="6"/><circle cx="28" cy="29" r="6"/><path d="m12 58 19-20 11 11 9-9 17 18"/></svg><strong>Belum ada gambar</strong><p>Unggah berkas untuk membuka pratinjau.</p></div></div>')
    with output:
        with st.container(border=True,key='studio_result'):
            panel_heading('Prediksi model','03 / HASIL')
            html('<div class="rc-kicker">CLIP ViT-B/32 + SVM LINEAR</div>')
            if st.button('Jalankan prediksi ↗',type='primary',width='stretch',disabled=image is None,key='run_prediction'):
                st.session_state.pop('last_result',None)
                try:
                    with st.spinner('Mengambil vektor fitur dan menjalankan SVM…' if item is not None else 'Mengekstrak fitur CLIP dan menjalankan SVM…'):
                        vec=sample_features()[i:i+1] if item is not None else extract(image)
                        st.session_state.last_result=(fingerprint,classify(vec))
                except Exception as exc:
                    st.error('Analisis gagal. Periksa model, simpanan fitur, dan akses unduhan bobot CLIP.')
                    with st.expander('Detail teknis'):st.code(str(exc))
            saved=st.session_state.get('last_result')
            if image is not None and saved and saved[0]==fingerprint:
                finding(saved[1],item)
            else:
                idle_visual()
            st.caption('Sumber fitur: vektor fitur CIFAKE yang tersimpan.' if item is not None else 'Sumber fitur: piksel unggahan melalui ekstraktor fitur asli.')
    section('02','Alur klasifikasi');pipeline()
    st.caption('Prediksi di luar distribusi CIFAKE belum tervalidasi; label dan margin SVM bukan bukti autentikasi atau probabilitas.')

def evaluation():
    page_heading('03','Hasil eksperimen','Empat skenario pada data uji yang sama. Model dipilih berdasarkan Macro-F1 validasi, bukan nilai uji tertinggi.')
    a,b,c=st.columns(3)
    with a:stat('Macro-F1 pengujian',pct(chosen.test_macro_f1),'CLIP + Linear SVM')
    with b:stat('Prediksi benar',f'{int(chosen.tn+chosen.tp):,}'.replace(',','.'),'Dari 4.000 citra uji')
    with c:stat('Macro-F1 validasi',pct(chosen.val_macro_f1),'Tertinggi pada validasi')
    section('01','Perbandingan empat skenario')
    metric=st.radio('Metrik',['Macro-F1 uji','Macro-F1 validasi','Akurasi uji'],horizontal=True)
    field={'Macro-F1 uji':'test_macro_f1','Macro-F1 validasi':'val_macro_f1','Akurasi uji':'test_accuracy'}[metric]
    for r in DATA.itertuples(index=False):
        v=float(getattr(r,field)); selected=' · model terpilih' if r.scenario==CONFIG['model_key'] else ''
        html(f'<div class="rc-bar-row"><div class="rc-bar-head"><span>{NAMES[r.scenario]}{selected}</span><strong>{pct(v)}</strong></div><div class="rc-track"><div class="rc-fill {"clip" if r.backbone=="clip" else ""}" style="width:{100*v:.3f}%"></div></div></div>')
    st.caption('Skala 0–100%. CLIP + LR mendapat Macro-F1 uji tertinggi (94,07%); CLIP + SVM menang pada validasi (94,30%).')
    table=DATA[['scenario','val_macro_f1','test_macro_f1','test_accuracy','best_C','train_seconds']].copy();table['scenario']=table['scenario'].map(NAMES)
    for col in ['val_macro_f1','test_macro_f1','test_accuracy']:table[col]=table[col].map(pct)
    table['train_seconds']=table['train_seconds'].round(2)
    table.columns=['Skenario','F1 validasi','F1 uji','Akurasi uji','C','Pelatihan (detik)'];st.dataframe(table,hide_index=True,width='stretch')
    st.caption('Pelatihan (detik) adalah waktu melatih pengklasifikasi terpilih pada vektor fitur yang sudah diekstrak, bukan latensi aplikasi.')
    section('02','Matriks konfusi / S4 terpilih')
    a,b=st.columns([1,1])
    with a:
        cells=[('Aktual asli → Prediksi asli',chosen.tn,False),('Aktual asli → Prediksi sintetis',chosen.fp,True),('Aktual sintetis → Prediksi asli',chosen.fn,True),('Aktual sintetis → Prediksi sintetis',chosen.tp,False)]
        html('<div class="rc-matrix">'+''.join(f'<div class="rc-cell {"err" if err else ""}"><strong>{int(v):,}</strong><span>{label}</span></div>' for label,v,err in cells)+'</div>')
    with b:
        st.markdown(f'**{int(chosen.fp)} positif palsu** — gambar asli diprediksi sintetis.\n\n**{int(chosen.fn)} negatif palsu** — gambar sintetis diprediksi asli.\n\nKedua jenis kesalahan menunjukkan model tidak dapat menjamin keaslian gambar.')
    st.caption('Sumber: hasil_4_skenario_corrected.csv · benih acak 42 · evaluasi data uji terpisah CIFAKE.')

def methodology():
    page_heading('04','Metodologi penelitian','Kumpulan data, representasi visual, model klasifikasi, dan batas evaluasi penelitian.')
    st.markdown('**Perbandingan Representasi Visual ResNet-18 dan CLIP untuk Klasifikasi Gambar Asli dan Gambar Buatan AI.**')
    section('01','Kumpulan data');html(gallery([0,4,1,5]))
    st.caption('Empat spesimen dari koleksi CIFAKE pada repositori proyek.')
    st.markdown('CIFAKE: 120.000 gambar RGB 32 × 32. Penelitian menggunakan bagian data seimbang 22.000 gambar. Gambar asli berasal dari CIFAR-10, sedangkan gambar sintetis berasal dari Stable Diffusion 1.4.')
    st.dataframe(pd.DataFrame({'Pembagian':['Latih','Validasi','Uji'],'Asli':[8000,1000,2000],'Sintetis':[8000,1000,2000],'Total':[16000,2000,4000]}),hide_index=True,width='stretch')
    section('02','Pembelajaran transfer');comparison_visual()
    st.markdown('ResNet-18 dan CLIP ViT-B/32 dipakai sebagai ekstraktor fitur berbobot tetap (masing-masing 512 dimensi). Tidak ada penyesuaian bobot model dasar. StandardScaler disesuaikan pada fitur latih. Regresi logistik dan SVM linear dilatih dengan C = 0,01; 0,1; 1; 10. Pemilihan didasarkan pada Macro-F1 validasi.')
    section('03','Keterbatasan')
    st.markdown('Evaluasi satu kumpulan data dan satu benih acak. Belum ada evaluasi model pembangkit gambar lain, audit duplikasi tingkat konten secara menyeluruh, kalibrasi probabilitas, atau pengujian latensi lintas perangkat.')

if 'route' not in st.session_state:st.session_state.route='Overview'
# Widget state is changed via callback before render, not after widget instantiation.
def navigate():
    st.session_state.route=st.session_state.nav or 'Overview'
if st.session_state.get('nav') != st.session_state.route:
    st.session_state.nav=st.session_state.route
with st.container(key='editorial_nav',horizontal=True,horizontal_alignment='distribute',vertical_alignment='center',gap='small'):
    st.html('<div class="rc-nav-brand"><span class="rc-nav-mark"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="M3 9V3h6m6 0h6v6m0 6v6h-6M9 21H3v-6"/><circle cx="12" cy="12" r="4"/></svg></span><div><div class="rc-nav-word">ruang.citra</div><small>PENELITIAN VISUAL / UMM</small></div></div>',width='content')
    st.segmented_control('Navigasi',['Overview','Analisis gambar','Hasil eksperimen','Metodologi'],format_func=lambda name:{'Overview':'Beranda','Analisis gambar':'Analisis','Hasil eksperimen':'Hasil eksperimen','Metodologi':'Metodologi'}[name],key='nav',on_change=navigate,label_visibility='collapsed',width='content')
    st.button('Buka analisis ↗',type='primary',key='nav_launch',width='content',on_click=lambda: st.session_state.update(route='Analisis gambar'))
{'Overview':overview,'Analisis gambar':analysis,'Hasil eksperimen':evaluation,'Metodologi':methodology}[st.session_state.route]()
html('<div class="rc-rule"><span class="rc-meta">Ahmad Hamdan Hamidiy &amp; Asfa Ahmad<br>Proyek Akhir Pembelajaran Mesin / UMM</span><span class="rc-meta">RUANG.CITRA / 2026</span></div>')
