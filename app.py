"""
MeetBrief AI - Streamlit frontend (single file).
Reuses run_pipeline() (main.py) and ask_question() (core/rag_engine.py).
Requires: streamlit >= 1.40
Run with:  streamlit run app.py
"""

import html
import json
import os
import re
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import streamlit as st

from main import run_pipeline
from core.rag_engine import ask_question, build_rag_chain

APP_NAME = "MeetBrief AI"
TAGLINE = "Turn conversations into actionable intelligence."
VERSION = "v1.0.0"
HISTORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "meetings.json")
AUDIO_TYPES = ["mp3", "wav", "m4a", "mp4", "webm", "mpeg", "mpga", "ogg", "flac", "mkv", "mov"]
SUGGESTIONS = [
    "What were the main topics discussed?",
    "What decisions were made?",
    "What action items were assigned?",
    "What questions remain unresolved?",
    "Give me a short meeting recap.",
]
PAGES = [
    ("Dashboard", ":material/dashboard:"),
    ("New Meeting", ":material/add_circle:"),
    ("Meeting History", ":material/history:"),
    ("Settings", ":material/settings:"),
]

st.set_page_config(
    page_title=f"{APP_NAME} · AI Meeting Assistant",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Design system: dark-glass aesthetic, 8px grid, crisp contrast
# --------------------------------------------------------------------------- #
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --bg: #080A0F;
  --side: #0D1017;
  --card: #131722;
  --card-hover: #181D2B;
  --inset: #0B0E15;
  --p: #6366F1;
  --s: #8B5CF6;
  --t: #F8FAFC;
  --t2: #94A3B8;
  --t3: #64748B;
  --bd: rgba(255, 255, 255, 0.08);
  --bd2: rgba(255, 255, 255, 0.14);
  --ok: #34D399;
  --grad: linear-gradient(135deg, #6366F1 0%, #8B5CF6 100%);
}

html, body, .stApp, input, textarea {
  font-family: 'Inter', system-ui, -apple-system, sans-serif;
}

html, body, .stApp, [data-testid="stAppViewContainer"], section[data-testid="stMain"], section[data-testid="stSidebar"] > div {
  scroll-behavior: smooth;
  -webkit-overflow-scrolling: touch;
}

[data-testid="stAppViewContainer"], section[data-testid="stMain"] {
  overscroll-behavior-y: smooth;
}

[data-testid="stIconMaterial"],
.material-symbols-rounded,
.material-icons {
  font-family: 'Material Symbols Rounded', 'Material Icons' !important;
  font-feature-settings: 'liga' 1 !important;
  font-variation-settings: 'FILL' 0, 'wght' 400, 'GRAD' 0, 'opsz' 20;
  line-height: 1 !important;
  flex-shrink: 0;
}

.stApp {
  background:
    radial-gradient(960px 460px at 88% -6%, rgba(99, 102, 241, 0.16), transparent 62%),
    radial-gradient(640px 360px at 12% 10%, rgba(139, 92, 246, 0.08), transparent 60%),
    var(--bg);
  color: var(--t);
  -webkit-font-smoothing: antialiased;
  font-size: 15px;
  line-height: 1.6;
}

#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"], [data-testid="stAppDeployButton"] {
  display: none !important;
}

header[data-testid="stHeader"] {
  background: transparent !important;
  height: 3rem;
}

[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapseButton"] {
  visibility: visible !important;
  opacity: 1 !important;
  color: var(--t2) !important;
  border-radius: 8px !important;
}

[data-testid="stExpandSidebarButton"]:hover,
[data-testid="stSidebarCollapseButton"]:hover {
  color: var(--t) !important;
  background: rgba(255, 255, 255, 0.06) !important;
}

.block-container {
  padding: 2rem 3rem 5rem;
  max-width: 1220px;
}

@media (max-width: 768px) {
  .block-container { padding: 1.25rem 1rem 4rem; }
}

h1, h2, h3, h4, h5 {
  color: var(--t) !important;
  letter-spacing: -0.02em;
  font-weight: 600 !important;
}

h3 { font-size: 19px !important; margin: 28px 0 12px !important; padding: 0 !important; }
h4 { font-size: 15px !important; margin: 0 0 8px !important; }
hr { border-color: var(--bd); }

::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-thumb { background: rgba(255, 255, 255, 0.14); border-radius: 8px; }

@media (prefers-reduced-motion: no-preference) {
  .block-container { animation: fadeInUp .3s ease-out; }
}
@keyframes fadeInUp {
  from { opacity: 0; transform: translateY(6px); }
  to { opacity: 1; transform: none; }
}

/* ---- Sidebar ---- */
section[data-testid="stSidebar"] {
  background: var(--side);
  border-right: 1px solid var(--bd);
}

section[data-testid="stSidebar"][aria-expanded="true"] {
  min-width: 268px !important;
  max-width: 268px !important;
}

section[data-testid="stSidebar"] > div {
  padding: 12px 14px;
}

.brand {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 6px 8px 4px;
}

.logo {
  width: 38px;
  height: 38px;
  border-radius: 11px;
  display: grid;
  place-items: center;
  background: var(--grad);
  box-shadow: 0 8px 22px rgba(99, 102, 241, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.25);
  color: #fff;
  flex-shrink: 0;
}

.brand-name { font-weight: 700; font-size: 18.5px; letter-spacing: -0.025em; color: var(--t); }
.brand-tag { color: var(--t2); font-size: 13px; line-height: 1.5; padding: 6px 8px 20px; }
.nav-label {
  color: var(--t3);
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  padding: 8px 10px 8px;
}

section[data-testid="stSidebar"] .stButton > button {
  width: 100%;
  justify-content: flex-start !important;
  gap: 12px;
  background: transparent;
  border: 1px solid transparent;
  color: var(--t2);
  font-weight: 500;
  font-size: 15.5px !important;
  padding: 11px 14px !important;
  min-height: 44px;
  border-radius: 10px;
  box-shadow: none;
  transition: background 0.15s, color 0.15s, border-color 0.15s;
}

section[data-testid="stSidebar"] .stButton > button p {
  margin: 0;
  font-size: 15.5px !important;
  font-weight: 500;
}

section[data-testid="stSidebar"] .stButton > button:hover {
  background: rgba(255, 255, 255, 0.05);
  color: var(--t);
  border-color: transparent;
}

section[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"],
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background: rgba(99, 102, 241, 0.16);
  color: #fff;
  border-color: rgba(99, 102, 241, 0.38);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06);
}

section[data-testid="stSidebar"] .stButton > button p { margin: 0; }

.side-foot {
  margin-top: 28px;
  padding: 12px 10px 4px;
  border-top: 1px solid var(--bd);
  color: var(--t3);
  font-size: 12px;
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.side-status { display: flex; align-items: center; gap: 8px; }
.dot { width: 7px; height: 7px; border-radius: 50%; background: var(--ok); box-shadow: 0 0 8px var(--ok); }

/* ---- Page header ---- */
.eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  color: #A5B4FC;
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  margin-bottom: 8px;
}

.page-title {
  font-size: 30px;
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.18;
  margin: 0 0 8px;
  background: linear-gradient(180deg, #FFFFFF 0%, #CBD5E1 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}

.page-sub { color: var(--t2); font-size: 15px; max-width: 640px; margin: 0 0 24px; }
.hero-wrap { padding: 0 0 4px; }

/* ---- Buttons ---- */
.stButton > button, .stDownloadButton > button {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  border-radius: 10px;
  border: 1px solid var(--bd2);
  background: var(--card);
  color: var(--t);
  font-family: 'Inter', system-ui, -apple-system, sans-serif;
  font-weight: 500;
  font-size: 14px;
  padding: 8px 16px;
  min-height: 40px;
  transition: all 0.16s ease;
}

/* BaseWeb dropdown popover dark theme */
[data-baseweb="popover"] > div,
[data-baseweb="menu"] {
  background: var(--card) !important;
  border: 1px solid var(--bd2) !important;
  border-radius: 10px !important;
  color: var(--t) !important;
}

[data-baseweb="menu"] li:hover {
  background: rgba(99, 102, 241, 0.14) !important;
}

.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: rgba(99, 102, 241, 0.65);
  color: #fff;
  background: var(--card-hover);
}

.stButton > button:focus-visible { outline: 2px solid var(--p); outline-offset: 2px; }
.stButton > button:disabled { opacity: 0.45; cursor: not-allowed; }

[data-testid="stMain"] .stButton > button[data-testid="stBaseButton-primary"],
[data-testid="stMain"] .stButton > button[kind="primary"] {
  background: var(--grad) !important;
  border: none !important;
  color: #fff !important;
  font-weight: 600 !important;
  box-shadow: 0 8px 24px rgba(99, 102, 241, 0.32), inset 0 1px 0 rgba(255, 255, 255, 0.22);
}

[data-testid="stMain"] .stButton > button[data-testid="stBaseButton-primary"]:hover,
[data-testid="stMain"] .stButton > button[kind="primary"]:hover {
  filter: brightness(1.08);
  transform: translateY(-1px);
  box-shadow: 0 10px 28px rgba(99, 102, 241, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.28);
}

[data-testid="stMain"] .stButton > button[data-testid="stBaseButton-primary"]:disabled,
[data-testid="stMain"] .stButton > button[kind="primary"]:disabled {
  background: #1E2433 !important;
  color: var(--t3) !important;
  box-shadow: none !important;
  transform: none !important;
}

/* ---- Cards ---- */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: linear-gradient(180deg, rgba(255, 255, 255, 0.025) 0%, rgba(255, 255, 255, 0.01) 100%), var(--card);
  border: 1px solid var(--bd) !important;
  border-radius: 16px !important;
  padding: 20px 22px !important;
  overflow: visible !important;
  box-shadow: 0 4px 20px rgba(0, 0, 0, 0.22);
  transition: border-color 0.2s, transform 0.2s;
}

.chips-wrap {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  padding: 4px 0 6px;
}

.chips-wrap .chip {
  margin: 0;
}

[data-testid="stVerticalBlockBorderWrapper"]:hover {
  border-color: var(--bd2) !important;
}

.stat {
  background: linear-gradient(180deg, rgba(255, 255, 255, 0.03) 0%, transparent 100%), var(--card);
  border: 1px solid var(--bd);
  border-radius: 16px;
  padding: 20px;
  height: 100%;
  box-shadow: 0 4px 18px rgba(0, 0, 0, 0.2);
  transition: border-color 0.2s, transform 0.2s;
}

.stat:hover { border-color: var(--bd2); transform: translateY(-2px); }
.stat-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; }
.stat-l { color: var(--t2); font-size: 13px; font-weight: 500; }
.stat-n { font-size: 32px; font-weight: 700; letter-spacing: -0.03em; line-height: 1; color: var(--t); }

.tile {
  width: 38px;
  height: 38px;
  border-radius: 10px;
  display: grid;
  place-items: center;
  background: rgba(99, 102, 241, 0.14);
  color: #A5B4FC;
  flex-shrink: 0;
  border: 1px solid rgba(99, 102, 241, 0.2);
}

.tile.violet { background: rgba(139, 92, 246, 0.15); color: #C4B5FD; border-color: rgba(139, 92, 246, 0.25); }
.tile.green { background: rgba(52, 211, 153, 0.12); color: #6EE7B7; border-color: rgba(52, 211, 153, 0.24); }
.tile.amber { background: rgba(251, 191, 36, 0.12); color: #FCD34D; border-color: rgba(251, 191, 36, 0.24); }

.m-title { font-weight: 600; font-size: 16px; line-height: 1.35; margin-bottom: 6px; color: var(--t); }
.m-meta { display: flex; align-items: center; gap: 6px; color: var(--t2); font-size: 12px; margin-bottom: 12px; }
.m-sum { color: #CBD5E1; font-size: 14px; line-height: 1.6; margin-bottom: 14px; min-height: 67px; }

.badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 500;
  background: rgba(99, 102, 241, 0.12);
  color: #A5B4FC;
  border: 1px solid rgba(99, 102, 241, 0.28);
  margin: 0 6px 6px 0;
}

.badge.ok { background: rgba(52, 211, 153, 0.1); color: #6EE7B7; border-color: rgba(52, 211, 153, 0.3); }
.badge.mute { background: var(--inset); color: var(--t2); border-color: var(--bd); }

.item { display: flex; gap: 14px; align-items: flex-start; padding: 4px 0; }
.item .tx { font-size: 15px; line-height: 1.65; flex: 1; color: var(--t); }
.item.done .tx { color: var(--t2); text-decoration: line-through; }

.chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin: 8px 8px 0 0;
  padding: 3px 10px;
  border-radius: 8px;
  font-size: 12px;
  background: var(--inset);
  border: 1px solid var(--bd);
  color: var(--t2);
}

.empty {
  text-align: center;
  padding: 52px 24px;
  border: 1px dashed var(--bd2);
  border-radius: 16px;
  background: rgba(19, 23, 34, 0.55);
}

.empty .tile { margin: 0 auto 16px; width: 48px; height: 48px; border-radius: 14px; }
.empty h4 { font-size: 16px !important; margin-bottom: 6px !important; }
.empty p { color: var(--t2); font-size: 14px; margin: 0; }

.transcript { white-space: pre-wrap; line-height: 1.85; font-size: 15px; color: #CBD5E1; max-width: 78ch; }
mark { background: rgba(139, 92, 246, 0.45); color: #fff; border-radius: 4px; padding: 0 3px; }

.file-pill {
  display: flex;
  align-items: center;
  gap: 14px;
  padding: 12px 16px;
  border-radius: 12px;
  border: 1px solid var(--bd2);
  background: var(--inset);
  margin: 12px 0;
}

.file-pill b { font-size: 14px; font-weight: 600; color: var(--t); }
.file-pill span.s { color: var(--t2); font-size: 12px; display: block; }
.sec-label { font-size: 13px; font-weight: 600; color: var(--t2); margin: 0 0 8px; }

/* ---- Inputs ---- */
.stTextInput input, .stSelectbox [data-baseweb="select"] > div {
  background: var(--inset) !important;
  border: 1px solid var(--bd2) !important;
  border-radius: 10px !important;
  color: var(--t) !important;
  min-height: 44px;
  font-size: 15px;
}

.stTextInput input:focus {
  border-color: var(--p) !important;
  box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.22) !important;
}

.stTextInput input::placeholder { color: var(--t3); }
label[data-testid="stWidgetLabel"] p { color: var(--t2); font-size: 13px; font-weight: 500; }

[data-testid="stFileUploaderDropzone"] {
  background: var(--inset);
  border: 1.5px dashed var(--bd2);
  border-radius: 14px;
  padding: 32px 24px;
  transition: all 0.2s;
}

[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--p);
  background: rgba(99, 102, 241, 0.06);
}

[data-testid="stFileUploaderDropzone"] button {
  background: var(--card);
  border: 1px solid var(--bd2);
  color: var(--t);
  border-radius: 10px;
}

[data-testid="stFileUploaderDropzoneInstructions"] span { color: var(--t) !important; font-size: 14px; }
[data-testid="stFileUploaderDropzoneInstructions"] small { color: var(--t2) !important; }
[data-testid="stFileUploaderFile"] { display: none; }

/* radio -> segmented control */
div[role="radiogroup"] {
  background: var(--inset);
  border: 1px solid var(--bd);
  padding: 4px;
  border-radius: 12px;
  display: inline-flex;
  gap: 4px;
  width: auto;
}

div[role="radiogroup"] label {
  padding: 7px 18px;
  border-radius: 9px;
  border: none;
  background: transparent;
  margin: 0;
  cursor: pointer;
  transition: background 0.15s;
}

div[role="radiogroup"] label > div:first-child { display: none; }
div[role="radiogroup"] label p { color: var(--t2); font-weight: 500; font-size: 14px; margin: 0; }
div[role="radiogroup"] label:hover p { color: var(--t); }
div[role="radiogroup"] label:has(input:checked) { background: var(--grad); box-shadow: 0 2px 10px rgba(99, 102, 241, 0.35); }
div[role="radiogroup"] label:has(input:checked) p { color: #fff; font-weight: 600; }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--bd); overflow-x: auto; }
.stTabs [data-baseweb="tab"] { background: transparent; padding: 10px 16px; color: var(--t2); font-weight: 500; font-size: 14px; height: auto; }
.stTabs [data-baseweb="tab"]:hover { color: var(--t); }
.stTabs [aria-selected="true"] { color: #fff !important; }
.stTabs [data-baseweb="tab-highlight"] { background: var(--grad); height: 2px; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 20px; }

/* chat / misc */
[data-testid="stChatMessage"] {
  background: var(--card);
  border: 1px solid var(--bd);
  border-radius: 14px;
  padding: 16px 18px;
  margin-bottom: 12px;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: rgba(99, 102, 241, 0.10);
  border-color: rgba(99, 102, 241, 0.28);
}

[data-testid="stChatInput"] {
  background: var(--inset) !important;
  border: 1px solid var(--bd2) !important;
  border-radius: 14px !important;
  padding: 4px 6px !important;
  margin-top: 12px;
  transition: border-color 0.16s, box-shadow 0.16s;
}

[data-testid="stChatInput"] > div {
  background: transparent !important;
  border: none !important;
}

[data-testid="stChatInput"]:focus-within {
  border-color: var(--p) !important;
  box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.22) !important;
}

[data-testid="stChatInput"] textarea {
  color: var(--t) !important;
  font-size: 15px !important;
}

[data-testid="stChatInput"] button {
  background: var(--grad) !important;
  color: #fff !important;
  border-radius: 10px !important;
}
[data-testid="stExpander"] { background: var(--card); border: 1px solid var(--bd) !important; border-radius: 14px; }
[data-testid="stExpander"] summary p { font-weight: 500; }
[data-testid="stStatus"] { background: var(--card); border: 1px solid var(--bd); border-radius: 14px; }
.stProgress > div > div > div { background: var(--grad); }
.stProgress > div > div { background: var(--bd); }
.stCheckbox p { font-size: 13px; color: var(--t2); }
.stCaption, [data-testid="stCaptionContainer"] { color: var(--t2) !important; font-size: 13px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# Icons (inline SVG, Lucide-style) - no emoji anywhere in the UI
# --------------------------------------------------------------------------- #
_ICONS = {
    "mic": '<path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2M12 19v3"/>',
    "calendar": '<rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/>',
    "check": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "bulb": '<path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6M10 22h4"/>',
    "help": '<circle cx="12" cy="12" r="10"/><path d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3M12 17h.01"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "user": '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
    "flag": '<path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1zM4 22v-7"/>',
    "music": '<path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/>',
    "sparkle": '<path d="m12 3 1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/>',
    "inbox": '<path d="M22 12h-6l-2 3h-4l-2-3H2"/><path d="M5.5 5h13l3.5 7v6a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2v-6z"/>',
    "star": '<path d="m12 2 3.1 6.3 6.9 1-5 4.9 1.2 6.8L12 17.8 5.8 21l1.2-6.8-5-4.9 6.9-1z"/>',
    "globe": '<circle cx="12" cy="12" r="10"/><path d="M2 12h20M12 2a15 15 0 0 1 0 20 15 15 0 0 1 0-20"/>',
}


def icon(name: str, size: int = 18) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{_ICONS[name]}</svg>'
    )


# --------------------------------------------------------------------------- #
# Persistence & state helpers
# --------------------------------------------------------------------------- #
_SERIALIZABLE_KEYS = (
    "id", "title", "date", "summary", "transcript",
    "actions", "decisions", "questions", "chat", "label", "language",
)


def load_meetings() -> list[dict]:
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            return []
        for m in data:
            m.setdefault("rag_chain", None)
            m.setdefault("chat", [])
            m.setdefault("actions", [])
            m.setdefault("decisions", [])
            m.setdefault("questions", [])
        return data
    except (OSError, json.JSONDecodeError):
        return []


def save_meetings(meetings: list[dict]):
    try:
        os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
        payload = [{k: m.get(k) for k in _SERIALIZABLE_KEYS} for m in meetings]
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except OSError:
        pass


def init_state():
    defaults = {
        "page": "Dashboard",
        "meetings": load_meetings(),
        "active_id": None,
        "default_lang": "English",
        "uploader_key": 0,
        "pending_q": None,
        "processing": False,
        "toast_msg": None,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def go(page: str, meeting_id: str | None = None):
    st.session_state.page = page
    if meeting_id:
        st.session_state.active_id = meeting_id
    st.rerun()


def get_meeting(mid):
    return next((m for m in st.session_state.meetings if m["id"] == mid), None)


def esc(text) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(str(text)))


def human_size(n: float) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


# --------------------------------------------------------------------------- #
# Parsing backend output (list / dict / multi-line numbered text)
# --------------------------------------------------------------------------- #
_KEYS = {
    "text": ["task", "action", "action_item", "description", "decision", "question", "text", "item", "content"],
    "owner": ["owner", "assignee", "assigned_to", "responsible"],
    "due": ["due", "due_date", "deadline"],
    "priority": ["priority"],
}


def _meta(text: str, label_pat: str):
    m = re.search(rf"(?:{label_pat})\s*[:\-]\*{{0,2}}\s*([^|;\n]+?)(?:\s*[|;]|\s*\)|\s*$)", text, re.I)
    if not m:
        return None
    val = m.group(1).strip(" .,*")
    return None if val.lower() in ("not specified", "none", "n/a", "na", "-") else val


def _split_numbered_blocks(text: str) -> list[str]:
    """Group multi-line numbered items (e.g. Task + indented Owner/Deadline) into one block each."""
    blocks: list[str] = []
    for raw_ln in text.splitlines():
        stripped = raw_ln.strip()
        if not stripped:
            continue
        if re.fullmatch(r"#+.*|[A-Za-z ]+:", stripped) and len(stripped) < 40:
            continue
        if re.fullmatch(r"(?i)(none|n/?a|no .{0,40}(found|identified|mentioned).*)\.?", stripped):
            continue
        is_top_numbered = bool(re.match(r"^\d+[.)]\s+", stripped))
        is_sub_bullet = bool(re.match(r"^\s{2,}[-*•▪]+\s+", raw_ln)) or bool(
            blocks and re.match(r"^[-*•▪]\s*\*{0,2}(?:owner|assignee|deadline|due|priority)\b", stripped, re.I)
        )
        if is_top_numbered:
            blocks.append(re.sub(r"^\d+[.)]\s+", "", stripped))
        elif is_sub_bullet and blocks:
            blocks[-1] += " | " + re.sub(r"^[-*•▪]+\s+", "", stripped)
        elif re.match(r"^[-*•▪]+\s+", stripped):
            blocks.append(re.sub(r"^[-*•▪]+\s+", "", stripped))
        elif blocks:
            blocks[-1] += " " + stripped
        else:
            blocks.append(stripped)
    return blocks


def to_items(raw) -> list[dict]:
    if raw is None:
        return []
    if isinstance(raw, dict):
        for k in ("items", "action_items", "decisions", "key_decisions", "questions", "open_questions"):
            if isinstance(raw.get(k), (list, tuple)):
                raw = raw[k]
                break
        else:
            raw = [raw]
    if isinstance(raw, str):
        raw = _split_numbered_blocks(raw)

    items = []
    for r in raw:
        if isinstance(r, dict):
            low = {str(k).lower(): v for k, v in r.items()}
            pick = lambda names: next((str(low[n]) for n in names if low.get(n) not in (None, "", "N/A", "n/a")), None)
            items.append({
                "text": pick(_KEYS["text"]) or " - ".join(str(v) for v in r.values() if v),
                "owner": pick(_KEYS["owner"]),
                "due": pick(_KEYS["due"]),
                "priority": pick(_KEYS["priority"]),
                "done": False,
            })
        else:
            s = str(r).strip()
            if not s:
                continue
            owner = _meta(s, r"\*{0,2}(?:owner|assignee|assigned to)\*{0,2}")
            due = _meta(s, r"\*{0,2}(?:due(?: date)?|deadline)\*{0,2}")
            priority = _meta(s, r"\*{0,2}priority\*{0,2}")
            clean_text = re.sub(
                r"\s*\|\s*\*{0,2}(?:owner|assignee|assigned to|due(?: date)?|deadline|priority)\*{0,2}\s*[:\-]\*{0,2}\s*[^|]+",
                "",
                s,
                flags=re.I,
            )
            clean_text = re.sub(
                r"^\*{0,2}task(?:\s+description)?\s*[:\-]?\*{0,2}\s*[:\-]?\s*",
                "",
                clean_text,
                flags=re.I,
            ).strip()
            clean_text = clean_text.lstrip("* ").strip() if clean_text.count("**") % 2 else clean_text
            items.append({
                "text": clean_text or s,
                "owner": owner,
                "due": due,
                "priority": priority,
                "done": False,
            })
    return items


def highlights_from(summary: str, limit: int = 4) -> list[str]:
    bullets = [
        re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*", "", l).strip()
        for l in summary.splitlines()
        if re.match(r"^\s*(?:[-*•]+|\d+[.)])\s+", l)
    ]
    if bullets:
        return bullets[:limit]
    return [s for s in re.split(r"(?<=[.!?])\s+", summary.strip()) if len(s) > 25][:limit]


def short(text: str, n: int = 150) -> str:
    text = re.sub(r"[#*_`>]", "", text or "").strip().replace("\n", " ")
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


# --------------------------------------------------------------------------- #
# Backend execution
# --------------------------------------------------------------------------- #
STAGES = [
    "Preparing audio",
    "Transcribing speech",
    "Generating title and summary",
    "Extracting action items",
    "Identifying decisions and open questions",
    "Indexing transcript for chat",
]


def execute_pipeline(source: str, language: str, label: str) -> dict:
    with st.status("Processing your meeting", expanded=True) as status:
        bar, note = st.progress(0), st.empty()
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(run_pipeline, source, language)
            tick = 0
            while not future.done():
                note.markdown(
                    f"**{STAGES[min(tick // 8, len(STAGES) - 1)]}…**  \n"
                    "<span style='color:#94A3B8;font-size:13px'>Longer recordings can take a few minutes.</span>",
                    unsafe_allow_html=True,
                )
                bar.progress(min(0.95, 0.03 + tick * 0.006))
                time.sleep(0.5)
                tick += 1
            result = future.result()
        bar.progress(1.0)
        note.empty()
        status.update(label="Meeting processed", state="complete", expanded=False)
    return {
        "id": uuid.uuid4().hex[:10],
        "title": str(result.get("title") or "Untitled Meeting").strip().strip('"'),
        "date": datetime.now().strftime("%b %d, %Y · %I:%M %p"),
        "summary": str(result.get("summary") or ""),
        "transcript": str(result.get("transcript") or ""),
        "actions": to_items(result.get("action_items")),
        "decisions": to_items(result.get("key_decisions")),
        "questions": to_items(result.get("open_questions")),
        "rag_chain": result.get("rag_chain"),
        "chat": [],
        "label": label,
        "language": language,
    }


def handle_generate(kind: str, url: str, upload, language: str):
    if st.session_state.processing:
        return
    if kind == "YouTube URL" and not re.search(r"(youtube\.com|youtu\.be)/", url):
        st.error("Please enter a valid YouTube URL.")
        return

    tmp_path = None
    next_page_id = None
    try:
        st.session_state.processing = True
        if kind == "YouTube URL":
            source = label = url.strip()
        else:
            suffix = os.path.splitext(upload.name)[1] or ".mp3"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(upload.getbuffer())
                tmp_path = tmp.name
            source, label = tmp_path, upload.name

        dup = next((m for m in st.session_state.meetings if m["label"] == label and m["language"] == language), None)
        if dup:
            st.session_state.toast_msg = ("Already processed — opened from history.", ":material/history:")
            next_page_id = dup["id"]
        else:
            meeting = execute_pipeline(source, language, label)
            st.session_state.meetings.insert(0, meeting)
            save_meetings(st.session_state.meetings)
            st.session_state.toast_msg = ("Meeting insights are ready", ":material/check_circle:")
            next_page_id = meeting["id"]
    except Exception as e:  # noqa: BLE001
        st.error(f"Processing failed: {e}")
    finally:
        st.session_state.processing = False
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    if next_page_id:
        go("Meeting Results", next_page_id)


# --------------------------------------------------------------------------- #
# Reusable UI
# --------------------------------------------------------------------------- #
def page_header(eyebrow: str, title: str, subtitle: str):
    st.markdown(
        f'<div class="hero-wrap"><div class="eyebrow">{icon("sparkle", 12)} {eyebrow}</div>'
        f'<h1 class="page-title">{title}</h1>'
        f'<p class="page-sub">{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def stat_card(ic: str, value, label: str, tone: str = ""):
    st.markdown(
        f'<div class="stat"><div class="stat-top"><span class="stat-l">{label}</span>'
        f'<span class="tile {tone}">{icon(ic)}</span></div><div class="stat-n">{value}</div></div>',
        unsafe_allow_html=True,
    )


def empty_state(ic: str, title: str, text: str):
    st.markdown(
        f'<div class="empty"><div class="tile">{icon(ic, 22)}</div><h4>{title}</h4><p>{text}</p></div>',
        unsafe_allow_html=True,
    )


def info_card(ic: str, text: str, chips: list[tuple[str, str]] | None = None, tone: str = "", done: bool = False):
    chips_html = "".join(f'<span class="chip">{icon(i, 13)}{esc(c)}</span>' for i, c in (chips or []))
    cls = "item done" if done else "item"
    st.markdown(
        f'<div class="{cls}"><span class="tile {tone}">{icon(ic)}</span>'
        f'<div class="tx">{esc(text)}<div>{chips_html}</div></div></div>',
        unsafe_allow_html=True,
    )


def meeting_card(m: dict, prefix: str):
    with st.container(border=True):
        st.markdown(
            f'<div class="m-title">{esc(m["title"])}</div>'
            f'<div class="m-meta">{icon("clock", 13)}{m["date"]} · {m["language"].title()}</div>'
            f'<div class="m-sum">{esc(short(m["summary"]))}</div>'
            f'<div style="margin-bottom:12px">'
            f'<span class="badge">{icon("check", 13)}{len(m["actions"])} actions</span>'
            f'<span class="badge mute">{icon("bulb", 13)}{len(m["decisions"])} decisions</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if st.button("View details", key=f"{prefix}_{m['id']}", use_container_width=True, icon=":material/arrow_forward:"):
            go("Meeting Results", m["id"])


def totals():
    ms = st.session_state.meetings
    return (
        len(ms),
        sum(len(m["actions"]) for m in ms),
        sum(len(m["decisions"]) for m in ms),
        sum(len(m["questions"]) for m in ms),
    )


def render_sidebar():
    with st.sidebar:
        st.markdown(
            f'<div class="brand"><div class="logo">{icon("mic", 20)}</div>'
            f'<div class="brand-name">{APP_NAME}</div></div>'
            f'<div class="brand-tag">{TAGLINE}</div>'
            f'<div class="nav-label">Workspace</div>',
            unsafe_allow_html=True,
        )
        cur = st.session_state.page
        active = "Meeting History" if cur == "Meeting Results" else cur
        for name, ic in PAGES:
            if st.button(
                name,
                key=f"nav_{name}",
                icon=ic,
                use_container_width=True,
                type="primary" if active == name else "secondary",
            ):
                go(name)
        st.markdown(
            f'<div class="side-foot"><span class="side-status"><span class="dot"></span>Ready</span>'
            f'<span>{VERSION}</span></div>',
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_dashboard():
    left, right = st.columns([3, 1], vertical_alignment="center")
    with left:
        page_header(
            "Dashboard",
            "Your Meeting Intelligence Workspace",
            "Transform conversations into insights, decisions, and actionable outcomes.",
        )
    with right:
        if st.button("New Meeting", type="primary", use_container_width=True, key="dash_new", icon=":material/add:"):
            go("New Meeting")

    n, a, d, q = totals()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        stat_card("calendar", n, "Meetings Processed")
    with c2:
        stat_card("check", a, "Action Items", "green")
    with c3:
        stat_card("bulb", d, "Key Decisions", "violet")
    with c4:
        stat_card("help", q, "Open Questions", "amber")

    st.markdown("### Recent Meetings")
    meetings = st.session_state.meetings
    if not meetings:
        empty_state("inbox", "No meetings yet", "Process your first YouTube video or audio recording to unlock AI summaries and Q&A.")
        st.write("")
        _, mid_col, _ = st.columns([1.4, 1.2, 1.4])
        with mid_col:
            if st.button("Process First Meeting", type="primary", use_container_width=True, icon=":material/auto_awesome:"):
                go("New Meeting")
        return

    cols = st.columns(3)
    for i, m in enumerate(meetings[:6]):
        with cols[i % 3]:
            meeting_card(m, "dash")


def page_new_meeting():
    page_header(
        "New Meeting",
        "Start a New Meeting",
        "Upload your recording or paste a YouTube link to generate intelligent meeting insights.",
    )
    with st.container(border=True):
        kind = st.radio(
            "Input method",
            ["YouTube URL", "Upload Audio / Video"],
            horizontal=True,
            label_visibility="collapsed",
        )
        st.write("")
        url, upload = "", None
        if kind == "YouTube URL":
            url = st.text_input("YouTube link", placeholder="https://www.youtube.com/watch?v=...")
            if url and not re.search(r"(youtube\.com|youtu\.be)/", url):
                st.warning("That doesn't look like a valid YouTube link.")
        else:
            upload = st.file_uploader(
                "Recording",
                type=AUDIO_TYPES,
                key=f"uploader_{st.session_state.uploader_key}",
                help="MP3, WAV, M4A, MP4, WEBM, OGG, FLAC, MKV, MOV",
            )
            if upload:
                st.markdown(
                    f'<div class="file-pill"><span class="tile">{icon("music")}</span>'
                    f'<div><b>{esc(upload.name)}</b><span class="s">{human_size(upload.size)}</span></div></div>',
                    unsafe_allow_html=True,
                )
                if st.button("Remove file", key="rm_file", icon=":material/delete:"):
                    st.session_state.uploader_key += 1
                    st.rerun()

        langs = ["English", "Hinglish"]
        lc, _ = st.columns([1, 2])
        with lc:
            language = st.selectbox("Language", langs, index=langs.index(st.session_state.default_lang))

        st.write("")
        valid_url = bool(url.strip()) and bool(re.search(r"(youtube\.com|youtu\.be)/", url))
        ready = valid_url if kind == "YouTube URL" else upload is not None

        if st.button(
            "Generate Meeting Insights",
            type="primary",
            use_container_width=True,
            disabled=not ready or st.session_state.processing,
            icon=":material/auto_awesome:",
        ):
            handle_generate(kind, url, upload, language.lower())

        if not ready:
            st.caption("Add a valid YouTube link or upload an audio/video file to continue.")


def _build_markdown_export(m: dict) -> str:
    lines = [
        f"# {m['title']}",
        f"- **Date:** {m['date']}",
        f"- **Language:** {m['language'].title()}",
        "",
        "## Summary",
        m["summary"] or "_No summary generated._",
        "",
        "## Action Items",
    ]
    if m["actions"]:
        for a in m["actions"]:
            status = "x" if a.get("done") else " "
            meta = [x for x in (a.get("owner"), a.get("due"), a.get("priority")) if x]
            suffix = f" ({', '.join(meta)})" if meta else ""
            lines.append(f"- [{status}] {a['text']}{suffix}")
    else:
        lines.append("_None_")
    lines.extend(["", "## Key Decisions"])
    lines.extend([f"- {d['text']}" for d in m["decisions"]] or ["_None_"])
    lines.extend(["", "## Open Questions"])
    lines.extend([f"- {q['text']}" for q in m["questions"]] or ["_None_"])
    return "\n".join(lines)


def page_results():
    m = get_meeting(st.session_state.active_id)
    if not m:
        empty_state("inbox", "Meeting not found", "Pick a meeting from your history or process a new one.")
        return

    top_l, top_r = st.columns([3, 1], vertical_alignment="top")
    with top_l:
        st.markdown(
            f'<span class="badge ok">{icon("check", 13)}Processed</span>'
            f'<span class="badge mute">{m["language"].title()}</span>'
            f'<span class="badge mute">{m["date"]}</span>'
            f'<h1 class="page-title" style="margin-top:12px">{esc(m["title"])}</h1>'
            f'<p class="page-sub">{esc(short(m["summary"], 220))}</p>',
            unsafe_allow_html=True,
        )
    with top_r:
        safe_name = re.sub(r"[^A-Za-z0-9]+", "_", m["title"])[:40]
        st.download_button(
            "Export Notes (.md)",
            _build_markdown_export(m),
            file_name=f"{safe_name}_notes.md",
            mime="text/markdown",
            use_container_width=True,
            icon=":material/description:",
            key=f"exp_{m['id']}",
        )

    t_over, t_tr, t_act, t_dec, t_q, t_chat = st.tabs(
        ["Overview", "Transcript", "Action Items", "Key Decisions", "Open Questions", "AI Chat"]
    )

    with t_over:
        c1, c2, c3 = st.columns(3)
        with c1:
            stat_card("check", len(m["actions"]), "Action Items", "green")
        with c2:
            stat_card("bulb", len(m["decisions"]), "Key Decisions", "violet")
        with c3:
            stat_card("help", len(m["questions"]), "Open Questions", "amber")

        st.markdown("### AI Summary")
        with st.container(border=True):
            st.markdown(m["summary"] or "_No summary generated._")

        hl = highlights_from(m["summary"])
        if hl:
            st.markdown("### Highlights")
            with st.container(border=True):
                for h in hl:
                    info_card("star", h, tone="violet")

    with t_tr:
        c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
        with c1:
            q = st.text_input("Search transcript", placeholder="Search for a word or phrase", key=f"s_{m['id']}")
        with c2:
            safe_name = re.sub(r"[^A-Za-z0-9]+", "_", m["title"])[:40]
            st.download_button(
                "Download",
                m["transcript"],
                use_container_width=True,
                icon=":material/download:",
                file_name=f"{safe_name}_transcript.txt",
                mime="text/plain",
                key=f"dl_{m['id']}",
            )
        text = m["transcript"]
        if q.strip():
            pat = re.compile(re.escape(q.strip()), re.I)
            st.caption(f"{len(pat.findall(text))} match(es) found")
            body = (
                html.escape(pat.sub(lambda mo: f"\x00{mo.group(0)}\x01", text))
                .replace("\x00", "<mark>")
                .replace("\x01", "</mark>")
            )
            with st.container(border=True):
                st.markdown(f'<div class="transcript">{body}</div>', unsafe_allow_html=True)
        else:
            with st.expander("Full transcript", expanded=True):
                st.markdown(f'<div class="transcript">{html.escape(text)}</div>', unsafe_allow_html=True)
        with st.expander("Copy-friendly view"):
            st.code(text, language=None, wrap_lines=True)

    with t_act:
        if not m["actions"]:
            empty_state("check", "No action items", "No tasks were identified in this meeting.")
        else:
            done_count = sum(1 for a in m["actions"] if a.get("done"))
            total_count = len(m["actions"])
            st.caption(f"{done_count} of {total_count} completed")
            st.progress(done_count / total_count)
            st.write("")
            for i, a in enumerate(m["actions"]):
                chips = (
                    ([("user", a["owner"])] if a.get("owner") else [])
                    + ([("calendar", a["due"])] if a.get("due") else [])
                    + ([("flag", a["priority"])] if a.get("priority") else [])
                )
                with st.container(border=True):
                    info_card("check", a["text"], chips, "green", done=bool(a.get("done")))
                    checked = st.checkbox(
                        "Mark as completed",
                        value=bool(a.get("done", False)),
                        key=f"done_{m['id']}_{i}",
                    )
                    if checked != bool(a.get("done", False)):
                        a["done"] = checked
                        save_meetings(st.session_state.meetings)
                        st.rerun()

    with t_dec:
        if not m["decisions"]:
            empty_state("bulb", "No key decisions", "No decisions were identified in this meeting.")
        for d in m["decisions"]:
            with st.container(border=True):
                info_card("bulb", d["text"], tone="violet")

    with t_q:
        if not m["questions"]:
            empty_state("help", "No open questions", "Everything appears to be resolved.")
        for qn in m["questions"]:
            with st.container(border=True):
                info_card("help", qn["text"], tone="amber")

    with t_chat:
        render_chat(m)


def render_chat(m: dict):
    h_left, h_right = st.columns([4, 1], vertical_alignment="center")
    with h_left:
        st.markdown("### Chat with your Meeting")
        st.caption("Ask questions and discover insights from your conversation.")
    with h_right:
        if m["chat"] and st.button("Clear chat", key=f"clr_chat_{m['id']}", icon=":material/delete_outline:", use_container_width=True):
            m["chat"] = []
            save_meetings(st.session_state.meetings)
            st.rerun()

    if not m["chat"]:
        st.markdown('<div class="sec-label" style="margin-top:16px">Suggested questions</div>', unsafe_allow_html=True)
        for row in (SUGGESTIONS[:3], SUGGESTIONS[3:]):
            cols = st.columns(3)
            for c, s in zip(cols, row):
                if c.button(s, key=f"sg_{m['id']}_{s}", use_container_width=True):
                    st.session_state.pending_q = (m["id"], s)
                    st.rerun()
        st.write("")

    # Always render all messages above the input box (ChatGPT-style)
    chat_box = st.container()
    with chat_box:
        for msg in m["chat"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    typed = st.chat_input("Ask anything about this meeting", key=f"ci_{m['id']}")
    pend = st.session_state.pending_q
    question = typed or (pend[1] if pend and pend[0] == m["id"] else None)
    if not question:
        return

    st.session_state.pending_q = None
    m["chat"].append({"role": "user", "content": question})
    with chat_box:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                if m.get("rag_chain") is None:
                    with st.spinner("Indexing transcript for chat…"):
                        m["rag_chain"] = build_rag_chain(m["transcript"])
                with st.spinner("Thinking…"):
                    ans = ask_question(m["rag_chain"], question)
                ans = str(getattr(ans, "content", ans))
            except Exception as e:  # noqa: BLE001
                ans = f"Sorry, I couldn't answer that: {e}"
            st.markdown(ans)
    m["chat"].append({"role": "assistant", "content": ans})
    save_meetings(st.session_state.meetings)


def page_history():
    page_header("History", "Meeting History", "Reopen any meeting processed during this session.")
    meetings = st.session_state.meetings
    if not meetings:
        empty_state("inbox", "Nothing here yet", "Processed meetings will appear in this list.")
        return
    q = st.text_input("Filter", placeholder="Filter by title", label_visibility="collapsed")
    shown = [m for m in meetings if q.lower() in m["title"].lower()]
    st.write("")
    cols = st.columns(2)
    for i, m in enumerate(shown):
        with cols[i % 2]:
            meeting_card(m, "hist")
    if not shown:
        st.caption("No meetings match your filter.")


def page_settings():
    page_header("Settings", "Settings", "Manage your workspace preferences.")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown(
                f'<h4>About</h4>'
                f'<p style="margin:0 0 6px"><b>{APP_NAME}</b> {VERSION}</p>'
                f'<p style="color:#94A3B8;font-size:13px;margin:0">An AI-powered meeting assistant that converts YouTube videos and '
                f'recordings into structured insights using transcription, LLM summarization, extraction and RAG.</p>',
                unsafe_allow_html=True,
            )
        with st.container(border=True):
            st.markdown(
                '<h4>Supported formats</h4><div class="chips-wrap">'
                + "".join(f'<span class="chip">.{t}</span>' for t in AUDIO_TYPES)
                + '<span class="chip">YouTube URL</span></div>',
                unsafe_allow_html=True,
            )
    with c2:
        with st.container(border=True):
            st.markdown("<h4>Default language</h4>", unsafe_allow_html=True)
            langs = ["English", "Hinglish"]
            choice = st.selectbox(
                "Default language",
                langs,
                index=langs.index(st.session_state.default_lang),
                label_visibility="collapsed",
            )
            if choice != st.session_state.default_lang:
                st.session_state.default_lang = choice
                st.toast(f"Default language set to {choice}", icon=":material/language:")
        with st.container(border=True):
            st.markdown(
                '<h4>Session data</h4>'
                '<p style="color:#94A3B8;font-size:13px;margin:0 0 12px">Removes all processed meetings, chats and task progress from this session.</p>',
                unsafe_allow_html=True,
            )
            if st.button("Clear session data", key="clear", icon=":material/delete_sweep:"):
                if os.path.exists(HISTORY_FILE):
                    try:
                        os.remove(HISTORY_FILE)
                    except OSError:
                        pass
                for k in list(st.session_state.keys()):
                    del st.session_state[k]
                st.rerun()


def main():
    init_state()
    if st.session_state.toast_msg:
        msg, ic = st.session_state.toast_msg
        st.session_state.toast_msg = None
        st.toast(msg, icon=ic)
    render_sidebar()
    {
        "Dashboard": page_dashboard,
        "New Meeting": page_new_meeting,
        "Meeting History": page_history,
        "Meeting Results": page_results,
        "Settings": page_settings,
    }.get(st.session_state.page, page_dashboard)()


main()
