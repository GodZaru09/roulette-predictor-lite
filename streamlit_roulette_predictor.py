"""
Streamlit Roulette Predictor — LITE (senza OpenCV/numba)
"""

import streamlit as st
import numpy as np
import pandas as pd
from math import ceil

# OpenCV non incluso in questa versione LITE
OPENCV_AVAILABLE = False

# --- Costanti
NUMBERS = list(range(37))
RED_NUMBERS = {1,3,5,7,9,12,14,16,18,19,21,23,25,27,30,32,34,36}
BLACK_NUMBERS = set(NUMBERS) - RED_NUMBERS - {0}
WHEEL_ORDER = [0,32,15,19,4,21,2,25,17,34,6,27,13,36,11,30,8,23,10,5,24,16,33,1,20,14,31,9,22,18,29,7,28,12,35,3,26]
WHEEL_INDEX = {n:i for i,n in enumerate(WHEEL_ORDER)}

st.set_page_config(page_title="Roulette Predictor — Lite", layout="wide")
st.title("Roulette Predictor — Versione LITE")

with st.sidebar:
    st.header("Parametri statistici")
    confidence = st.number_input("Confidenza (%)", 80, 99, 95)
    margin_error = st.number_input("Margine d'errore E", 0.01, 0.2, 0.05, step=0.01)
    decay_half_life = st.number_input("Mezza-vita (giri)", 1, 500, 50)

    st.header("Selezione numeri")
    risk_mode = st.selectbox("Metodo", ["Cumulativa (soglia)", "Top-N"], index=0)
    cum_prob_threshold = st.slider("Soglia cumulativa", 0.01, 0.9, 0.2, 0.01)
    top_n = st.slider("Top-N", 1, 12, 5)

    st.header("Moduli avanzati")
    enable_physical = st.checkbox("Abilita modello fisico", value=False)
    st.caption("Video disattivato nella versione LITE.")

# --- Tabella input
st.subheader("Ultimi numeri usciti")
if 'history_df' not in st.session_state:
    st.session_state.history_df = pd.DataFrame({'last_numbers': []})

try:
    edited = st.experimental_data_editor(st.session_state.history_df, num_rows="dynamic")
except Exception:
    txt = st.text_area("Numeri separati da virgola (più recente a sinistra)")
    if txt.strip():
        vals = [x.strip() for x in txt.split(',') if x.strip()]
        edited = pd.DataFrame({'last_numbers': vals})
    else:
        edited = pd.DataFrame({'last_numbers': []})

def parse_history(df):
    nums = []
    for v in df['last_numbers'].tolist():
        try:
            if pd.isna(v): continue
            n = int(v)
            if 0 <= n <= 36: nums.append(n)
        except Exception:
            continue
    return nums

history = parse_history(edited)
st.write(f"Numeri validi inseriti: {len(history)}")

# --- Campionamento minimo
def required_sample_size(confidence_pct: int, margin: float, p_hat: float = 0.5):
    z = {80:1.2816,85:1.4395,90:1.6449,95:1.96,99:2.5758}.get(int(confidence_pct),1.96)
    E = margin; p = p_hat
    n = (z**2 * p * (1-p)) / (E**2)
    return int(np.ceil(n))

min_required = required_sample_size(confidence, margin_error)
st.info(f"Campionamento minimo consigliato (conf. {confidence}%, E={margin_error}): {min_required} giri")
if len(history) < min_required:
    st.warning(f"Storico {len(history)} < {min_required}. Analisi meno affidabile.")
else:
    st.success("Storico sufficiente per analisi più robusta.")

# --- Modelli statistici
def empirical_probabilities(history_list, half_life):
    n = len(history_list)
    if n == 0: return np.ones(37)/37.0
    lam = np.log(2)/max(1, half_life)
    weights = np.array([np.exp(-lam*i) for i in range(n)]); weights /= weights.sum()
    counts = np.zeros(37)
    for idx, val in enumerate(history_list): counts[val] += weights[idx]
    probs = counts / counts.sum(); return probs

def markov_transition_prob(history_list):
    if len(history_list) < 2: return np.ones(37)/37.0
    transitions = np.zeros((37,37))
    for a,b in zip(history_list[:-1], history_list[1:]): transitions[a,b] += 1
    transitions += 1e-6
    transitions = transitions / transitions.sum(axis=1, keepdims=True)
    return transitions[history_list[0]]

def wheel_proximity_score(history_list, half_life):
    scores = np.zeros(37)
    if len(history_list) == 0: return np.ones(37)/37.0
    for pos, val in enumerate(history_list):
        weight = np.exp(- (pos / max(1, half_life)))
        idx = WHEEL_INDEX[val]
        for d in range(0,4):
            for sign in (-1,1):
                neigh_idx = (idx + sign*d) % 37
                neigh_num = WHEEL_ORDER[neigh_idx]
                scores[neigh_num] += weight * (1.0 / (1 + d))
        scores[val] += weight * 1.5
    return (scores/scores.sum()) if scores.sum()>0 else np.ones(37)/37.0

emp = empirical_probabilities(history, decay_half_life)
mark = markov_transition_prob(history)
wheel = wheel_proximity_score(history, decay_half_life)
stat_probs = (0.5*emp + 0.3*mark + 0.2*wheel)
stat_probs = np.maximum(stat_probs, 1e-12); stat_probs /= stat_probs.sum()

# --- Modello fisico semplificato (senza video)
def physical_model_predict(wheel_omega=2.0, ball_omega=20.0, ball_release_angle=0.0, friction_coef=0.01, bounce_sigma_deg=12.0, n_samples=1500):
    rng = np.random.default_rng(123)
    counts = np.zeros(37); sigma = np.deg2rad(max(1.0, bounce_sigma_deg))
    for _ in range(n_samples):
        w_omega = wheel_omega * rng.normal(1.0, 0.02)
        b_omega = ball_omega * rng.normal(1.0, 0.05)
        mu = friction_coef * rng.normal(1.0, 0.1)
        t_land = max(0.1, (b_omega / (mu * 10.0)))
        wheel_angle = (w_omega * t_land) % (2*np.pi)
        ball_angle  = (ball_release_angle + b_omega * t_land - 0.5*mu*t_land**2) % (2*np.pi)
        rel = (ball_angle - wheel_angle) % (2*np.pi)
        rel += rng.normal(0.0, sigma); rel %= (2*np.pi)
        pocket_idx = int((rel / (2*np.pi)) * 37) % 37
        pocket = WHEEL_ORDER[pocket_idx]
        counts[pocket] += 1
    probs = counts / max(1, counts.sum())
    return probs if probs.sum() > 0 else np.ones(37)/37.0

physical_probs = physical_model_predict() if st.sidebar.checkbox("Abilita modello fisico", value=False) else None

# Fusione (statistica + fisica se attiva)
w_phys = 0.3 if physical_probs is not None else 0.0
fused = stat_probs if physical_probs is None else ((1-w_phys)*stat_probs + w_phys*physical_probs)
fused = np.maximum(fused, 1e-12); fused /= fused.sum()

# Selezione numeri
def choose_numbers_by_cumulative(prob_dist, threshold=0.2):
    pairs = sorted([(i,p) for i,p in enumerate(prob_dist)], key=lambda x: x[1], reverse=True)
    chosen, cum = [], 0.0
    for num,p in pairs:
        chosen.append((num,p)); cum += p
        if cum >= threshold: break
    return chosen

def choose_top_n(prob_dist, n=5):
    pairs = sorted([(i,p) for i,p in enumerate(prob_dist)], key=lambda x: x[1], reverse=True)
    return pairs[:n]

chosen = choose_numbers_by_cumulative(fused, cum_prob_threshold) if risk_mode.startswith("Cumulativa") else choose_top_n(fused, top_n)

# Tabella roulette
st.subheader("Tabella roulette (0–36)")
zero_style = "background-color: #00a86b; color: white; font-weight:bold; padding:10px; border-radius:6px; text-align:center;"
st.markdown(f"<div style='display:flex; gap:10px; align-items:center'><div style='{zero_style} width:60px;'>0</div><div> </div></div>", unsafe_allow_html=True)
chosen_set = {n for n,_ in chosen}
rows = []
for r in range(12):
    row_html = "<div style='display:flex; gap:6px;'>"
    for colnum in (3,2,1):
        n = colnum + 3*r
        color = "#00a86b" if n==0 else ("#ff0000" if n in RED_NUMBERS else ("#000000" if n in BLACK_NUMBERS else "#777"))
        text_color = "white" if (n in RED_NUMBERS or n in BLACK_NUMBERS or n==0) else "black"
        border, transform = ("3px solid #ffd700","scale(1.08)") if n in chosen_set else ("1px solid #333333","scale(1)")
        cell = f"<div style='background:{color}; color:{text_color}; padding:10px; width:54px; text-align:center; border-radius:6px; border:{border}; transform:{transform};'>{n}</div>"
        row_html += cell
    row_html += "</div>"; rows.append(row_html)
st.markdown("".join(rows), unsafe_allow_html=True)

# Probabilità
st.subheader("Probabilità per numero — distribuzione fusa")
prob_df = pd.DataFrame({'Numero': NUMBERS, 'Probabilità (%)': (fused*100).round(3)}).sort_values('Probabilità (%)', ascending=False).reset_index(drop=True)
st.dataframe(prob_df, height=300)

# Numeri suggeriti
st.subheader("Numeri consigliati")
if chosen:
    chosen_df = pd.DataFrame(chosen, columns=['Numero','Prob'])
    chosen_df['Probabilità (%)'] = (chosen_df['Prob']*100).round(3)
    st.dataframe(chosen_df[['Numero','Probabilità (%)']])
else:
    st.write("Nessun numero suggerito (storico nullo o distribuzione piatta).")

st.caption("Versione LITE: nessuna garanzia di vincita. Video disattivato; il resto funziona normalmente.")
