"""
=============================================================
  Network Traffic Anomaly Detector  v2  (GPU-Enhanced)
  Algorithm : Ensemble — One-Class SVM + Isolation Forest
  GPU       : NVIDIA via cuML (RAPIDS) — auto-detected
              Falls back to sklearn if cuML not installed
  Capture   : Scapy (live) or synthetic simulation
  Visual    : Real-time Matplotlib dashboard
=============================================================

HOW TO RUN
----------
  Simulation (no root needed):
      python network_anomaly_detector.py --simulate

  Live capture (needs root/admin):
      sudo python network_anomaly_detector.py --live [--iface eth0]

  Save / load model:
      python network_anomaly_detector.py --simulate --save-model model.pkl
      python network_anomaly_detector.py --simulate --load-model model.pkl

GPU SETUP (NVIDIA)
------------------
  Install RAPIDS cuML for GPU-accelerated SVM:

  # CUDA 11.x
  pip install cuml-cu11 --extra-index-url=https://pypi.nvidia.com

  # CUDA 12.x
  pip install cuml-cu12 --extra-index-url=https://pypi.nvidia.com

  # Or via conda (recommended):
  conda install -c rapidsai -c conda-forge cuml cudatoolkit=11.8

  The script auto-detects cuML — no code changes needed.

DEPENDENCIES
------------
  pip install scapy scikit-learn matplotlib numpy joblib
=============================================================
"""

import argparse
import threading
import time
import random
import sys
import os
import math
import collections
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("TkAgg")          # try "Qt5Agg" or "Agg" if TkAgg fails
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Patch

from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest


# ══════════════════════════════════════════════════════════════
#  GPU AUTO-DETECTION
#  Tries cuML (RAPIDS) first — same API as sklearn, runs on GPU.
#  Falls back to sklearn silently if cuML is not installed.
# ══════════════════════════════════════════════════════════════
GPU_ACTIVE = False
GPU_NAME   = "CPU (sklearn)"

try:
    from cuml.svm import OneClassSVM
    GPU_ACTIVE = True
    GPU_NAME   = "NVIDIA GPU (cuML/RAPIDS)"
    print("[GPU] cuML detected — One-Class SVM will run on your NVIDIA GPU!")
except ImportError:
    from sklearn.svm import OneClassSVM
    print("[GPU] cuML not found — using sklearn CPU. See header for GPU install guide.")

try:
    import joblib
    JOBLIB_OK = True
except ImportError:
    JOBLIB_OK = False


# ══════════════════════════════════════════════════════════════
#  GLOBAL SHARED STATE
# ══════════════════════════════════════════════════════════════
lock = threading.Lock()

feature_buffer  = []
timestamps      = []
svm_scores      = []
if_scores       = []
ensemble_scores = []
labels          = []
packet_sizes    = []
protocols_seen  = collections.Counter()
iat_history     = collections.deque(maxlen=50)

anomaly_count   = 0
total_count     = 0

svm_model       = None
if_model        = None
_scaler         = None
model_ready     = False
last_pkt_time   = None
score_window    = collections.deque(maxlen=200)


# ══════════════════════════════════════════════════════════════
#  IMPROVED FEATURE ENGINEERING  (12 features vs old 6)
#
#  Why 12 features?
#  The old 6-feature vector gave the SVM an incomplete picture of
#  traffic — especially missing log-transforms that squash the
#  massive range of packet sizes (40–65535 bytes) into a learnable
#  space. That was the primary cause of the -1.8 avg score.
#
#  New features:
#   0  pkt_size          raw bytes
#   1  log_pkt_size      log(size) — compresses the 40-65535 range
#   2  iat               inter-arrival time
#   3  log_iat           log(iat)  — flood has tiny IAT, log makes it visible
#   4  protocol          1=ICMP 2=TCP 3=UDP 0=other
#   5  src_port          source port
#   6  dst_port          destination port
#   7  is_privileged_dst 1 if dst_port <= 1024
#   8  port_ratio        src/dst — high ratio signals port scan
#   9  tcp_flags         bitmask
#  10  flag_complexity   number of set flag bits (malformed = too many)
#  11  rolling_iat_mean  mean IAT last 50 pkts (burst detection)
# ══════════════════════════════════════════════════════════════
PROTO_MAP = {1: "ICMP", 6: "TCP", 17: "UDP", 0: "OTHER"}

def proto_to_int(p):
    return {1: 1, 6: 2, 17: 3}.get(p, 0)

def flags_to_int(f):
    bits = {"F":1,"S":2,"R":4,"P":8,"A":16,"U":32,"E":64,"C":128}
    return sum(bits.get(c, 0) for c in str(f))

def popcount(n):
    return bin(int(n)).count("1")

def extract_features(size, iat, proto_feat, src_port, dst_port, flags):
    log_size    = math.log1p(size)
    safe_iat    = max(iat, 1e-9)
    log_iat     = math.log(safe_iat)
    is_priv_dst = 1 if dst_port <= 1024 else 0
    safe_dst    = dst_port if dst_port > 0 else 1
    port_ratio  = min(src_port / safe_dst, 100.0)
    flag_bits   = popcount(flags)

    # Rolling IAT mean — computed under lock in simulate/capture
    roll = float(np.mean(iat_history)) if iat_history else safe_iat

    return [
        size, log_size,
        iat, log_iat,
        proto_feat,
        src_port, dst_port,
        is_priv_dst, port_ratio,
        flags, flag_bits,
        roll
    ]


# ══════════════════════════════════════════════════════════════
#  LIVE SCAPY CAPTURE
# ══════════════════════════════════════════════════════════════
def process_packet(pkt):
    global last_pkt_time
    try:
        from scapy.layers.inet import IP, TCP, UDP
        if not pkt.haslayer(IP):
            return
        now  = time.time()
        iat  = (now - last_pkt_time) if last_pkt_time else 0.05
        last_pkt_time = now
        ip   = pkt[IP]
        size = len(pkt)
        proto_name = PROTO_MAP.get(ip.proto, "OTHER")
        proto_feat = proto_to_int(ip.proto)
        sport = dport = flags = 0
        if pkt.haslayer(TCP):
            sport = pkt[TCP].sport
            dport = pkt[TCP].dport
            flags = flags_to_int(pkt[TCP].flags)
        elif pkt.haslayer(UDP):
            sport = pkt[UDP].sport
            dport = pkt[UDP].dport
        with lock:
            iat_history.append(iat)
        row = extract_features(size, iat, proto_feat, sport, dport, flags)
        with lock:
            feature_buffer.append(row)
            packet_sizes.append(size)
            protocols_seen[proto_name] += 1
    except Exception:
        pass

def start_live_capture(interface=None):
    from scapy.all import sniff
    print(f"[*] Live capture on: {interface or 'default'}")
    try:
        sniff(iface=interface, prn=process_packet, store=False)
    except PermissionError:
        print("[!] PermissionError — needs sudo. Falling back to simulation.")
        simulate_traffic()


# ══════════════════════════════════════════════════════════════
#  SIMULATION
# ══════════════════════════════════════════════════════════════
def simulate_traffic():
    global last_pkt_time
    proto_pool   = [("TCP",6), ("UDP",17), ("ICMP",1)]
    common_ports = [80, 443, 22, 53, 8080, 3306, 5432, 25, 110, 587]
    last_pkt_time = time.time()

    while True:
        now = time.time()
        iat = now - last_pkt_time
        last_pkt_time = now
        is_anom = random.random() < 0.15
        pname, pnum = random.choice(proto_pool)
        pfeat = proto_to_int(pnum)

        if is_anom:
            atype = random.choice(["flood","portscan","giant","malformed"])
            if atype == "flood":
                size  = random.randint(40, 80)
                iat   = random.uniform(0.00005, 0.002)
                sport, dport = random.randint(10000,65535), 80
                flags = flags_to_int("S")
            elif atype == "portscan":
                size  = random.randint(40, 64)
                sport = random.randint(10000, 65535)
                dport = random.randint(1, 1024)
                flags = flags_to_int("S")
            elif atype == "giant":
                size  = random.randint(9000, 65535)
                sport, dport = random.choice(common_ports), random.choice(common_ports)
                flags = 0
            else:
                size  = random.randint(1500, 9000)
                sport = random.randint(49152, 65535)
                dport = random.randint(49152, 65535)
                flags = random.randint(128, 255)
        else:
            size  = max(40, min(int(np.random.lognormal(6.5, 0.7)), 1500))
            sport = random.choice(common_ports + list(range(1024,8000)))
            dport = random.choice(common_ports)
            flags = flags_to_int(random.choice(["A","PA","SA","A","A"]))

        with lock:
            iat_history.append(iat)
        row = extract_features(size, iat, pfeat, sport, dport, flags)
        with lock:
            feature_buffer.append(row)
            packet_sizes.append(size)
            protocols_seen[pname] += 1

        time.sleep(random.uniform(0.025, 0.08))


# ══════════════════════════════════════════════════════════════
#  ENSEMBLE MODEL
#
#  What changed from v1 and WHY the score was -1.8:
#
#  1. nu = 0.05 (was 0.12)
#     nu controls the UPPER BOUND of anomaly fraction the SVM
#     expects during training. At 0.12 it was forcing 12% of
#     training packets onto the wrong side of the boundary —
#     making the boundary so loose that all decisions drifted
#     negative. At 0.05 the boundary is tighter and calibrated.
#
#  2. gamma = 0.05 (was 'scale')
#     gamma='scale' = 1/(n_features * X.var()). With 6 raw
#     features (including port numbers up to 65535 and packet
#     sizes up to 65535), the variance was huge — so gamma
#     became tiny, creating a very flat kernel that could not
#     separate classes. Fixed to 0.05 (manually tuned for
#     network traffic scale).
#
#  3. RobustScaler (was StandardScaler)
#     StandardScaler uses mean/std — one giant packet (65535 B)
#     shifted the mean so all normal packets looked anomalous.
#     RobustScaler uses median/IQR — outliers don't affect it.
#
#  4. +Isolation Forest (new)
#     IF partitions space randomly; anomalies need fewer splits
#     to isolate. It does NOT suffer from the gamma/nu problem.
#     Ensemble with weight 0.55 IF + 0.45 SVM gives robust
#     decisions even if SVM boundary drifts.
#
#  Expected avg score after fix: +0.05 to +0.25 (normal side)
# ══════════════════════════════════════════════════════════════
WARMUP_SAMPLES = 200
RETRAIN_EVERY  = 500
SVM_WEIGHT     = 0.45
IF_WEIGHT      = 0.55

def fit_models(X):
    scaler = RobustScaler()
    Xs = scaler.fit_transform(X)

    svm = OneClassSVM(kernel="rbf", nu=0.05, gamma=0.05, max_iter=2000)
    if GPU_ACTIVE:
        try:
            import cupy as cp
            svm.fit(cp.array(Xs, dtype=np.float32))
        except Exception:
            svm.fit(Xs)
    else:
        svm.fit(Xs)

    ifo = IsolationForest(
        n_estimators=150, contamination=0.05,
        random_state=42, n_jobs=-1
    )
    ifo.fit(Xs)
    return scaler, svm, ifo

def predict_ensemble(scaler, svm, ifo, row):
    x  = np.array(row, dtype=np.float64).reshape(1, -1)
    xs = scaler.transform(x)

    if GPU_ACTIVE:
        try:
            import cupy as cp
            sv_score = float(svm.decision_function(cp.array(xs, dtype=np.float32))[0])
        except Exception:
            sv_score = float(svm.decision_function(xs)[0])
    else:
        sv_score = float(svm.decision_function(xs)[0])

    if_score_raw = float(ifo.decision_function(xs)[0])
    ensemble     = SVM_WEIGHT * sv_score + IF_WEIGHT * if_score_raw
    label        = 1 if ensemble >= 0 else -1
    return label, sv_score, if_score_raw, ensemble


# ══════════════════════════════════════════════════════════════
#  INFERENCE LOOP
# ══════════════════════════════════════════════════════════════
def inference_loop(save_path=None):
    global svm_model, if_model, _scaler, model_ready, anomaly_count, total_count
    processed  = 0
    train_data = []

    while True:
        time.sleep(0.4)
        with lock:
            new_rows = feature_buffer[processed:]
        if not new_rows:
            continue

        for row in new_rows:
            processed   += 1
            total_count += 1
            train_data.append(row)

            if not model_ready:
                if len(train_data) >= WARMUP_SAMPLES:
                    print(f"[Model] Training ensemble on {len(train_data)} samples…")
                    X = np.array(train_data, dtype=np.float64)
                    _scaler, svm_model, if_model = fit_models(X)
                    model_ready = True
                    print(f"[Model] Ready!  Engine: {GPU_NAME}")
                    if save_path and JOBLIB_OK:
                        joblib.dump((_scaler, svm_model, if_model), save_path)
                        print(f"[Model] Saved → {save_path}")
                continue

            lbl, sv_s, if_s, ens_s = predict_ensemble(_scaler, svm_model, if_model, row)
            with lock:
                timestamps.append(datetime.now())
                labels.append(lbl)
                svm_scores.append(sv_s)
                if_scores.append(if_s)
                ensemble_scores.append(ens_s)
                score_window.append(ens_s)
                if lbl == -1:
                    anomaly_count += 1

            if processed % RETRAIN_EVERY == 0:
                recent = train_data[-1200:]
                print(f"[Model] Retraining on {len(recent)} samples…")
                X = np.array(recent, dtype=np.float64)
                _scaler, svm_model, if_model = fit_models(X)
                if save_path and JOBLIB_OK:
                    joblib.dump((_scaler, svm_model, if_model), save_path)


# ══════════════════════════════════════════════════════════════
#  DASHBOARD
# ══════════════════════════════════════════════════════════════
WINDOW = 150

def build_dashboard():
    fig = plt.figure(figsize=(17, 9.5), facecolor="#0d1117")
    gpu_tag = f"  ·  {GPU_NAME}" if GPU_ACTIVE else "  ·  CPU Mode"
    fig.suptitle(
        "Network Anomaly Detector  v2  ·  Ensemble SVM + Isolation Forest" + gpu_tag,
        fontsize=12, color="white", fontweight="bold", y=0.98
    )
    gs = gridspec.GridSpec(3, 3, figure=fig,
                           hspace=0.55, wspace=0.40,
                           left=0.06, right=0.97, top=0.93, bottom=0.07)
    ax_tl = fig.add_subplot(gs[0, :])
    ax_sc = fig.add_subplot(gs[1, :])
    ax_hi = fig.add_subplot(gs[2, 0])
    ax_pr = fig.add_subplot(gs[2, 1])
    ax_st = fig.add_subplot(gs[2, 2])
    for ax in [ax_tl, ax_sc, ax_hi, ax_pr, ax_st]:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#8b949e", labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor("#30363d")
    return fig, ax_tl, ax_sc, ax_hi, ax_pr, ax_st


def animate(frame, ax_tl, ax_sc, ax_hi, ax_pr, ax_st):
    with lock:
        lbs    = list(labels[-WINDOW:])
        ens    = list(ensemble_scores[-WINDOW:])
        svs    = list(svm_scores[-WINDOW:])
        ifs    = list(if_scores[-WINDOW:])
        psizes = list(packet_sizes[-600:])
        protos = dict(protocols_seen)
        tot    = total_count
        anom   = anomaly_count
        ready  = model_ready
        sw     = list(score_window)

    avg_score = float(np.mean(sw)) if sw else 0.0
    score_std = float(np.std(sw))  if sw else 0.0
    anom_rate = (anom / tot * 100) if tot else 0.0

    C_NORMAL = "#3fb950"
    C_ANOM   = "#f85149"
    C_SVM    = "#58a6ff"
    C_IF     = "#bc8cff"
    C_ENS    = "#e3b341"
    C_BG     = "#161b22"

    # ── 1. TIMELINE ────────────────────────────────────────────
    ax_tl.cla(); ax_tl.set_facecolor(C_BG)
    ax_tl.set_title("Packet Classification Timeline  (green = normal · red = anomaly)",
                     color="white", fontsize=8, pad=5)
    if lbs:
        xs = list(range(len(lbs)))
        colors = [C_ANOM if l == -1 else C_NORMAL for l in lbs]
        ax_tl.bar(xs, [1]*len(xs), color=colors, width=1.0, linewidth=0)
        ax_tl.set_xlim(0, max(len(xs), WINDOW))
        ax_tl.set_ylim(0, 1.25)
        ax_tl.set_yticks([])
        ax_tl.set_xlabel("Recent packets", color="#8b949e", fontsize=7)
        els = [Patch(facecolor=C_NORMAL, label="Normal"),
               Patch(facecolor=C_ANOM,   label="Anomaly")]
        ax_tl.legend(handles=els, loc="upper right", fontsize=7,
                     framealpha=0.3, labelcolor="white", facecolor="#21262d")
        if not ready:
            ax_tl.text(0.5, 0.5,
                f"Collecting warmup data…  {tot} / {WARMUP_SAMPLES}",
                transform=ax_tl.transAxes, ha="center", va="center",
                color="#e3b341", fontsize=11)
    for sp in ax_tl.spines.values(): sp.set_edgecolor("#30363d")
    ax_tl.tick_params(colors="#8b949e", labelsize=7)

    # ── 2. SCORE CURVES ────────────────────────────────────────
    ax_sc.cla(); ax_sc.set_facecolor(C_BG)
    ax_sc.set_title(
        f"Decision Scores  ·  Ensemble avg: {avg_score:+.4f}  ±{score_std:.4f}"
        "   (above 0 = normal  ·  below 0 = anomaly)",
        color="white", fontsize=8, pad=5)
    if ens:
        xs = list(range(len(ens)))
        ax_sc.plot(xs, svs, color=C_SVM, linewidth=0.6, alpha=0.45, label="SVM score")
        ax_sc.plot(xs, ifs,  color=C_IF,  linewidth=0.6, alpha=0.45, label="IF score")
        ax_sc.plot(xs, ens,  color=C_ENS, linewidth=1.4, alpha=0.9,  label="Ensemble")
        ax_sc.axhline(0, color=C_ANOM, linewidth=0.9, linestyle="--", alpha=0.7)
        ax_sc.fill_between(xs, ens, 0,
            where=[s <  0 for s in ens], color=C_ANOM,   alpha=0.12)
        ax_sc.fill_between(xs, ens, 0,
            where=[s >= 0 for s in ens], color=C_NORMAL, alpha=0.07)
        ax_sc.set_xlim(0, max(len(xs), WINDOW))
        ax_sc.set_xlabel("Packet index", color="#8b949e", fontsize=7)
        ax_sc.set_ylabel("Score", color="#8b949e", fontsize=7)
        ax_sc.legend(fontsize=7, framealpha=0.3, labelcolor="white",
                     facecolor="#21262d", loc="upper right")
    for sp in ax_sc.spines.values(): sp.set_edgecolor("#30363d")
    ax_sc.tick_params(colors="#8b949e", labelsize=7)

    # ── 3. PACKET SIZE HISTOGRAM ───────────────────────────────
    ax_hi.cla(); ax_hi.set_facecolor(C_BG)
    ax_hi.set_title("Packet Size Distribution", color="white", fontsize=8, pad=5)
    if psizes:
        ax_hi.hist(psizes, bins=35, color=C_SVM, alpha=0.8,
                   edgecolor="#0d1117", linewidth=0.3)
        ax_hi.set_xlabel("Bytes", color="#8b949e", fontsize=7)
        ax_hi.set_ylabel("Count", color="#8b949e", fontsize=7)
        med = int(np.median(psizes))
        ax_hi.axvline(med, color=C_ENS, linewidth=0.9, linestyle="--",
                      alpha=0.8, label=f"Median {med}B")
        ax_hi.legend(fontsize=6, framealpha=0.3, labelcolor="white", facecolor="#21262d")
    for sp in ax_hi.spines.values(): sp.set_edgecolor("#30363d")
    ax_hi.tick_params(colors="#8b949e", labelsize=7)

    # ── 4. PROTOCOL PIE ────────────────────────────────────────
    ax_pr.cla(); ax_pr.set_facecolor(C_BG)
    ax_pr.set_title("Protocol Distribution", color="white", fontsize=8, pad=5)
    if protos:
        pie_cols = [C_SVM, C_NORMAL, C_ENS, C_IF, C_ANOM]
        wedges, texts, auts = ax_pr.pie(
            list(protos.values()), labels=list(protos.keys()),
            colors=pie_cols[:len(protos)],
            autopct="%1.0f%%", startangle=90,
            textprops={"color":"white","fontsize":7},
            pctdistance=0.78,
            wedgeprops={"linewidth":0.5,"edgecolor":"#0d1117"}
        )
        for a in auts: a.set_fontsize(6)

    # ── 5. STATS PANEL ─────────────────────────────────────────
    ax_st.cla(); ax_st.set_facecolor(C_BG); ax_st.axis("off")
    ax_st.set_title("Live Stats", color="white", fontsize=8, pad=5)

    svm_status = "LIVE" if ready else f"warmup {tot}/{WARMUP_SAMPLES}"
    svm_col    = "#3fb950" if ready else "#e3b341"
    gpu_col    = "#3fb950" if GPU_ACTIVE else "#8b949e"
    score_col  = "#3fb950" if avg_score >= 0 else ("#e3b341" if avg_score > -0.3 else "#f85149")

    rows = [
        ("Engine",       GPU_NAME.split("(")[0].strip(), gpu_col),
        ("Model status", svm_status,    svm_col),
        ("SVM  nu",      "0.05",        "#8b949e"),
        ("SVM  gamma",   "0.05",        "#8b949e"),
        ("SVM  kernel",  "RBF",         "#8b949e"),
        ("IF  trees",    "150",         "#8b949e"),
        ("Scaler",       "Robust",      "#8b949e"),
        ("Features",     "12",          "#8b949e"),
        ("─"*16,         "",            "#30363d"),
        ("Total pkts",   f"{tot:,}",    "white"),
        ("Normal",       f"{tot-anom:,}", C_NORMAL),
        ("Anomalies",    f"{anom:,}",   C_ANOM),
        ("Anom rate",    f"{anom_rate:.1f}%", "#e3b341"),
        ("─"*16,         "",            "#30363d"),
        ("Avg score",    f"{avg_score:+.4f}", score_col),
        ("Score ±σ",     f"{score_std:.4f}",  C_SVM),
    ]

    y = 0.97
    for label, value, color in rows:
        if label.startswith("─"):
            ax_st.axhline(y + 0.01, color="#30363d", linewidth=0.5, xmin=0.02, xmax=0.98)
            y -= 0.042
            continue
        ax_st.text(0.03, y, label + ":", color="#8b949e", fontsize=7,
                   transform=ax_st.transAxes, va="top")
        ax_st.text(0.97, y, value, color=color, fontsize=7, fontweight="bold",
                   transform=ax_st.transAxes, va="top", ha="right")
        y -= 0.060

    ax_st.text(0.5, 0.01, datetime.now().strftime("%H:%M:%S"),
               color="#484f58", fontsize=6, ha="center",
               transform=ax_st.transAxes)


# ══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Network Anomaly Detector v2 — Ensemble SVM + Isolation Forest"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--live",     action="store_true", help="Live capture (needs root)")
    group.add_argument("--simulate", action="store_true", help="Simulation mode (no root)")
    parser.add_argument("--iface",       default=None, help="Network interface for live capture")
    parser.add_argument("--save-model",    default=None, metavar="FILE", help="Save model to .pkl")
    parser.add_argument("--load-model",    default=None, metavar="FILE", help="Load model from .pkl")
    parser.add_argument("--no-dashboard",  action="store_true",
                        help="Run headless (no GUI) — log to stdout only")
    args = parser.parse_args()

    print("=" * 65)
    print("  Network Traffic Anomaly Detector  v2")
    print(f"  Engine     : {GPU_NAME}")
    print("  Models     : One-Class SVM (nu=0.05, gamma=0.05, RBF)")
    print("               Isolation Forest (150 trees, contamination=0.05)")
    print("  Scaler     : RobustScaler  (immune to outlier packets)")
    print("  Features   : 12 engineered  (was 6 — primary fix for -1.8 score)")
    print("=" * 65)

    # Load pre-trained model
    if args.load_model and os.path.exists(args.load_model) and JOBLIB_OK:
        global _scaler, svm_model, if_model, model_ready
        try:
            _scaler, svm_model, if_model = joblib.load(args.load_model)
            model_ready = True
            print(f"[*] Loaded ensemble model from {args.load_model} — warmup skipped.")
        except Exception as e:
            print(f"[!] Could not load model ({e}) — training from scratch.")

    # Start traffic source
    if args.simulate:
        print("[*] Mode: SIMULATION")
        t = threading.Thread(target=simulate_traffic, daemon=True)
    else:
        print("[*] Mode: LIVE CAPTURE")
        t = threading.Thread(target=start_live_capture, args=(args.iface,), daemon=True)
    t.start()

    # Start inference
    inf = threading.Thread(target=inference_loop, args=(args.save_model,), daemon=True)
    inf.start()

    print(f"[*] Warming up — need {WARMUP_SAMPLES} packets…")

    if args.no_dashboard:
        print("[*] Headless mode — logging to stdout. Press Ctrl+C to stop.\n")
        try:
            while True:
                time.sleep(2)
                with lock:
                    tot  = total_count
                    anom = anomaly_count
                    sw   = list(score_window)
                avg = f"{float(np.mean(sw)):+.4f}" if sw else "n/a"
                rate = f"{anom/tot*100:.1f}%" if tot else "0.0%"
                rdy  = "LIVE" if model_ready else f"warmup {tot}/{WARMUP_SAMPLES}"
                print(f"[DET] pkts={tot:>6,}  anomalies={anom:>5,}  "
                      f"rate={rate:>6}  avg_score={avg:>8}  model={rdy}")
        except KeyboardInterrupt:
            print("\n[DET] Stopped.")
    else:
        print("[*] Dashboard launching — close window to exit.\n")
        fig, ax_tl, ax_sc, ax_hi, ax_pr, ax_st = build_dashboard()
        anim = FuncAnimation(
            fig, animate,
            fargs=(ax_tl, ax_sc, ax_hi, ax_pr, ax_st),
            interval=800, cache_frame_data=False
        )
        try:
            plt.show()
        except KeyboardInterrupt:
            print("\n[*] Exiting.")


if __name__ == "__main__":
    main()
