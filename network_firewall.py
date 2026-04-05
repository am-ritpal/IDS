"""
=============================================================
  Network Firewall & Anomaly Prevention System  v2
  Companion to : network_anomaly_detector.py  (v2)

  Engine  : Ensemble One-Class SVM + Isolation Forest
  GPU     : NVIDIA via cuML (RAPIDS) — auto-detected
  Block   : iptables DROP (live+root) or simulated DROP
  Visual  : 8-panel real-time prevention dashboard

  KEY IMPROVEMENT OVER v1
  -----------------------
  Uses the SAME v2 model as the detector:
    • 12 engineered features  (was 6)
    • RobustScaler            (was StandardScaler)
    • SVM nu=0.05, gamma=0.05 (was nu=0.12, gamma='scale')
    • +Isolation Forest ensemble
    • GPU inference via cuML
  Expected avg score: +0.10  (was -1.8)

HOW TO RUN
----------
  Simulate (no root — great for demo):
      python network_firewall.py --simulate

  Live firewall (root + Linux):
      sudo python network_firewall.py --live [--iface eth0]

  Load shared model from detector (skip warmup):
      python network_firewall.py --simulate --load-model model.pkl

  See what happens WITHOUT blocking (compare mode):
      python network_firewall.py --simulate --no-firewall

GPU SETUP
---------
  pip install cuml-cu12 --extra-index-url=https://pypi.nvidia.com
  (or cuml-cu11 for CUDA 11.x)

DEPENDENCIES
------------
  pip install scapy scikit-learn matplotlib numpy joblib
=============================================================
"""

import argparse
import threading
import subprocess
import time
import random
import sys
import os
import math
import collections
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation

from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest


# ══════════════════════════════════════════════════════════════
#  GPU AUTO-DETECTION
# ══════════════════════════════════════════════════════════════
GPU_ACTIVE = False
GPU_NAME   = "CPU (sklearn)"

try:
    from cuml.svm import OneClassSVM
    GPU_ACTIVE = True
    GPU_NAME   = "NVIDIA GPU (cuML/RAPIDS)"
    print("[GPU] cuML detected — SVM inference will run on your NVIDIA GPU!")
except ImportError:
    from sklearn.svm import OneClassSVM
    print("[GPU] cuML not found — CPU mode. See header for GPU setup.")

try:
    import joblib
    JOBLIB_OK = True
except ImportError:
    JOBLIB_OK = False


# ══════════════════════════════════════════════════════════════
#  GLOBAL STATE
# ══════════════════════════════════════════════════════════════
lock = threading.Lock()

feature_buffer  = []

fw_timestamps   = []
fw_decisions    = []
fw_ensemble     = []
fw_svm          = []
fw_if           = []
fw_attack_types = []
fw_src_ips      = []

total_packets   = 0
normal_count    = 0
anom_detected   = 0
anom_blocked    = 0
anom_passed     = 0

trend_times     = []
trend_blocked   = []
trend_passed    = []
trend_normal    = []

score_window    = collections.deque(maxlen=300)
blocked_ips     = set()

_scaler         = None
svm_model       = None
if_model        = None
model_ready     = False
last_pkt_time   = None
iat_history     = collections.deque(maxlen=50)

FIREWALL_ACTIVE = True
USE_IPTABLES    = False


# ══════════════════════════════════════════════════════════════
#  FEATURE ENGINEERING  — identical 12-feature vector as v2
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
    roll        = float(np.mean(iat_history)) if iat_history else safe_iat
    return [size, log_size, iat, log_iat, proto_feat,
            src_port, dst_port, is_priv_dst, port_ratio,
            flags, flag_bits, roll]

def random_ip():
    return (f"{random.randint(1,254)}.{random.randint(0,254)}."
            f"{random.randint(0,254)}.{random.randint(1,254)}")


# ══════════════════════════════════════════════════════════════
#  ENSEMBLE MODEL
# ══════════════════════════════════════════════════════════════
WARMUP     = 200
RETRAIN    = 500
SVM_WEIGHT = 0.45
IF_WEIGHT  = 0.55

def fit_models(X):
    scaler = RobustScaler()
    Xs = scaler.fit_transform(X)

    svm = OneClassSVM(kernel="rbf", nu=0.05, gamma=0.05, max_iter=2000)
    if GPU_ACTIVE:
        try:
            import cupy as cp
            svm.fit(cp.array(Xs, dtype=np.float32))
            print("[GPU] SVM trained on NVIDIA GPU")
        except Exception as e:
            print(f"[GPU] Falling back to CPU: {e}")
            svm.fit(Xs)
    else:
        svm.fit(Xs)

    ifo = IsolationForest(n_estimators=150, contamination=0.05,
                          random_state=42, n_jobs=-1)
    ifo.fit(Xs)
    return scaler, svm, ifo

def predict_ensemble(scaler, svm, ifo, row):
    x  = np.array(row, dtype=np.float64).reshape(1, -1)
    xs = scaler.transform(x)
    if GPU_ACTIVE:
        try:
            import cupy as cp
            sv_s = float(svm.decision_function(cp.array(xs, dtype=np.float32))[0])
        except Exception:
            sv_s = float(svm.decision_function(xs)[0])
    else:
        sv_s = float(svm.decision_function(xs)[0])
    if_s     = float(ifo.decision_function(xs)[0])
    ensemble = SVM_WEIGHT * sv_s + IF_WEIGHT * if_s
    label    = 1 if ensemble >= 0 else -1
    return label, sv_s, if_s, ensemble


# ══════════════════════════════════════════════════════════════
#  IPTABLES
# ══════════════════════════════════════════════════════════════
def block_ip_iptables(src_ip):
    if not src_ip or src_ip in blocked_ips:
        return
    try:
        subprocess.run(["iptables", "-I", "INPUT", "-s", src_ip, "-j", "DROP"],
                       check=True, capture_output=True)
        blocked_ips.add(src_ip)
        print(f"[FW] iptables DROP ← {src_ip}")
    except Exception as e:
        print(f"[FW] iptables error ({src_ip}): {e}")

def unblock_all_iptables():
    for ip in list(blocked_ips):
        try:
            subprocess.run(["iptables", "-D", "INPUT", "-s", ip, "-j", "DROP"],
                           check=True, capture_output=True)
        except Exception:
            pass
    if blocked_ips:
        print(f"[FW] Cleaned {len(blocked_ips)} iptables rules.")


# ══════════════════════════════════════════════════════════════
#  FIREWALL DECISION
# ══════════════════════════════════════════════════════════════
def firewall_decide(label, ensemble_score, src_ip):
    global normal_count, anom_detected, anom_blocked, anom_passed
    if label == 1:
        normal_count += 1
        return "NORMAL"
    anom_detected += 1
    if FIREWALL_ACTIVE:
        anom_blocked += 1
        if USE_IPTABLES:
            block_ip_iptables(src_ip)
        return "BLOCKED"
    else:
        anom_passed += 1
        return "ALLOWED"


# ══════════════════════════════════════════════════════════════
#  LIVE CAPTURE
# ══════════════════════════════════════════════════════════════
def process_packet(pkt):
    global last_pkt_time, total_packets
    try:
        from scapy.layers.inet import IP, TCP, UDP
        if not pkt.haslayer(IP):
            return
        now  = time.time()
        iat  = (now - last_pkt_time) if last_pkt_time else 0.05
        last_pkt_time = now
        ip   = pkt[IP]
        size = len(pkt)
        proto_feat = proto_to_int(ip.proto)
        src_ip = ip.src
        sport = dport = flags = 0
        if pkt.haslayer(TCP):
            sport = pkt[TCP].sport; dport = pkt[TCP].dport
            flags = flags_to_int(pkt[TCP].flags)
        elif pkt.haslayer(UDP):
            sport = pkt[UDP].sport; dport = pkt[UDP].dport
        with lock:
            iat_history.append(iat)
        row = extract_features(size, iat, proto_feat, sport, dport, flags)
        with lock:
            feature_buffer.append((row, src_ip, "live"))
            total_packets += 1
    except Exception:
        pass

def start_live_capture(iface=None):
    from scapy.all import sniff
    print(f"[FW] Live capture: {iface or 'default'}")
    try:
        sniff(iface=iface, prn=process_packet, store=False)
    except PermissionError:
        print("[!] PermissionError — needs sudo. Falling back to simulation.")
        simulate_traffic()


# ══════════════════════════════════════════════════════════════
#  SIMULATION
# ══════════════════════════════════════════════════════════════
def simulate_traffic():
    global last_pkt_time, total_packets
    proto_pool   = [("TCP",6), ("UDP",17), ("ICMP",1)]
    common_ports = [80, 443, 22, 53, 8080, 3306, 5432, 25, 110, 587]
    last_pkt_time = time.time()

    while True:
        now = time.time()
        iat = now - last_pkt_time
        last_pkt_time = now
        is_anom = random.random() < 0.18
        pname, pnum = random.choice(proto_pool)
        pfeat  = proto_to_int(pnum)
        src_ip = random_ip()

        if is_anom:
            atype = random.choice(["flood","portscan","giant","malformed"])
            if atype == "flood":
                size  = random.randint(40, 80)
                iat   = random.uniform(0.00005, 0.001)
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
            atype = "normal"
            size  = max(40, min(int(np.random.lognormal(6.5, 0.7)), 1500))
            sport = random.choice(common_ports + list(range(1024, 8000)))
            dport = random.choice(common_ports)
            flags = flags_to_int(random.choice(["A","PA","SA","A","A"]))

        with lock:
            iat_history.append(iat)
        row = extract_features(size, iat, pfeat, sport, dport, flags)
        with lock:
            feature_buffer.append((row, src_ip, atype))
            total_packets += 1

        time.sleep(random.uniform(0.025, 0.085))


# ══════════════════════════════════════════════════════════════
#  INFERENCE + FIREWALL ENGINE
# ══════════════════════════════════════════════════════════════
def inference_and_firewall_loop(save_path=None):
    global _scaler, svm_model, if_model, model_ready
    processed     = 0
    train_data    = []
    last_snapshot = time.time()
    SNAP_IV       = 3.0

    while True:
        time.sleep(0.35)

        with lock:
            new_entries = feature_buffer[processed:]

        if new_entries:
            for entry in new_entries:
                row, src_ip, atype = entry
                processed += 1
                train_data.append(row)

                if not model_ready:
                    if len(train_data) >= WARMUP:
                        print(f"[Engine] Training on {len(train_data)} samples…")
                        X = np.array(train_data, dtype=np.float64)
                        _scaler, svm_model, if_model = fit_models(X)
                        model_ready = True
                        print(f"[Engine] Ready! Firewall: "
                              f"{'ACTIVE' if FIREWALL_ACTIVE else 'DISABLED'}")
                        if save_path and JOBLIB_OK:
                            joblib.dump((_scaler, svm_model, if_model), save_path)
                            print(f"[Engine] Saved → {save_path}")
                    continue

                lbl, sv_s, if_s, ens_s = predict_ensemble(
                    _scaler, svm_model, if_model, row)
                dec = firewall_decide(lbl, ens_s, src_ip)

                with lock:
                    fw_timestamps.append(datetime.now())
                    fw_decisions.append(dec)
                    fw_ensemble.append(ens_s)
                    fw_svm.append(sv_s)
                    fw_if.append(if_s)
                    fw_attack_types.append(atype)
                    fw_src_ips.append(src_ip)
                    score_window.append(ens_s)

                if processed % RETRAIN == 0:
                    recent = train_data[-1500:]
                    print(f"[Engine] Retraining on {len(recent)} samples…")
                    X = np.array(recent, dtype=np.float64)
                    _scaler, svm_model, if_model = fit_models(X)
                    if save_path and JOBLIB_OK:
                        joblib.dump((_scaler, svm_model, if_model), save_path)

        now = time.time()
        if now - last_snapshot >= SNAP_IV:
            last_snapshot = now
            with lock:
                trend_times.append(datetime.now())
                trend_blocked.append(anom_blocked)
                trend_passed.append(anom_passed)
                trend_normal.append(normal_count)


# ══════════════════════════════════════════════════════════════
#  DASHBOARD  — 8 panels
# ══════════════════════════════════════════════════════════════
WIN      = 120
C_NORMAL = "#3fb950"
C_BLOCKED= "#f85149"
C_PASSED = "#e3b341"
C_SVM    = "#58a6ff"
C_IF     = "#bc8cff"
C_ENS    = "#ffa657"
C_BG     = "#161b22"
C_GRID   = "#21262d"

def build_dashboard():
    fig = plt.figure(figsize=(18, 10), facecolor="#0d1117")
    gpu_tag = f"  ·  {GPU_NAME}" if GPU_ACTIVE else "  ·  CPU Mode"
    fw_tag  = "  ·  Firewall ACTIVE" if FIREWALL_ACTIVE else "  ·  Firewall DISABLED"
    fig.suptitle(
        "Network Firewall & Anomaly Prevention  v2  ·  Ensemble SVM + IF"
        + gpu_tag + fw_tag,
        fontsize=11, color="white", fontweight="bold", y=0.98
    )
    gs = gridspec.GridSpec(4, 4, figure=fig,
                           hspace=0.62, wspace=0.42,
                           left=0.05, right=0.97,
                           top=0.93, bottom=0.06)

    ax_tl   = fig.add_subplot(gs[0, :])
    ax_sc   = fig.add_subplot(gs[1, :])
    ax_tr   = fig.add_subplot(gs[2, :3])
    ax_atk  = fig.add_subplot(gs[2, 3])
    ax_pie  = fig.add_subplot(gs[3, 0])
    ax_hist = fig.add_subplot(gs[3, 1])
    ax_gage = fig.add_subplot(gs[3, 2])
    ax_st   = fig.add_subplot(gs[3, 3])

    for ax in [ax_tl, ax_sc, ax_tr, ax_atk,
               ax_pie, ax_hist, ax_gage, ax_st]:
        ax.set_facecolor(C_BG)
        ax.tick_params(colors="#8b949e", labelsize=7)
        for sp in ax.spines.values():
            sp.set_edgecolor("#30363d")

    return fig, ax_tl, ax_sc, ax_tr, ax_atk, ax_pie, ax_hist, ax_gage, ax_st


def animate(frame, ax_tl, ax_sc, ax_tr, ax_atk,
            ax_pie, ax_hist, ax_gage, ax_st):

    with lock:
        decs   = list(fw_decisions[-WIN:])
        ens    = list(fw_ensemble[-WIN:])
        svs    = list(fw_svm[-WIN:])
        ifs    = list(fw_if[-WIN:])
        atypes = list(fw_attack_types)
        ttimes = list(trend_times)
        tblk   = list(trend_blocked)
        tpas   = list(trend_passed)
        tnor   = list(trend_normal)
        tot    = total_packets
        blk    = anom_blocked
        pas    = anom_passed
        nor    = normal_count
        adet   = anom_detected
        ready  = model_ready
        sw     = list(score_window)

    avg_sc  = float(np.mean(sw)) if sw else 0.0
    std_sc  = float(np.std(sw))  if sw else 0.0
    anom_rt = (adet / tot  * 100) if tot  else 0.0
    prot_rt = (blk  / adet * 100) if adet else 100.0

    # ── 1. TIMELINE ────────────────────────────────────────────
    ax_tl.cla(); ax_tl.set_facecolor(C_BG)
    ax_tl.set_title(
        "Firewall Decision Timeline  "
        "(green = normal  ·  red = BLOCKED  ·  amber = passed through)",
        color="white", fontsize=8, pad=5)
    if decs:
        cmap   = {"NORMAL": C_NORMAL, "BLOCKED": C_BLOCKED, "ALLOWED": C_PASSED}
        colors = [cmap.get(d, C_NORMAL) for d in decs]
        ax_tl.bar(range(len(decs)), [1]*len(decs), color=colors,
                  width=1.0, linewidth=0)
        ax_tl.set_xlim(0, max(len(decs), WIN))
        ax_tl.set_ylim(0, 1.3); ax_tl.set_yticks([])
        ax_tl.set_xlabel("Packet index (rolling window)", color="#8b949e", fontsize=7)
        ax_tl.legend(
            handles=[mpatches.Patch(facecolor=C_NORMAL,  label="Normal"),
                     mpatches.Patch(facecolor=C_BLOCKED, label="BLOCKED"),
                     mpatches.Patch(facecolor=C_PASSED,  label="Passed")],
            loc="upper right", fontsize=7,
            framealpha=0.3, labelcolor="white", facecolor=C_GRID)
        if not ready:
            ax_tl.text(0.5, 0.5,
                f"Warming up ensemble…  {tot} / {WARMUP} packets",
                transform=ax_tl.transAxes, ha="center",
                va="center", color="#e3b341", fontsize=11)
    for sp in ax_tl.spines.values(): sp.set_edgecolor("#30363d")
    ax_tl.tick_params(colors="#8b949e", labelsize=7)

    # ── 2. SCORE CURVES ────────────────────────────────────────
    ax_sc.cla(); ax_sc.set_facecolor(C_BG)
    ax_sc.set_title(
        f"Decision Scores  ·  Ensemble avg: {avg_sc:+.4f}  ±{std_sc:.4f}"
        "   (above 0 = allowed  ·  below 0 = BLOCKED)",
        color="white", fontsize=8, pad=5)
    if ens:
        xs = list(range(len(ens)))
        ax_sc.plot(xs, svs, color=C_SVM,  lw=0.6, alpha=0.4, label="SVM")
        ax_sc.plot(xs, ifs,  color=C_IF,  lw=0.6, alpha=0.4, label="IF")
        ax_sc.plot(xs, ens,  color=C_ENS, lw=1.5, alpha=0.9, label="Ensemble")
        ax_sc.axhline(0, color=C_BLOCKED, lw=0.9, linestyle="--", alpha=0.8)
        ax_sc.fill_between(xs, ens, 0,
            where=[s <  0 for s in ens], color=C_BLOCKED, alpha=0.14)
        ax_sc.fill_between(xs, ens, 0,
            where=[s >= 0 for s in ens], color=C_NORMAL,  alpha=0.07)
        ax_sc.set_xlim(0, max(len(xs), WIN))
        ax_sc.set_xlabel("Packet index", color="#8b949e", fontsize=7)
        ax_sc.set_ylabel("Score",        color="#8b949e", fontsize=7)
        ax_sc.legend(fontsize=7, framealpha=0.3, labelcolor="white",
                     facecolor=C_GRID, loc="upper right")
    for sp in ax_sc.spines.values(): sp.set_edgecolor("#30363d")
    ax_sc.tick_params(colors="#8b949e", labelsize=7)

    # ── 3. CUMULATIVE TREND ────────────────────────────────────
    ax_tr.cla(); ax_tr.set_facecolor(C_BG)
    ax_tr.set_title("Cumulative Protection Trend  (snapshot every 3 s)",
                    color="white", fontsize=8, pad=5)
    if len(ttimes) > 1:
        xs = list(range(len(ttimes)))
        ax_tr.fill_between(xs, tnor, alpha=0.10, color=C_NORMAL)
        ax_tr.fill_between(xs, tblk, alpha=0.18, color=C_BLOCKED)
        ax_tr.fill_between(xs, tpas, alpha=0.22, color=C_PASSED)
        ax_tr.plot(xs, tnor, color=C_NORMAL,  lw=1.2, label=f"Normal  ({nor:,})")
        ax_tr.plot(xs, tblk, color=C_BLOCKED, lw=1.2, label=f"Blocked ({blk:,})")
        ax_tr.plot(xs, tpas, color=C_PASSED,  lw=1.2, label=f"Passed  ({pas:,})")
        ax_tr.set_xlabel("Time (snapshots)", color="#8b949e", fontsize=7)
        ax_tr.set_ylabel("Cumulative count", color="#8b949e", fontsize=7)
        ax_tr.legend(fontsize=7, framealpha=0.3, labelcolor="white",
                     facecolor=C_GRID, loc="upper left")
    else:
        ax_tr.text(0.5, 0.5, "Collecting data…",
                   transform=ax_tr.transAxes, ha="center",
                   va="center", color="#8b949e", fontsize=9)
    for sp in ax_tr.spines.values(): sp.set_edgecolor("#30363d")
    ax_tr.tick_params(colors="#8b949e", labelsize=7)

    # ── 4. ATTACK TYPE BAR ─────────────────────────────────────
    ax_atk.cla(); ax_atk.set_facecolor(C_BG)
    ax_atk.set_title("Attack Types", color="white", fontsize=8, pad=5)
    tc = collections.Counter(
        a for a in atypes if a not in ("normal","live","unknown"))
    if tc:
        labs = list(tc.keys()); vals = list(tc.values())
        cols = [C_BLOCKED, C_PASSED, C_IF, C_SVM][:len(labs)]
        bars = ax_atk.barh(labs, vals, color=cols, height=0.5,
                           edgecolor="#0d1117", linewidth=0.4)
        for bar, v in zip(bars, vals):
            ax_atk.text(bar.get_width() + max(vals)*0.02,
                        bar.get_y() + bar.get_height()/2,
                        str(v), va="center", ha="left",
                        color="white", fontsize=7)
        ax_atk.set_xlabel("Count", color="#8b949e", fontsize=7)
    else:
        ax_atk.text(0.5, 0.5, "No attacks yet",
                    transform=ax_atk.transAxes, ha="center",
                    va="center", color="#8b949e", fontsize=8)
    for sp in ax_atk.spines.values(): sp.set_edgecolor("#30363d")
    ax_atk.tick_params(colors="#8b949e", labelsize=7)

    # ── 5. PROTECTION PIE ──────────────────────────────────────
    ax_pie.cla(); ax_pie.set_facecolor(C_BG)
    ax_pie.set_title("Traffic Breakdown", color="white", fontsize=8, pad=5)
    nz = [(v,l,c) for v,l,c in
          zip([nor,blk,pas],["Normal","Blocked","Passed"],
              [C_NORMAL,C_BLOCKED,C_PASSED]) if v > 0]
    if nz:
        vals2, labs2, cols2 = zip(*nz)
        _, _, auts = ax_pie.pie(
            vals2, labels=labs2, colors=cols2,
            autopct="%1.1f%%", startangle=90,
            textprops={"color":"white","fontsize":7},
            pctdistance=0.78,
            wedgeprops={"linewidth":0.5,"edgecolor":"#0d1117"})
        for a in auts: a.set_fontsize(6)
    else:
        ax_pie.text(0.5, 0.5, "Warming up…",
                    transform=ax_pie.transAxes, ha="center",
                    va="center", color="#8b949e", fontsize=9)
    pc = "#3fb950" if prot_rt>=90 else ("#e3b341" if prot_rt>=70 else "#f85149")
    ax_pie.text(0.5, -0.14, f"Protection: {prot_rt:.1f}%",
                ha="center", color=pc, fontsize=8, fontweight="bold",
                transform=ax_pie.transAxes)

    # ── 6. SCORE HISTOGRAM ─────────────────────────────────────
    ax_hist.cla(); ax_hist.set_facecolor(C_BG)
    ax_hist.set_title("Ensemble Score Distribution",
                      color="white", fontsize=8, pad=5)
    if sw:
        bins = np.linspace(min(sw), max(sw), 30)
        pos  = [s for s in sw if s >= 0]
        neg  = [s for s in sw if s <  0]
        if pos: ax_hist.hist(pos, bins=bins, color=C_NORMAL,  alpha=0.75, label="Normal")
        if neg: ax_hist.hist(neg, bins=bins, color=C_BLOCKED, alpha=0.75, label="Anomaly")
        ax_hist.axvline(0,      color="white", lw=0.8, linestyle="--", alpha=0.6)
        ax_hist.axvline(avg_sc, color=C_ENS,  lw=0.9, linestyle=":",
                        label=f"avg {avg_sc:+.3f}")
        ax_hist.set_xlabel("Score", color="#8b949e", fontsize=7)
        ax_hist.set_ylabel("Count", color="#8b949e", fontsize=7)
        ax_hist.legend(fontsize=6, framealpha=0.3,
                       labelcolor="white", facecolor=C_GRID)
    for sp in ax_hist.spines.values(): sp.set_edgecolor("#30363d")
    ax_hist.tick_params(colors="#8b949e", labelsize=7)

    # ── 7. PROTECTION RATE GAUGE ───────────────────────────────
    ax_gage.cla(); ax_gage.set_facecolor(C_BG)
    ax_gage.set_title("Protection Rate Gauge",
                      color="white", fontsize=8, pad=5)
    ax_gage.set_xlim(0, 100); ax_gage.set_ylim(0, 1.2)
    ax_gage.set_yticks([])
    ax_gage.set_xlabel("Protection %", color="#8b949e", fontsize=7)
    ax_gage.barh(0.4, 70,  left=0,  height=0.35, color=C_BLOCKED, alpha=0.22)
    ax_gage.barh(0.4, 20,  left=70, height=0.35, color=C_PASSED,  alpha=0.22)
    ax_gage.barh(0.4, 10,  left=90, height=0.35, color=C_NORMAL,  alpha=0.22)
    for x, lbl in [(35,"Low"), (80,"Med"), (95,"High")]:
        ax_gage.text(x, 0.82, lbl, color="#8b949e",
                     fontsize=6, ha="center")
    needle_col = "#3fb950" if prot_rt>=90 else (
                 "#e3b341" if prot_rt>=70 else "#f85149")
    ax_gage.barh(0.4, prot_rt, height=0.35, color=needle_col, alpha=0.9)
    ax_gage.text(min(prot_rt+1, 93), 0.4, f"{prot_rt:.1f}%",
                 color="white", fontsize=10, fontweight="bold", va="center")
    for x in range(0, 101, 10):
        ax_gage.axvline(x, color="#30363d", lw=0.4, ymin=0.25, ymax=0.65)
    for sp in ax_gage.spines.values(): sp.set_edgecolor("#30363d")
    ax_gage.tick_params(colors="#8b949e", labelsize=7)

    # ── 8. LIVE STATS ──────────────────────────────────────────
    ax_st.cla(); ax_st.set_facecolor(C_BG); ax_st.axis("off")
    ax_st.set_title("Live Stats", color="white", fontsize=8, pad=5)

    fw_col = "#3fb950" if FIREWALL_ACTIVE else "#f85149"
    ec_col = "#3fb950" if GPU_ACTIVE      else "#8b949e"
    md_col = "#3fb950" if ready           else "#e3b341"
    md_str = "LIVE" if ready else f"warmup {tot}/{WARMUP}"
    sc_col = "#3fb950" if avg_sc >= 0 else ("#e3b341" if avg_sc > -0.3 else "#f85149")
    blkm   = "iptables" if USE_IPTABLES else "simulated"

    rows = [
        ("Firewall",   "ACTIVE" if FIREWALL_ACTIVE else "OFF", fw_col),
        ("Engine",     GPU_NAME[:15],    ec_col),
        ("Model",      md_str,           md_col),
        ("Blocking",   blkm,             "#58a6ff"),
        ("─"*14, "",  "#30363d"),
        ("Total pkts", f"{tot:,}",       "white"),
        ("Normal",     f"{nor:,}",       C_NORMAL),
        ("Detected",   f"{adet:,}",      "#e3b341"),
        ("BLOCKED",    f"{blk:,}",       C_BLOCKED),
        ("Passed",     f"{pas:,}",       C_PASSED),
        ("Anom rate",  f"{anom_rt:.1f}%","#e3b341"),
        ("Protected",  f"{prot_rt:.1f}%",pc),
        ("─"*14, "",  "#30363d"),
        ("Avg score",  f"{avg_sc:+.4f}", sc_col),
        ("Score σ",    f"{std_sc:.4f}",  C_SVM),
        ("IPs blocked",f"{len(blocked_ips)}","#bc8cff"),
    ]

    y = 0.97
    for label, value, color in rows:
        if label.startswith("─"):
            ax_st.axhline(y+0.01, color="#30363d", lw=0.4,
                          xmin=0.02, xmax=0.98)
            y -= 0.038; continue
        ax_st.text(0.03, y, label+":", color="#8b949e", fontsize=6.5,
                   transform=ax_st.transAxes, va="top")
        ax_st.text(0.97, y, value,   color=color,    fontsize=6.5,
                   fontweight="bold", transform=ax_st.transAxes,
                   va="top", ha="right")
        y -= 0.057

    ax_st.text(0.5, 0.01, datetime.now().strftime("%H:%M:%S"),
               color="#484f58", fontsize=6, ha="center",
               transform=ax_st.transAxes)


# ══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════
def main():
    global FIREWALL_ACTIVE, USE_IPTABLES

    parser = argparse.ArgumentParser(
        description="Network Firewall v2 — GPU Ensemble Anomaly Prevention"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--simulate",    action="store_true",
                      help="Simulated traffic (no root)")
    mode.add_argument("--live",        action="store_true",
                      help="Live Scapy capture (needs root)")
    parser.add_argument("--iface",      default=None,
                        help="Network interface for live capture")
    parser.add_argument("--no-firewall",action="store_true",
                        help="Detect only — don't block (unprotected compare mode)")
    parser.add_argument("--iptables",   action="store_true",
                        help="Use real iptables DROP rules (live+root only)")
    parser.add_argument("--load-model", default=None, metavar="FILE",
                        help="Load .pkl saved by network_anomaly_detector.py")
    parser.add_argument("--save-model", default=None, metavar="FILE",
                        help="Save trained ensemble to .pkl")
    parser.add_argument("--no-dashboard", action="store_true",
                        help="Run headless (no GUI) — log to stdout only")
    args = parser.parse_args()

    if args.no_firewall:
        FIREWALL_ACTIVE = False
    if args.iptables and args.live:
        USE_IPTABLES = True
        import atexit
        atexit.register(unblock_all_iptables)

    print("=" * 68)
    print("  Network Firewall & Anomaly Prevention  v2")
    print(f"  Engine     : {GPU_NAME}")
    print("  Models     : One-Class SVM (nu=0.05, gamma=0.05, RBF)")
    print("               Isolation Forest (150 trees, contamination=0.05)")
    print("  Scaler     : RobustScaler")
    print("  Features   : 12 engineered  (identical to detector v2)")
    print(f"  Firewall   : {'ACTIVE' if FIREWALL_ACTIVE else 'DISABLED'}")
    print(f"  Blocking   : {'iptables DROP' if USE_IPTABLES else 'simulated DROP'}")
    print("=" * 68)

    if args.load_model and os.path.exists(args.load_model) and JOBLIB_OK:
        global _scaler, svm_model, if_model, model_ready
        try:
            _scaler, svm_model, if_model = joblib.load(args.load_model)
            model_ready = True
            print(f"[FW] Loaded model from {args.load_model} — warmup skipped!")
        except Exception as e:
            print(f"[FW] Load failed ({e}) — training from scratch.")

    if args.simulate:
        print("[FW] Mode: SIMULATION")
        t = threading.Thread(target=simulate_traffic, daemon=True)
    else:
        print("[FW] Mode: LIVE CAPTURE")
        t = threading.Thread(target=start_live_capture, args=(args.iface,), daemon=True)
    t.start()

    fw = threading.Thread(target=inference_and_firewall_loop,
                          args=(args.save_model,), daemon=True)
    fw.start()

    if not model_ready:
        print(f"[FW] Warming up — need {WARMUP} packets…")

    if args.no_dashboard:
        print("[FW] Headless mode — logging to stdout. Press Ctrl+C to stop.\n")
        try:
            while True:
                time.sleep(2)
                with lock:
                    tot  = total_packets
                    blk  = anom_blocked
                    pas  = anom_passed
                    adet = anom_detected
                    sw   = list(score_window)
                avg   = f"{float(np.mean(sw)):+.4f}" if sw else "n/a"
                prot  = f"{blk/adet*100:.1f}%" if adet else "100.0%"
                rdy   = "LIVE" if model_ready else f"warmup {tot}/{WARMUP}"
                print(f"[FW]  pkts={tot:>6,}  blocked={blk:>5,}  "
                      f"passed={pas:>4,}  protected={prot:>7}  "
                      f"avg_score={avg:>8}  model={rdy}")
        except KeyboardInterrupt:
            print("\n[FW] Stopped.")
        finally:
            if USE_IPTABLES:
                unblock_all_iptables()
    else:
        print("[FW] Dashboard launching — close window to exit.\n")
        fig, ax_tl, ax_sc, ax_tr, ax_atk, \
            ax_pie, ax_hist, ax_gage, ax_st = build_dashboard()
        anim = FuncAnimation(
            fig, animate,
            fargs=(ax_tl, ax_sc, ax_tr, ax_atk,
                   ax_pie, ax_hist, ax_gage, ax_st),
            interval=900, cache_frame_data=False
        )
        try:
            plt.show()
        except KeyboardInterrupt:
            print("\n[FW] Interrupted.")
        finally:
            if USE_IPTABLES:
                unblock_all_iptables()


if __name__ == "__main__":
    main()
