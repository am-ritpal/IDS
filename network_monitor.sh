#!/usr/bin/env bash
# =============================================================
#  network_monitor.sh
#  Launcher for Network Anomaly Detector v2 + Firewall v2
#
#  USAGE
#  -----
#  Default  — headless, both processes, logs to stdout:
#      ./network_monitor.sh [--simulate | --live] [OPTIONS]
#
#  Debug    — opens both Matplotlib dashboards:
#      ./network_monitor.sh --debug [--simulate | --live] [OPTIONS]
#
#  OPTIONS
#  -------
#    --simulate          Use synthetic traffic (no root required)
#    --live              Use live Scapy capture (requires root/sudo)
#    --iface <name>      Network interface for live capture (e.g. eth0)
#    --debug             Open both dashboards (GUI mode)
#    --no-firewall       Run detector only, firewall detection disabled
#    --iptables          Enable real iptables DROP rules (live+root only)
#    --load-model <file> Load shared .pkl model (skips warmup on both)
#    --save-model <file> Save trained model to .pkl
#    --log-dir <dir>     Write per-process log files here (default: ./logs)
#    --detector-only     Start only the anomaly detector
#    --firewall-only     Start only the firewall
#    --help | -h         Show this help
#
#  EXAMPLES
#  --------
#    ./network_monitor.sh --simulate
#    ./network_monitor.sh --simulate --debug
#    ./network_monitor.sh --live --iface eth0 --debug
#    sudo ./network_monitor.sh --live --iptables
#    ./network_monitor.sh --simulate --save-model model.pkl
#    ./network_monitor.sh --simulate --load-model model.pkl --debug
#
#  REQUIREMENTS
#  ------------
#    pip install scapy scikit-learn matplotlib numpy joblib
#    (optional GPU) pip install cuml-cu12 --extra-index-url=https://pypi.nvidia.com
# =============================================================

set -euo pipefail

# ─── colour helpers ──────────────────────────────────────────
RED='\033[0;31m'; GRN='\033[0;32m'; YLW='\033[1;33m'
BLU='\033[0;34m'; CYN='\033[0;36m'; WHT='\033[1;37m'
DIM='\033[2m';    RST='\033[0m'

banner() {
    echo -e "${CYN}"
    echo "  ╔══════════════════════════════════════════════════════╗"
    echo "  ║   Network Anomaly Detector v2  +  Firewall v2        ║"
    echo "  ║   Ensemble SVM + Isolation Forest  ·  GPU-Enhanced   ║"
    echo "  ╚══════════════════════════════════════════════════════╝"
    echo -e "${RST}"
}

info()    { echo -e "${GRN}[INFO]${RST}  $*"; }
warn()    { echo -e "${YLW}[WARN]${RST}  $*"; }
err()     { echo -e "${RED}[ERR ]${RST}  $*" >&2; }
section() { echo -e "\n${WHT}──────  $*  ──────${RST}"; }

# ─── defaults ────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DETECTOR_PY="${SCRIPT_DIR}/network_anomaly_detector.py"
FIREWALL_PY="${SCRIPT_DIR}/network_firewall.py"

DEBUG=false
MODE=""           # --simulate or --live
IFACE=""
NO_FIREWALL=false
IPTABLES=false
LOAD_MODEL=""
SAVE_MODEL=""
LOG_DIR="${SCRIPT_DIR}/logs"
DETECTOR_ONLY=false
FIREWALL_ONLY=false

# PIDs of background processes (for cleanup)
DET_PID=""
FW_PID=""

# ─── parse args ──────────────────────────────────────────────
show_help() {
    sed -n '/^#  USAGE/,/^# ====/p' "$0" | sed 's/^#//' | sed 's/^ //'
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --debug)          DEBUG=true          ;;
        --simulate)       MODE="--simulate"   ;;
        --live)           MODE="--live"       ;;
        --iface)          IFACE="$2"; shift   ;;
        --no-firewall)    NO_FIREWALL=true    ;;
        --iptables)       IPTABLES=true       ;;
        --load-model)     LOAD_MODEL="$2"; shift ;;
        --save-model)     SAVE_MODEL="$2"; shift ;;
        --log-dir)        LOG_DIR="$2"; shift ;;
        --detector-only)  DETECTOR_ONLY=true  ;;
        --firewall-only)  FIREWALL_ONLY=true  ;;
        --help|-h)        show_help            ;;
        *) err "Unknown option: $1"; show_help ;;
    esac
    shift
done

# ─── validation ──────────────────────────────────────────────
banner

if [[ -z "$MODE" ]]; then
    err "You must pass --simulate or --live"
    echo -e "  ${DIM}Usage: $0 --simulate${RST}"
    echo -e "         ${DIM}$0 --live --iface eth0${RST}"
    exit 1
fi

if [[ ! -f "$DETECTOR_PY" ]]; then
    err "Not found: $DETECTOR_PY"
    err "Put network_anomaly_detector.py in the same directory as this script."
    exit 1
fi

if [[ ! -f "$FIREWALL_PY" ]]; then
    err "Not found: $FIREWALL_PY"
    err "Put network_firewall.py in the same directory as this script."
    exit 1
fi

# Check Python
PYTHON=$(command -v python3 || command -v python || true)
if [[ -z "$PYTHON" ]]; then
    err "Python not found. Install Python 3.8+ and try again."
    exit 1
fi
PY_VER=$("$PYTHON" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
info "Python: $PYTHON  (v$PY_VER)"

# Check required packages
check_pkg() {
    "$PYTHON" -c "import $1" 2>/dev/null && echo -e "  ${GRN}✓${RST} $1" \
        || { echo -e "  ${RED}✗${RST} $1  ${DIM}(pip install $2)${RST}"; MISSING=1; }
}
section "Checking dependencies"
MISSING=0
check_pkg sklearn    scikit-learn
check_pkg numpy      numpy
check_pkg matplotlib matplotlib
check_pkg joblib     joblib
check_pkg scapy      scapy
# GPU (optional)
if "$PYTHON" -c "import cuml" 2>/dev/null; then
    echo -e "  ${GRN}✓${RST} cuml  ${DIM}(NVIDIA GPU active)${RST}"
else
    echo -e "  ${DIM}·  cuml not found — CPU mode (optional GPU: pip install cuml-cu12 --extra-index-url=https://pypi.nvidia.com)${RST}"
fi
if [[ "$MISSING" -eq 1 ]]; then
    err "Missing packages above. Run: pip install scapy scikit-learn matplotlib numpy joblib"
    exit 1
fi

# Live capture needs root
if [[ "$MODE" == "--live" && "$EUID" -ne 0 ]]; then
    warn "Live capture needs root. Re-running with sudo…"
    exec sudo "$0" "$@"
fi

# ─── build Python argument lists ─────────────────────────────
build_common_args() {
    local args="$MODE"
    [[ -n "$IFACE"       ]] && args+=" --iface $IFACE"
    [[ -n "$LOAD_MODEL"  ]] && args+=" --load-model $LOAD_MODEL"
    [[ -n "$SAVE_MODEL"  ]] && args+=" --save-model $SAVE_MODEL"
    echo "$args"
}

DET_ARGS="$(build_common_args)"
FW_ARGS="$(build_common_args)"
[[ "$NO_FIREWALL" == true ]] && FW_ARGS+=" --no-firewall"
[[ "$IPTABLES"    == true ]] && FW_ARGS+=" --iptables"

# Headless flag (omitted in --debug mode so dashboards open)
if [[ "$DEBUG" == false ]]; then
    DET_ARGS+=" --no-dashboard"
    FW_ARGS+=" --no-dashboard"
fi

# ─── log directory ───────────────────────────────────────────
mkdir -p "$LOG_DIR"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
DET_LOG="${LOG_DIR}/detector_${TIMESTAMP}.log"
FW_LOG="${LOG_DIR}/firewall_${TIMESTAMP}.log"

# ─── cleanup on exit ─────────────────────────────────────────
cleanup() {
    echo ""
    section "Shutting down"
    if [[ -n "$DET_PID" ]] && kill -0 "$DET_PID" 2>/dev/null; then
        info "Stopping detector  (PID $DET_PID)…"
        kill "$DET_PID" 2>/dev/null && wait "$DET_PID" 2>/dev/null || true
    fi
    if [[ -n "$FW_PID" ]] && kill -0 "$FW_PID" 2>/dev/null; then
        info "Stopping firewall  (PID $FW_PID)…"
        kill "$FW_PID"  2>/dev/null && wait "$FW_PID"  2>/dev/null || true
    fi
    echo ""
    info "Logs saved to:"
    [[ -f "$DET_LOG" ]] && echo -e "  ${DIM}Detector : $DET_LOG${RST}"
    [[ -f "$FW_LOG"  ]] && echo -e "  ${DIM}Firewall : $FW_LOG${RST}"
    echo ""
    info "Done."
}
trap cleanup EXIT INT TERM

# ─── launch ──────────────────────────────────────────────────
section "Configuration"
echo -e "  Mode         : ${WHT}$MODE${RST}"
echo -e "  Debug/GUI    : ${WHT}$DEBUG${RST}"
echo -e "  Firewall     : ${WHT}$([ "$NO_FIREWALL" == true ] && echo DISABLED || echo ACTIVE)${RST}"
[[ -n "$IFACE"      ]] && echo -e "  Interface    : ${WHT}$IFACE${RST}"
[[ -n "$LOAD_MODEL" ]] && echo -e "  Load model   : ${WHT}$LOAD_MODEL${RST}"
[[ -n "$SAVE_MODEL" ]] && echo -e "  Save model   : ${WHT}$SAVE_MODEL${RST}"
echo -e "  Log dir      : ${DIM}$LOG_DIR${RST}"

if [[ "$DEBUG" == true ]]; then
    echo -e "\n  ${YLW}Debug mode — both Matplotlib dashboards will open.${RST}"
    echo -e "  ${DIM}Close both windows or press Ctrl+C to stop.${RST}"
else
    echo -e "\n  ${GRN}Headless mode — structured log output below.${RST}"
    echo -e "  ${DIM}Run with --debug to open dashboards.${RST}"
    echo -e "  ${DIM}Press Ctrl+C to stop both processes.${RST}"
fi

section "Starting processes"

# ── Detector ─────────────────────────────────────────────────
if [[ "$FIREWALL_ONLY" == false ]]; then
    info "Starting anomaly detector…"
    info "  ${DIM}$PYTHON $DETECTOR_PY $DET_ARGS${RST}"
    if [[ "$DEBUG" == true ]]; then
        "$PYTHON" "$DETECTOR_PY" $DET_ARGS 2>&1 | tee "$DET_LOG" &
    else
        "$PYTHON" "$DETECTOR_PY" $DET_ARGS 2>&1 | \
            tee "$DET_LOG" | \
            sed "s/^/$(echo -e "${BLU}[DET]${RST}") /" &
    fi
    DET_PID=$!
    info "  Detector PID: ${WHT}$DET_PID${RST}"
fi

# Small stagger so both don't train simultaneously on the same model file
[[ "$DETECTOR_ONLY" == false && "$FIREWALL_ONLY" == false ]] && sleep 0.4

# ── Firewall ─────────────────────────────────────────────────
if [[ "$DETECTOR_ONLY" == false ]]; then
    info "Starting firewall prevention system…"
    info "  ${DIM}$PYTHON $FIREWALL_PY $FW_ARGS${RST}"
    if [[ "$DEBUG" == true ]]; then
        "$PYTHON" "$FIREWALL_PY" $FW_ARGS 2>&1 | tee "$FW_LOG" &
    else
        "$PYTHON" "$FIREWALL_PY" $FW_ARGS 2>&1 | \
            tee "$FW_LOG" | \
            sed "s/^/$(echo -e "${RED}[FW ]${RST}") /" &
    fi
    FW_PID=$!
    info "  Firewall  PID: ${WHT}$FW_PID${RST}"
fi

echo ""

# ─── headless: print a live combined summary every 10 s ──────
if [[ "$DEBUG" == false ]]; then
    section "Live output  ${DIM}(Ctrl+C to stop)${RST}"
    echo -e "${DIM}  [DET] = detector   [FW ] = firewall   [SYS] = system${RST}\n"

    # Watch both PIDs and exit script if both die
    monitor_pids() {
        while true; do
            sleep 10
            DET_ALIVE=false; FW_ALIVE=false
            [[ -n "$DET_PID" ]] && kill -0 "$DET_PID" 2>/dev/null && DET_ALIVE=true
            [[ -n "$FW_PID"  ]] && kill -0 "$FW_PID"  2>/dev/null && FW_ALIVE=true

            if [[ "$DETECTOR_ONLY" == false && "$FIREWALL_ONLY" == false ]]; then
                if [[ "$DET_ALIVE" == false && "$FW_ALIVE" == false ]]; then
                    echo -e "\n${YLW}[SYS]${RST}  Both processes exited — stopping." >&2
                    exit 0
                fi
                [[ "$DET_ALIVE" == false ]] && \
                    echo -e "${YLW}[SYS]${RST}  Detector exited (PID $DET_PID)."
                [[ "$FW_ALIVE"  == false ]] && \
                    echo -e "${YLW}[SYS]${RST}  Firewall exited (PID $FW_PID)."
            elif [[ "$DETECTOR_ONLY" == true && "$DET_ALIVE" == false ]]; then
                echo -e "\n${YLW}[SYS]${RST}  Detector exited." >&2; exit 0
            elif [[ "$FIREWALL_ONLY" == true && "$FW_ALIVE" == false ]]; then
                echo -e "\n${YLW}[SYS]${RST}  Firewall exited." >&2; exit 0
            fi
        done
    }
    monitor_pids &
    MONITOR_PID=$!

    # Wait for either process (or Ctrl+C)
    wait $DET_PID $FW_PID 2>/dev/null || true
    kill "$MONITOR_PID" 2>/dev/null || true

else
    # ── debug: wait for both GUI windows to close ─────────────
    section "Dashboards open  ${DIM}(close windows or Ctrl+C to stop)${RST}"
    wait $DET_PID $FW_PID 2>/dev/null || true
fi
