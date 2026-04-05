# Network Anomaly Detection & Firewall System (v2)

A real-time **AI-powered network monitoring and prevention system** that detects anomalous traffic patterns and optionally blocks malicious sources using a hybrid machine learning approach.

This project combines **unsupervised anomaly detection** with a lightweight firewall engine to simulate or enforce intrusion prevention in live environments.

---

## Overview

This system consists of three main components:

* **Anomaly Detector**

  * Uses an ensemble of:

    * One-Class SVM
    * Isolation Forest
  * Learns normal network behavior and flags deviations

* **Firewall Engine**

  * Consumes predictions from the detector
  * Blocks suspicious traffic (optional via iptables)

* **Orchestration Script**

  * Manages both processes
  * Handles configuration, logging, and execution modes

---

## Features

* Real-time packet analysis using Scapy
* Ensemble anomaly detection (SVM + Isolation Forest)
* Automatic feature engineering (12-dimensional vector)
* Optional GPU acceleration via NVIDIA RAPIDS (cuML)
* Live traffic capture or simulation mode
* Real-time visualization dashboards (Matplotlib)
* Automated firewall response (iptables integration)
* Logging and reproducibility via saved models

---

## Architecture

```id="l9r3gq"
Traffic Source
     ↓
Feature Extraction (12 features)
     ↓
ML Ensemble (SVM + Isolation Forest)
     ↓
Decision Engine
     ↓
[Normal]      [Anomaly]
   ↓              ↓
 Logging      Firewall Action (optional)
```

---

## Minimum System Requirements

### Hardware

* **CPU:** Dual-core processor (Intel/AMD, 2.0 GHz or higher)
* **RAM:** Minimum 4 GB (8 GB recommended for live monitoring)
* **Disk Space:** At least 500 MB free (for logs and models)
* **GPU (Optional):**

  * NVIDIA GPU with CUDA support (for RAPIDS cuML acceleration)

---

### Software

* **Operating System:**

  * Linux (Ubuntu/Debian recommended)
  * Required for:

    * Live packet capture (Scapy)
    * Firewall integration (iptables)

* **Python:**

  * Python 3.8 or higher

* **Shell:**

  * Bash (required for `network_monitor.sh`)

---

### Network Requirements

* Root or sudo privileges (for live capture and firewall mode)
* Valid network interface (e.g., `eth0`, `wlan0`, `wlp2s0`)

---

## Installation

### Install dependencies

```bash id="6bwufw"
pip install scapy scikit-learn matplotlib numpy joblib
```

### Optional (GPU acceleration)

```bash id="8q5v5j"
pip install cuml-cu12 --extra-index-url=https://pypi.nvidia.com
```

---

## Usage

### 1. Simulation Mode (Safe)

Runs without root privileges using synthetic traffic:

```bash id="5r4rrl"
./network_monitor.sh --simulate
```

With dashboard:

```bash id="gbv6mz"
./network_monitor.sh --simulate --debug
```

---

### 2. Live Monitoring

Capture real network traffic:

```bash id="2iql9d"
sudo ./network_monitor.sh --live --iface wlan0
```

If unsure about interface:

```bash id="8ajpxy"
ip a
```

---

### 3. Enable Firewall Blocking

```bash id="4mjdh1"
sudo ./network_monitor.sh --live --iptables
```

This will actively block suspicious IPs using `iptables`.

---

### 4. Detector or Firewall Only

```bash id="6qgpx8"
./network_monitor.sh --detector-only --simulate
./network_monitor.sh --firewall-only --simulate
```

---

### 5. Model Persistence

Save trained model:

```bash id="1hhrcj"
./network_monitor.sh --simulate --save-model model.pkl
```

Load existing model:

```bash id="7ak6mg"
./network_monitor.sh --simulate --load-model model.pkl
```

---

## Feature Engineering

Each packet is converted into a 12-dimensional feature vector:

* Packet size and log-scaled size
* Inter-arrival time (IAT) and log IAT
* Protocol encoding
* Source and destination ports
* Privileged port indicator
* Port ratio (scan detection)
* TCP flags and flag complexity
* Rolling IAT mean (burst detection)

This improves detection accuracy over simpler feature sets.

---

## Machine Learning Model

### Ensemble Strategy

* **One-Class SVM**

  * Learns boundary of normal traffic
* **Isolation Forest**

  * Detects anomalies via random partitioning

### Decision

```id="g9vcaz"
Final Score = 0.45 * SVM + 0.55 * Isolation Forest
```

* Score ≥ 0 → Normal
* Score < 0 → Anomaly

---

## Firewall Behavior

When enabled:

* Anomalous packets trigger:

  * IP tracking
  * Optional blocking via `iptables`

Example rule:

```bash id="zthk7n"
iptables -I INPUT -s <IP> -j DROP
```

---

## Logging

Logs are stored in:

```id="7pmofd"
./logs/
```

Includes:

* Detector logs
* Firewall logs
* Timestamped sessions

---

## Notes

* Requires root privileges for live capture and firewall mode
* GPU acceleration is optional but improves SVM performance
* Simulation mode is recommended for testing and development

---

## Attribution

This project was designed and developed with the assistance of AI-based tools, including system architecture design, code generation, and optimization support.

---

## License

This project is intended for educational and research purposes. Use responsibly in controlled environments.

---


