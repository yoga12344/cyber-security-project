# AI-Powered Next-Gen Intrusion Detection & Response System (NG-IDS / NG-SOAR Lite)

![License](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.10+-yellow.svg)

A professional-grade, demo-ready prototype for a machine learning-based Intrusion Detection & Response System. This system ingests network traffic data, detects anomalies in near real-time, explains detections using Explainable AI (SHAP), correlates alerts to reduce false positives, visualizes them on an interactive dashboard, and suggests targeted responses.

---

## 🛑 Ethical & Usage Warning
**For educational and research use only.** This project is intended for isolated lab environments and defensive cybersecurity research. All testing must be conducted on networks and devices you own or have explicit authorization to test.

---

## 🏛️ Architecture

```mermaid
graph TD
    subgraph Data Flow
        A[Offline Pcap/CSV] --> C[Data Ingestion Module]
        B[Live Zeek/Suricata Logs] --> C
    end
    
    subgraph Processing & Feature Engineering
        C --> D[Feature Extraction & Scaling]
        D -->|Top 35 Features| E[Model Inference Engine]
    end

    subgraph Hybrid ML Engine
        E -->|Primary| F1[LightGBM Classifier]
        E -->|Secondary| F2[LSTM Sequence]
        E -->|Fallback| F3[Isolation Forest]
    end

    subgraph Explainability & Correlation
        F1 --> G[SHAP Explainer]
        F2 --> G
        F3 --> G
        G --> H[Alert Correlation & Aggregation]
    end

    subgraph Response & Visualization
        H --> I[Streamlit Dashboard]
        H --> J[Response Automator]
        J -->|Simulated| K[iptables block / API call]
    end
```

## ✨ Key Features
- **Hybrid ML Engine:** Uses LightGBM for fast multi-class tabular classification and Isolation Forest for zero-day unsupervised anomaly detection.
- **Explainable AI (XAI):** Integrated SHAP TreeExplainer generates per-prediction explanations (force plots) to show SOC analysts exactly *why* traffic was flagged.
- **Alert Correlation:** Groups alerts by IP and time window to dramatically reduce false positives, only triggering blocking actions on high-confidence or repeated suspicious activity.
- **Automated Response (SOAR):** Simulates firewall configurations (e.g., `iptables` rules) and generates JSON payloads for endpoints like TheHive/Cortex.
- **Interactive Dashboard:** Built with Streamlit to visualize real-time simulated traffic, AI metrics, and logs.
- **Rigorous Evaluation Framework:** Comparative benchmarking (LightGBM, XGBoost, Random Forest, LSTM) with ablation studies, returning Macro F1, Weighted F1, and Precision@FPR=0.01.
- **Live Flow Capture:** Scapy-based network sensor (`src/live_capture/capture.py`) for live packet analysis.
- **Threat Intelligence Integration:** Deterministic checks via internal DB or external API (AbuseIPDB API key optionally loaded via `.env`).

## 🛠️ Setup & Quickstart

### Prerequisites
- Python 3.10+
- Git
- Docker & docker-compose (optional, for containerized run)

### Installation
1. Clone the repository:
   ```bash
   git clone <repo-url>
   cd Cyber-security-project
   ```
2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the System

1. **Download the Data Subset**
   *(We use subsets of the CIC-IDS2018 dataset for demo purposes)*
   ```bash
   python src/data_ingestion/download_data.py
   ```

2. **Run Preprocessing Pipeline**
   ```bash
   python src/data_ingestion/preprocess.py
   ```

3. **Train the Machine Learning Models**
   ```bash
   python src/models/train.py
   ```

4. **Launch the Demo Dashboard**
   ```bash
   streamlit run dashboard/app.py
   ```

5. **Run the Rigorous Evaluation (Conference Benchmarks)**
   ```bash
   python src/evaluation/run_experiments.py
   ```

6. **Start Live Flow Capture**
   ```bash
   python src/live_capture/capture.py
   ```

### Docker Deployment
To run the dashboard in a container:
```bash
docker-compose up --build -d
```
The dashboard will be available at `http://localhost:8501`.

## 🎬 Demo Script Outline (3-5 mins)
1. **Overview (1 min):** Explain the architecture—hybrid ML engine using LightGBM and Isolation Forest on CIC-IDS2018 data.
2. **Dashboard UI (1 min):** Show the normal traffic flowing through the Streamlit interface safely. 
3. **Attack Detection (1 min):** Increase the slider speed and watch a DDoS or Brute Force simulated attack trigger. Highlight the high confidence score and the `st_shap` visualization explaining which exact features (e.g., flow duration, packet size) triggered the alert.
4. **SOAR Response (1 min):** Show how the Alert Correlator detected repeated instances from the same IP (within a 5-minute sliding window), generated a JSON alert, and simulated an `iptables` drop rule. Export the JSON using the dashboard button.

## ⚠️ Limitations & Future Work
- **Class Imbalance:** Rare attacks (e.g., Infiltration) may report lower F1 scores due to natural dataset skew. We use balanced class weights, but oversampling (SMOTE) could further optimize this in future iterations.
- **Production CI/CD:** Move from local Docker to a Kubernetes deploy and push alerts real-time to TheHive/Cortex endpoints.

## 🧠 Threat Model & Dataset
The system uses the **CIC-IDS2018** AWS dataset. It is capable of detecting patterns related to:
- **DDoS / DoS** (e.g., Slowloris, Hulk)
- **Brute Force** (Web, XSS, SSH)
- **Infiltration**
- **Botnet** traffic

*Note: For integration with ELK or Kibana in a production environment, simply direct the JSON alert outputs generated by the `AlertCorrelator` into a Filebeat agent.*

## 📜 License & Citation
MIT License.
Dataset citation: *Sharafaldin, I., Lashkari, A.H., and Ghorbani, A.A., 2018. Toward generating a new intrusion detection dataset and intrusion traffic characterization. CIC-IDS2018.*
