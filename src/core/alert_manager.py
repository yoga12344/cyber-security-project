"""
src/core/alert_manager.py

Central helper for managing and persisting SOAR/IDS alerts in
st.session_state across Streamlit reruns.

Each alert record has the schema:
{
    "timestamp":   ISO-8601 string,
    "source_ip":   str,
    "dst_ip":      str,
    "attack_type": str,
    "action":      "BLOCK" | "ALERT",
    "confidence":  float (0-1),
    "reason":      str,
    "intel":       dict  (from ThreatIntelAPI),
    "shap_png":    bytes | None,
}
"""

import datetime
import io
import numpy as np
import shap
import matplotlib
matplotlib.use("Agg")   # non-interactive backend
import matplotlib.pyplot as plt
import streamlit as st


# ---------------------------------------------------------------------------
# Session-state bootstrap (call once at app startup)
# ---------------------------------------------------------------------------

def init_alert_state():
    """Ensure all required session_state keys exist."""
    defaults = {
        "alerts_json":         [],
        "logs":                [],
        "latest_shap_img":     None,
        "latest_shap_flow_id": 0,
        "stats": {
            "total_flows":    0,
            "malicious_flows": 0,
            "blocked_ips":    set(),
            "attack_types":   {},
        },
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ---------------------------------------------------------------------------
# Core alert helpers
# ---------------------------------------------------------------------------

def add_alert(
    src_ip: str,
    dst_ip: str,
    attack_type: str,
    confidence: float,
    intel: dict,
    action: str = "ALERT",
    reason: str = "",
    shap_png: bytes | None = None,
):
    """Append a structured alert to session_state.alerts_json and logs."""
    record = {
        "timestamp":   datetime.datetime.utcnow().isoformat() + "Z",
        "source_ip":   src_ip,
        "dst_ip":      dst_ip,
        "attack_type": attack_type,
        "action":      action,
        "confidence":  round(float(confidence), 4),
        "reason":      reason,
        "intel":       intel,
    }
    if shap_png is not None:
        record["shap_png"] = "embedded"   # don't json-serialize bytes

    st.session_state.alerts_json.append(record)

    # Build log line
    country   = intel.get("country",      "Unknown")
    feed      = intel.get("threat_feed",  "Unknown")
    intel_str = f"({country}) Feed: {feed}"

    if action == "BLOCK":
        st.session_state.logs.append(
            f"🔴 [SOAR BLOCK] {src_ip} {intel_str} | {reason}"
        )
    else:
        st.session_state.logs.append(
            f"🟠 [IDS ALERT] {attack_type} from {src_ip} {intel_str} (Conf: {confidence:.2f})"
        )


def update_stats(attack_type: str, src_ip: str, was_blocked: bool):
    """Update KPI counters in session_state."""
    st.session_state.stats["total_flows"]    += 1
    st.session_state.stats["malicious_flows"] += 1
    atk = st.session_state.stats["attack_types"]
    atk[attack_type] = atk.get(attack_type, 0) + 1
    if was_blocked:
        st.session_state.stats["blocked_ips"].add(src_ip)


# ---------------------------------------------------------------------------
# SHAP helpers
# ---------------------------------------------------------------------------

def generate_shap_png(
    explainer,
    X_scaled_row: "pd.DataFrame",
    pred_class: int,
    flow_id: int,
) -> bytes | None:
    """
    Render a SHAP force-plot for a single row and return PNG bytes.
    Updates st.session_state.latest_shap_img so the sidebar download button
    always shows the most recent explanation.
    """
    try:
        shap_values = explainer.shap_values(X_scaled_row)
        base_value  = explainer.expected_value

        if isinstance(base_value, (list, np.ndarray)):
            base = base_value[pred_class]
            sv   = (
                shap_values[pred_class]
                if isinstance(shap_values, list)
                else shap_values[:, :, pred_class]
            )
        else:
            base = base_value
            sv   = shap_values

        fig = shap.force_plot(
            base, sv[0, :], X_scaled_row.iloc[0, :],
            matplotlib=True, show=False
        )
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
        plt.close(fig)
        png_bytes = buf.getvalue()

        st.session_state.latest_shap_img     = png_bytes
        st.session_state.latest_shap_flow_id = flow_id

        return png_bytes
    except Exception as e:
        st.warning(f"SHAP generation failed: {e}")
        return None
