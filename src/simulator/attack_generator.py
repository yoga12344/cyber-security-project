"""
src/simulator/attack_generator.py

Orchestrates synthetic attack flow generation.  Given an attack type it:
  1. Calls the matching template generator for each requested flow
  2. Aligns the resulting DataFrame columns to the model's *selected_features* list
     (filling any missing columns with 0, dropping any extras)
  3. Scales the features using the saved StandardScaler
  4. Returns BOTH the raw (unscaled) DataFrame (for logging/display) and the
     scaled DataFrame ready to be fed directly into lgbm.predict / shap.

Designed to be called from dashboard/app.py with zero extra setup.
"""

import random
import pandas as pd
import numpy as np
from datetime import datetime
from src.simulator.attack_templates import get_generator, get_attack_names


# Malicious-looking public IPs for synthetic flows
_ATTACKER_IPS = [
    "185.220.101.23",   # Known Tor Exit Node range
    "45.142.212.100",   # Common scanner subnet
    "91.108.4.55",      # Botnet C2 example
    "194.165.16.42",    # Brute-force origin
    "103.75.190.12",    # APT-attributed range
]


class RedTeamAttackSimulator:
    """
    Generates realistic synthetic attack flows and pre-processes them
    for the existing ML pipeline.

    Usage (from app.py):
        simulator = RedTeamAttackSimulator(features, scaler)
        raw_df, scaled_df = simulator.inject_attack("DoS Hulk", num_flows=12)
    """

    def __init__(self, feature_columns: list, scaler):
        """
        Args:
            feature_columns: the *selected_features* list saved by preprocess.py
            scaler: the fitted StandardScaler saved by preprocess.py
        """
        self.feature_columns = feature_columns
        self.scaler = scaler

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def inject_attack(
        self,
        attack_type: str,
        num_flows: int = 10,
        target_ip: str = "10.0.0.5",
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Generate `num_flows` synthetic flows for `attack_type`.

        Returns:
            raw_df    : unscaled DataFrame with metadata (Src IP, Dst IP …)
            scaled_df : scaled feature DataFrame aligned to feature_columns,
                        ready to pass to lgbm.predict() / shap()
        """
        generator = get_generator(attack_type)
        rows = []

        for i in range(num_flows):
            flow = generator()
            flow["Label"]     = attack_type
            flow["Timestamp"] = datetime.now().isoformat()
            flow["Src IP"]    = random.choice(_ATTACKER_IPS)
            flow["Dst IP"]    = target_ip
            rows.append(flow)

        raw_df = pd.DataFrame(rows)

        # ── Step 1: Build full 78-column DataFrame for the scaler ──────
        # The scaler was fitted on ALL features before feature selection.
        # Fill any column the templates didn't produce with 0.
        scaler_cols = list(self.scaler.feature_names_in_)
        full_df = raw_df.reindex(columns=scaler_cols, fill_value=0.0)
        full_df = full_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        # ── Step 2: Scale (all 78 columns) ─────────────────────────────
        scaled_full = self.scaler.transform(full_df)
        scaled_full_df = pd.DataFrame(scaled_full, columns=scaler_cols)

        # ── Step 3: Slice to the 35 selected features for LightGBM ─────
        scaled_df = scaled_full_df[self.feature_columns]

        return raw_df, scaled_df

    @staticmethod
    def available_attacks() -> list:
        return get_attack_names()
