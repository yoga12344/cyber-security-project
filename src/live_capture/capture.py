"""
src/live_capture/capture.py

Real-time network flow capture module using Scapy.
This module listens to a network interface, aggregates packets into bi-directional flows,
extracts basic statistical features, pads/aligns them to the 78 features expected by the 
ML pipeline's StandardScaler, and provides a continuous stream of pandas DataFrames 
for the LightGBM model.
"""

import time
import threading
import pandas as pd
import numpy as np
from collections import defaultdict
import logging

try:
    from scapy.all import sniff, IP, TCP, UDP
except ImportError:
    logging.warning("Scapy is not installed. Live capture will require 'pip install scapy'.")

class LiveFlowCapture:
    def __init__(self, interface=None, timeout_sec=10, max_flows=1000, scaler=None, selected_features=None):
        """
        Args:
            interface: The network interface to sniff on (e.g., 'eth0', 'Wi-Fi'). If None, sniffs all.
            timeout_sec: Time in seconds before a flow is considered "finished" and exported.
            max_flows: Max number of active flows to track in memory to prevent OOM.
            scaler: Fitted StandardScaler from the ML pipeline.
            selected_features: The 35 selected feature names for LightGBM.
        """
        self.interface = interface
        self.timeout_sec = timeout_sec
        self.max_flows = max_flows
        self.scaler = scaler
        self.selected_features = selected_features
        
        # flow_id -> flow_stats dict
        self.active_flows = defaultdict(lambda: {
            'start_time': time.time(),
            'last_time': time.time(),
            'fwd_pkts': 0, 'bwd_pkts': 0,
            'fwd_bytes': 0, 'bwd_bytes': 0,
            'src_ip': '', 'dst_ip': '',
            'src_port': 0, 'dst_port': 0,
            'protocol': 0
        })
        
        self.ready_flows = []  # List of dicts ready to be processed
        self._stop_event = threading.Event()
        self._capture_thread = None

    def _packet_callback(self, pkt):
        if not pkt.haslayer(IP):
            return

        ip_layer = pkt[IP]
        src_ip = ip_layer.src
        dst_ip = ip_layer.dst
        proto = ip_layer.proto
        pkt_len = len(pkt)
        
        src_port, dst_port = 0, 0
        if pkt.haslayer(TCP):
            src_port = pkt[TCP].sport
            dst_port = pkt[TCP].dport
        elif pkt.haslayer(UDP):
            src_port = pkt[UDP].sport
            dst_port = pkt[UDP].dport
            
        # Determine flow direction (arbitrary: smallest IP first to unify bi-directional)
        if src_ip < dst_ip:
            flow_key = (src_ip, dst_ip, src_port, dst_port, proto)
            direction = 'fwd'
        else:
            flow_key = (dst_ip, src_ip, dst_port, src_port, proto)
            direction = 'bwd'

        # Update flow stats
        now = time.time()
        flow = self.active_flows[flow_key]
        flow['last_time'] = now
        flow['src_ip'] = src_ip
        flow['dst_ip'] = dst_ip
        flow['dst_port'] = dst_port
        flow['protocol'] = proto
        
        if direction == 'fwd':
            flow['fwd_pkts'] += 1
            flow['fwd_bytes'] += pkt_len
        else:
            flow['bwd_pkts'] += 1
            flow['bwd_bytes'] += pkt_len

        # Cleanup old flows implicitly via a separate loop or threshold check
        if len(self.active_flows) > self.max_flows:
            self._flush_old_flows(now)

    def _flush_old_flows(self, current_time):
        keys_to_delete = []
        for key, flow in self.active_flows.items():
            if current_time - flow['last_time'] > self.timeout_sec:
                # Flow is completed, extract features
                feat_dict = self._extract_features(flow)
                self.ready_flows.append((flow['src_ip'], flow['dst_ip'], feat_dict))
                keys_to_delete.append(key)
                
        for key in keys_to_delete:
            del self.active_flows[key]

    def _extract_features(self, flow):
        # Basic mapping to CIC-IDS2018 properties. A full mapping requires deep packet inspection.
        # This acts as an approximation for the live capture module.
        duration = max(flow['last_time'] - flow['start_time'], 0.001)
        
        features = {
            'dst_port': flow['dst_port'],
            'protocol': flow['protocol'],
            'flow_duration': duration * 1e6, # microsec
            'tot_fwd_pkts': flow['fwd_pkts'],
            'tot_bwd_pkts': flow['bwd_pkts'],
            'totlen_fwd_pkts': flow['fwd_bytes'],
            'totlen_bwd_pkts': flow['bwd_bytes'],
            'flow_byts/s': (flow['fwd_bytes'] + flow['bwd_bytes']) / duration,
            'flow_pkts/s': (flow['fwd_pkts'] + flow['bwd_pkts']) / duration,
        }
        return features

    def start(self):
        """Starts sniffing in a background thread."""
        self._stop_event.clear()
        logging.info(f"Starting Scapy sniffing on interface: {self.interface or 'ALL'}")
        
        def run_sniff():
            sniff(
                iface=self.interface, 
                prn=self._packet_callback, 
                store=False, 
                stop_filter=lambda x: self._stop_event.is_set()
            )
            
        self._capture_thread = threading.Thread(target=run_sniff, daemon=True)
        self._capture_thread.start()

    def stop(self):
        """Stops the sniffing thread."""
        self._stop_event.set()
        if self._capture_thread:
            self._capture_thread.join()
        logging.info("Stopped live capture.")

    def get_new_flows_df(self):
        """
        Retrieves finished flows, applies scaler, and filters to selected features.
        Returns empty DataFrame if no completed flows.
        """
        self._flush_old_flows(time.time())
        
        if not self.ready_flows:
            return pd.DataFrame()
            
        raw_rows = []
        metadata = []
        for src, dst, features in self.ready_flows:
            raw_rows.append(features)
            metadata.append({'Src IP': src, 'Dst IP': dst})
            
        self.ready_flows.clear()
        
        df = pd.DataFrame(raw_rows)
        meta_df = pd.DataFrame(metadata)
        
        if self.scaler and self.selected_features:
            scaler_cols = list(self.scaler.feature_names_in_)
            # Pad missing columns with 0.0
            full_df = df.reindex(columns=scaler_cols, fill_value=0.0)
            full_df = full_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
            
            scaled_matrix = self.scaler.transform(full_df)
            scaled_full_df = pd.DataFrame(scaled_matrix, columns=scaler_cols)
            
            final_df = scaled_full_df[self.selected_features]
            return meta_df, final_df
        
        return meta_df, df

if __name__ == "__main__":
    # Test script standalone execution
    logging.basicConfig(level=logging.INFO)
    capture = LiveFlowCapture()
    capture.start()
    try:
        for _ in range(5):
            time.sleep(2)
            meta, flows = capture.get_new_flows_df()
            if not flows.empty:
                print(f"Intercepted {len(flows)} flows!")
    except KeyboardInterrupt:
        pass
    finally:
        capture.stop()
