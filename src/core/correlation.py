import json
import time
from collections import defaultdict
import datetime
import yaml

with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

# Time window for correlation in seconds
CORRELATION_WINDOW = config['thresholds'].get('window_minutes', 5) * 60
ALERT_CONFIDENCE = config['thresholds'].get('alert_confidence', 0.85)
CORRELATION_COUNT = config['thresholds'].get('correlation_count', 3)

class AlertCorrelator:
    def __init__(self):
        # Maps IP to list of recent alerts
        self.ip_history = defaultdict(list)
        self.blocked_ips = set()
    
    def process_prediction(self, src_ip, dst_ip, attack_type, confidence, timestamp=None):
        if timestamp is None:
            timestamp = time.time()
            
        # Ignore benign traffic
        if attack_type.lower() == 'benign':
            return None
            
        print(f"[ALERT] Malicious activity detected from {src_ip} -> {dst_ip} | Type: {attack_type} | Conf: {confidence:.2f}")
        
        # Clean up old alerts for this IP
        self.ip_history[src_ip] = [
            a for a in self.ip_history[src_ip]
            if timestamp - a['timestamp'] <= CORRELATION_WINDOW
        ]
        
        # Add new alert
        new_alert = {
            'timestamp': timestamp,
            'dst_ip': dst_ip,
            'attack_type': attack_type,
            'confidence': confidence
        }
        self.ip_history[src_ip].append(new_alert)
        
        return self._evaluate_risk(src_ip)
        
    def _evaluate_risk(self, src_ip):
        alerts = self.ip_history[src_ip]
        
        if src_ip in self.blocked_ips:
            return None # Already actioned
            
        # Escalation criteria: >`CORRELATION_COUNT` attacks in window OR 1 high confidence attack
        high_conf_alerts = [a for a in alerts if a['confidence'] >= ALERT_CONFIDENCE]
        
        should_block = False
        reason = ""
        
        if len(high_conf_alerts) >= 1:
            should_block = True
            reason = f"High confidence ({high_conf_alerts[0]['confidence']:.2f}) {high_conf_alerts[0]['attack_type']} attack."
        elif len(alerts) >= CORRELATION_COUNT:
            should_block = True
            reason = f"Frequent low/medium confidence attacks ({len(alerts)} in {CORRELATION_WINDOW}s)."
            
        if should_block:
            self.blocked_ips.add(src_ip)
            return self._trigger_response(src_ip, reason, alerts)
            
        return None

    def _trigger_response(self, src_ip, reason, context_alerts):
        # Generate JSON alert summary
        alert_payload = {
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
            "source_ip": src_ip,
            "action": "BLOCK",
            "reason": reason,
            "context_events": len(context_alerts),
            "top_attack_type": context_alerts[-1]['attack_type']
        }
        
        print("\n" + "="*50)
        print(f"🚨 ACTIVE RESPONSE TRIGGERED 🚨")
        print(f"Targeting Malicious IP: {src_ip}")
        print(f"Reason: {reason}")
        print("Executing Local Firewall Rule (Simulated)...")
        print(f"  > iptables -A INPUT -s {src_ip} -j DROP")
        print("Generating JSON Alert for SIEM/SOAR:")
        print(json.dumps(alert_payload, indent=2))
        print("="*50 + "\n")
        
        return alert_payload

# Simple local test
if __name__ == "__main__":
    correlator = AlertCorrelator()
    # Simulate some traffic
    print("Testing Correlation Engine...")
    correlator.process_prediction("192.168.1.100", "10.0.0.5", "Benign", 0.99)
    correlator.process_prediction("192.168.1.105", "10.0.0.5", "PortScan", 0.60)
    correlator.process_prediction("192.168.1.105", "10.0.0.5", "PortScan", 0.65)
    correlator.process_prediction("192.168.1.102", "10.0.0.5", "DDoS", 0.95) # Should block immediately
    correlator.process_prediction("192.168.1.105", "10.0.0.5", "PortScan", 0.70) # Should block after 3rd
