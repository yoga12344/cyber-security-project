import hashlib
import os
import requests
import logging

class ThreatIntelAPI:
    """
    Threat Intelligence API that deterministically associates IP addresses
    with reputation scores, country origins, and known threat actor feeds
    (e.g., mimicking VirusTotal or checking AbuseIPDB if configured).
    """
    
    def __init__(self):
        self.api_key = os.getenv("ABUSEIPDB_API_KEY", "")
        self.countries = ["Russia", "China", "North Korea", "Iran", "Brazil", "Vietnam", "US", "Germany", "Unknown"]
        self.threat_feeds = [
            "Botnet C2", "Known Scanner", "Malware Drop Point", 
            "Tor Exit Node", "Phishing Infrastructure", "None"
        ]
        
    def _hash_to_index(self, ip: str, array_length: int) -> int:
        """Deterministic mapping from IP string to an array index."""
        hash_val = int(hashlib.md5(ip.encode()).hexdigest(), 16)
        return hash_val % array_length

    def _check_abuseipdb(self, ip: str) -> dict:
        url = 'https://api.abuseipdb.com/api/v2/check'
        querystring = {'ipAddress': ip, 'maxAgeInDays': '90'}
        headers = {'Accept': 'application/json', 'Key': self.api_key}
        
        try:
            response = requests.get(url, headers=headers, params=querystring, timeout=3)
            if response.status_code == 200:
                data = response.json()['data']
                score = data['abuseConfidenceScore']
                return {
                    "ip": ip,
                    "reputation": "Malicious" if score > 80 else "Suspicious" if score > 20 else "Clean",
                    "risk_score": score,
                    "country": data.get('countryCode', 'Unknown'),
                    "threat_feed": "AbuseIPDB Verified" if score > 50 else "None"
                }
        except Exception as e:
            logging.warning(f"AbuseIPDB API error: {e}")
        return None

    def check_ip_reputation(self, ip: str) -> dict:
        """
        Enriches an alert by querying AbuseIPDB or assigning a deterministic reputation.
        IPs ending in .100 to .105 are intentionally biased slightly worse for the demo.
        """
        # Try AbuseIPDB if configured and it's a public IP
        is_suspicious_subnet = ip.startswith("192.168.") or ip.startswith("10.") or ip.startswith("172.")
        
        if self.api_key and not is_suspicious_subnet:
            result = self._check_abuseipdb(ip)
            if result: return result
        
        # Determine risk score (0-100)
        base_risk = self._hash_to_index(ip + "risk", 101)
        if ip.endswith(".100") or ip.endswith(".101") or ip.endswith(".102"):
            base_risk = max(75, base_risk) # Ensure demo IPs look risky
            
        # Determine Country
        country_idx = self._hash_to_index(ip + "country", len(self.countries))
        country = self.countries[country_idx]
        
        # Determine Feed
        if base_risk > 60:
            feed_idx = self._hash_to_index(ip + "feed", len(self.threat_feeds) - 1)
            feed = self.threat_feeds[feed_idx]
            reputation = "Malicious" if base_risk > 80 else "Suspicious"
        else:
            feed = "None"
            reputation = "Clean"
            
        # Override for internal IPs
        if is_suspicious_subnet and base_risk < 70:
            country = "Internal Network"
            feed = "Lateral Movement Suspect" if base_risk > 50 else "Internal Device"
            
        return {
            "ip": ip,
            "reputation": reputation,
            "risk_score": base_risk,
            "country": country,
            "threat_feed": feed
        }
