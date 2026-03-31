import os
import torch
import torch.nn as nn
import numpy as np
import yaml
import collections

# Same exact architecture as train_lstm.py allowing state_dict loads
class FlowLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super(FlowLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        h0 = torch.zeros(self.lstm.num_layers, x.size(0), self.lstm.hidden_size).to(x.device)
        c0 = torch.zeros(self.lstm.num_layers, x.size(0), self.lstm.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :]) 
        return out

class AttackPredictor:
    """
    Maintains a rolling sequence of network traffic flows to predict
    the probability of an imminent attack using an LSTM sequence model.
    """
    def __init__(self, model_path: str, input_dim: int, num_classes: int):
        with open("config.yaml", "r") as f:
            config = yaml.safe_load(f)
            
        self.window_size = config['model'].get('lstm_window_size', 10)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model = FlowLSTM(input_dim, 64, 2, num_classes).to(self.device)
        
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.eval()
            self.is_loaded = True
        else:
            self.is_loaded = False
            
        # Fast deque dropping old values
        self.history_queue = collections.deque(maxlen=self.window_size)
        
    def add_flow(self, flow_features: np.ndarray):
        """Append a processed flow array (shape: 1, F) into history."""
        self.history_queue.append(flow_features.flatten())
        
    def predict_imminent_attack(self) -> dict:
        """
        Runs the LSTM sequence on the past `window_size` flows to predict 
        the target class of the *upcoming* future flow. Returns a confidence % and class idx.
        """
        if not self.is_loaded or len(self.history_queue) < self.window_size:
            return {"risk": "Insufficient Data", "probability": 0.0, "class_idx": 0}
            
        # Shape: (1, window_size, features)
        seq_array = np.array(self.history_queue)[np.newaxis, :, :] 
        seq_tensor = torch.tensor(seq_array, dtype=torch.float32).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(seq_tensor)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            
        pred_class = np.argmax(probs)
        confidence = probs[pred_class]
        
        risk = "HIGH" if pred_class > 0 and confidence > 0.60 else "LOW"
        risk = "MEDIUM" if pred_class > 0 and 0.40 <= confidence <= 0.60 else risk
        
        return {
            "risk": risk,
            "probability": float(confidence),
            "class_idx": int(pred_class)
        }
