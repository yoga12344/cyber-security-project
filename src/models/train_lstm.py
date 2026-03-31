import os
import yaml
import joblib
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

PROCESSED_DATA = "data/processed/processed_train.parquet"
MODEL_DIR = "models/"
WINDOW_SIZE = config['model'].get('lstm_window_size', 10)

class FlowLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super(FlowLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        h0 = torch.zeros(self.lstm.num_layers, x.size(0), self.lstm.hidden_size).to(x.device)
        c0 = torch.zeros(self.lstm.num_layers, x.size(0), self.lstm.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :]) # Take last time step
        return out

def create_sequences(X, y, window_size):
    """
    Creates sequences from tabular data by sliding window.
    WARNING: In a real environment, sequences must be generated per Source-Dest IP pair over time.
    For this prototype/demo on purely tabular CSV without robust IP sequencing, we simulate
    windows by taking consecutive rows (assuming chronological flow ordering).
    """
    Xs, ys = [], []
    for i in range(len(X) - window_size):
        Xs.append(X.iloc[i:(i + window_size)].values)
        ys.append(y.iloc[i + window_size])
    return np.array(Xs), np.array(ys)

def train_lstm():
    print(f"Loading data from {PROCESSED_DATA} for LSTM sequence model...")
    df = pd.read_parquet(PROCESSED_DATA)
    
    # Subsampling heavily for the demo LSTM to avoid OOM or slow sequences
    df = df.sample(n=min(50000, len(df)), random_state=42).reset_index(drop=True)
    
    X = df.drop(columns=['label'])
    y = df['label']
    num_classes = len(np.unique(y))
    input_dim = X.shape[1]
    
    print(f"Creating sequences with window size {WINDOW_SIZE}...")
    X_seq, y_seq = create_sequences(X, y, WINDOW_SIZE)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X_seq, y_seq, test_size=0.2, random_state=42)
    
    # Convert to PyTorch tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.long)
    
    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=64, shuffle=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FlowLSTM(input_dim=input_dim, hidden_dim=64, num_layers=2, output_dim=num_classes).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 3
    print(f"Training LSTM for {epochs} epochs on {device}...")
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}")
        
    # Save the model
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "lstm_model.pt"))
    print("Saved LSTM Model.")

if __name__ == "__main__":
    train_lstm()
