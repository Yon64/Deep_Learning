import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# ======================
# 1. LOAD + CLEAN DATA
# ======================
data = pd.read_csv("bitcoin.csv")


data = data.tail(20000)


data = data.dropna()
data["Close"] = data["Close"].astype(float)

prices = data["Close"].values.reshape(-1, 1)

if np.max(prices) == np.min(prices):
    raise ValueError("Dataset constant → impossible to train")

# ======================
# 2. NORMALIZATION
# ======================
scaler = MinMaxScaler()
prices = scaler.fit_transform(prices)

# ======================
# 3. CREATE SEQUENCES
# ======================
def create_sequences(data, seq_length=20):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        xs.append(data[i:i+seq_length])
        ys.append(data[i+seq_length])
    return np.array(xs), np.array(ys)

X, y = create_sequences(prices)

# ======================
# 4. TRAIN / TEST SPLIT
# ======================
split = int(0.8 * len(X))

X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

# ======================
# 5. MODEL
# ======================
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 50, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(50, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out)
        out = self.fc(out[:, -1, :])
        return out

model = LSTMModel()

# ======================
# 6. TRAINING SETUP
# ======================
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ======================
# 7. TRAINING LOOP
# ======================
epochs = 20

for epoch in range(epochs):
    model.train()

    pred = model(X_train)
    loss = loss_fn(pred, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item()}")

# ======================
# 8. EVALUATION
# ======================
model.eval()

with torch.no_grad():
    test_pred = model(X_test)
    test_loss = loss_fn(test_pred, y_test)

print(f"\nTest Loss: {test_loss.item()}")