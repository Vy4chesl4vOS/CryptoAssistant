import logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler


class AttentionLayer(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1)

    def forward(self, lstm_out):
        weights = torch.softmax(self.attn(lstm_out), dim=1)
        return (lstm_out * weights).sum(dim=1)


class CryptoLSTM(nn.Module):
    def __init__(self, n_features, hidden_size=128, num_layers=2,
                 n_classes=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.attention = AttentionLayer(hidden_size * 2)
        self.norm      = nn.LayerNorm(hidden_size * 2)
        self.head      = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        out, _  = self.lstm(x)           # (batch, seq_len, hidden*2)
        ctx     = self.attention(out)     # (batch, hidden*2)
        return self.head(self.norm(ctx))  # (batch, n_classes)


class LSTMPredictor:
    def __init__(self, lookback=60, hidden_size=128, num_layers=2,
                 dropout=0.3, epochs=30, batch_size=64, lr=1e-3):
        self.lookback    = lookback
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.dropout     = dropout
        self.epochs      = epochs
        self.batch_size  = batch_size
        self.lr          = lr
        self.device      = "cuda" if torch.cuda.is_available() else "cpu"
        self.scaler      = StandardScaler()
        self.model       = None
        self.n_features  = None
        self.classes_    = np.array([0, 1, 2])

    def fit(self, X, y):
        self.n_features = X.shape[1]
        X_sc = self.scaler.fit_transform(X)
        Xs, ys = self._make_sequences(X_sc, y)

        if len(Xs) == 0:
           # log.warning("Недостаточно данных для построения последовательностей.")
            return self

        # Веса классов для несбалансированных данных
        counts  = np.bincount(ys, minlength=3).astype(float)
        weights = torch.tensor(1.0 / (counts + 1e-6), dtype=torch.float32).to(self.device)

        self.model = CryptoLSTM(
            n_features  = self.n_features,
            hidden_size = self.hidden_size,
            num_layers  = self.num_layers,
            dropout     = self.dropout,
        ).to(self.device)

        optimizer  = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)
        loss_fn    = nn.CrossEntropyLoss(weight=weights)

        loader = DataLoader(
            TensorDataset(
                torch.tensor(Xs, dtype=torch.float32),
                torch.tensor(ys, dtype=torch.long),
            ),
            batch_size=self.batch_size,
            shuffle=True,
        )

        best_loss  = float("inf")
        best_state = None

        self.model.train()
        for epoch in range(self.epochs):
            total = 0.0
            for Xb, yb in loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                loss = loss_fn(self.model(Xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                total += loss.item()

            scheduler.step()
            avg = total / len(loader)

            if avg < best_loss:
                best_loss  = avg
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}

            #if (epoch + 1) % 10 == 0:
               # log.info(f"Epoch {epoch+1}/{self.epochs} — loss: {avg:.4f}")

        if best_state:
            self.model.load_state_dict(best_state)

        return self

    def _make_sequences(self, X, y):
        Xs, ys = [], []
        for i in range(self.lookback, len(X)):
            Xs.append(X[i - self.lookback:i])
            ys.append(y[i])
        return np.array(Xs), np.array(ys)
    
    def predict_proba_live(self, X):
        if self.model is None:
            return np.ones((1, 3)) / 3

        X_sc = self.scaler.transform(X)

        if len(X_sc) >= self.lookback:
            seq = X_sc[-self.lookback:]
        else:
            pad = np.zeros((self.lookback - len(X_sc), X_sc.shape[1]))
            seq = np.vstack([pad, X_sc])

        self.model.eval()
        with torch.no_grad():
            t     = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(self.device)
            probs = torch.softmax(self.model(t), dim=-1).cpu().numpy()

        return probs  # (1, 3)


    def predict_proba(self, X):
        if self.model is None:
            return np.ones((len(X), 3)) / 3

        X_sc = self.scaler.transform(X)
        probs = []

        self.model.eval()
        with torch.no_grad():
            for i in range(self.lookback, len(X_sc)):
                seq = X_sc[i - self.lookback : i]
                t   = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(self.device)
                out = torch.softmax(self.model(t), dim=-1).cpu().numpy()
                probs.append(out[0])

        # Первые lookback строк — заполняем равномерно
        padding = np.ones((self.lookback, 3)) / 3
        return np.vstack([padding, np.array(probs)])  # (len(X), 3)


    def predict(self, X):
        """Для оценки — массив предсказаний длиной len(X)"""
        proba = self.predict_proba(X)
        preds = np.argmax(proba, axis=1)

        # Помечаем padding как -1
        preds[:self.lookback] = -1
        return preds