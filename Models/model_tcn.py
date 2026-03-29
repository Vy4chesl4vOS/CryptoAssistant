import logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

log = logging.getLogger(__name__)

class CausalConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation=1):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size,
                              padding=self.padding, dilation=dilation)

    def forward(self, x):
        return self.conv(x)[:, :, :-self.padding] if self.padding > 0 else self.conv(x)


class TCNBlock(nn.Module):
    def __init__(self, n_ch, kernel_size, dilation, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(n_ch, n_ch, kernel_size, dilation),
            nn.BatchNorm1d(n_ch),
            nn.GELU(),
            nn.Dropout(dropout),
            CausalConv1d(n_ch, n_ch, kernel_size, dilation),
            nn.BatchNorm1d(n_ch),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(x)


class CryptoTCN(nn.Module):
    def __init__(self, n_features, n_channels=64, kernel_size=3,
                 n_classes=3, dropout=0.2, dilations=None):
        super().__init__()
        dilations = dilations or [1, 2, 4, 8, 16]
        self.proj   = nn.Conv1d(n_features, n_channels, 1)
        self.blocks = nn.ModuleList([
            TCNBlock(n_channels, kernel_size, d, dropout) for d in dilations
        ])
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.clf  = nn.Sequential(
            nn.Linear(n_channels, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        x = self.proj(x.transpose(1, 2))
        for block in self.blocks:
            x = block(x)
        return self.clf(self.pool(x).squeeze(-1))


class TCNPredictor:
    def __init__(self, lookback=60, n_channels=64, kernel_size=3,
                 dropout=0.2, epochs=30, batch_size=64, lr=1e-3):
        self.lookback    = lookback
        self.n_channels  = n_channels
        self.kernel_size = kernel_size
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
            return self

        counts  = np.bincount(ys, minlength=3).astype(float)
        weights = torch.tensor(1.0 / (counts + 1e-6), dtype=torch.float32).to(self.device)

        self.model = CryptoTCN(
            n_features = self.n_features,
            n_channels = self.n_channels,
            kernel_size = self.kernel_size,
            dropout    = self.dropout,
        ).to(self.device)

        opt     = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        loader  = DataLoader(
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
                opt.zero_grad()
                loss = loss_fn(self.model(Xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                total += loss.item()

            avg = total / len(loader)
            if avg < best_loss:
                best_loss  = avg
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}

            if (epoch + 1) % 10 == 0:
                log.info(f"TCN epoch {epoch+1}/{self.epochs} loss={avg:.4f}")

        if best_state:
            self.model.load_state_dict(best_state)

        return self

    def predict_proba_live(self, X):
        """Для живого трейдинга — одно предсказание по последним lookback строкам"""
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
        """Для оценки — предсказание для каждой строки в X"""
        X_sc = self.scaler.transform(X)
        probs = []

        self.model.eval()
        with torch.no_grad():
            for i in range(self.lookback, len(X_sc)):
                seq = X_sc[i - self.lookback:i]
                t   = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(self.device)
                out = torch.softmax(self.model(t), dim=-1).cpu().numpy()
                probs.append(out[0])

        padding = np.ones((self.lookback, 3)) / 3
        return np.vstack([padding, np.array(probs)])  # (len(X), 3)

    def predict(self, X):
        """Для оценки — массив предсказаний длиной len(X)"""
        proba        = self.predict_proba(X)
        preds        = np.argmax(proba, axis=1)
        preds[:self.lookback] = -1
        return preds

    def _make_sequences(self, X, y):
        Xs, ys = [], []
        for i in range(self.lookback, len(X)):
            Xs.append(X[i - self.lookback:i])
            ys.append(y[i])
        return np.array(Xs), np.array(ys)