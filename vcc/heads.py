"""Classification heads trained on frozen features.

  mlp    -> Linear(D, 256) -> ReLU -> Dropout(0.1) -> Linear(256, K), class-weighted cross-entropy,
            AdamW; the per-camera head of the paper
  logreg -> logistic regression (linear probe)

Both standardize the features with training statistics and return probabilities aligned with
`classes`. Hyperparameters are fixed and identical for every backbone.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class MLPClassifier(nn.Module):
    def __init__(self, in_dim=768, hidden_dim=256, n_classes=2, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def balanced_weights(y_idx: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(y_idx, minlength=n_classes).astype(np.float64)
    w = np.where(counts > 0, len(y_idx) / (n_classes * np.maximum(counts, 1)), 0.0)
    return w.astype(np.float32)


def train_mlp(X_tr, y_tr, classes, seed=42, epochs=60, batch_size=128,
              lr=1e-3, weight_decay=1e-4, hidden_dim=256, dropout=0.1):
    """Trains the MLP head; returns (model in eval mode, scaler)."""
    scaler = StandardScaler().fit(X_tr)
    Xtr = torch.from_numpy(scaler.transform(X_tr).astype(np.float32))
    cls_idx = {c: i for i, c in enumerate(classes)}
    ytr = torch.from_numpy(np.array([cls_idx[c] for c in y_tr], dtype=np.int64))

    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = MLPClassifier(in_dim=Xtr.shape[1], hidden_dim=hidden_dim,
                          n_classes=len(classes), dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss(weight=torch.from_numpy(balanced_weights(ytr.numpy(), len(classes))))

    model.train()
    n = len(Xtr)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad()
            loss_fn(model(Xtr[b]), ytr[b]).backward()
            opt.step()
    model.eval()
    return model, scaler


def fit_predict_mlp(X_tr, y_tr, X_te, classes, seed=42, **kwargs):
    model, scaler = train_mlp(X_tr, y_tr, classes, seed=seed, **kwargs)
    Xte = torch.from_numpy(scaler.transform(X_te).astype(np.float32))
    with torch.no_grad():
        return torch.softmax(model(Xte), dim=1).numpy()


def fit_predict_logreg(X_tr, y_tr, X_te, classes, seed=42, C=1.0):
    scaler = StandardScaler().fit(X_tr)
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=seed)
    clf.fit(scaler.transform(X_tr), y_tr)
    proba_fit = clf.predict_proba(scaler.transform(X_te))
    # a class absent from the training fold keeps probability 0
    proba = np.zeros((len(X_te), len(classes)), dtype=np.float32)
    for j, c in enumerate(clf.classes_):
        proba[:, classes.index(c)] = proba_fit[:, j]
    return proba


HEADS = {"mlp": fit_predict_mlp, "logreg": fit_predict_logreg}
