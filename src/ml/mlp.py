"""PyTorch 表格深度模型：类别嵌入 + 全连接网络（深度基线）。

与树模型形成互补：树模型擅长轴平行切分与高阶交互，MLP 通过嵌入层学习
类别特征的连续表示（如 discharge_disposition、diag_1_chapter 的相似性），
是"深度表格学习"的代表做法。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from . import metrics as M


class _Net(nn.Module):
    def __init__(self, n_num: int, cardinalities: list[int], emb_cap: int = 16,
                 hidden: tuple[int, ...] = (256, 128), dropout: float = 0.3):
        super().__init__()
        self.embs = nn.ModuleList()
        emb_total = 0
        for c in cardinalities:
            d = int(min(emb_cap, max(2, round(1.6 * c ** 0.56))))
            self.embs.append(nn.Embedding(c, d))
            emb_total += d
        self.emb_drop = nn.Dropout(0.05)
        in_dim = n_num + emb_total
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, 1)]
        self.mlp = nn.Sequential(*layers)
        self.n_num = n_num

    def forward(self, xn, xc):
        parts = [xn]
        for i, emb in enumerate(self.embs):
            parts.append(self.emb_drop(emb(xc[:, i])))
        x = torch.cat(parts, dim=1)
        return self.mlp(x).squeeze(-1)


class TabularMLPClassifier:
    """类别嵌入 + MLP 的二分类器（BCE + 早停）。"""

    def __init__(self, hidden: tuple[int, ...] = (256, 128), dropout: float = 0.3,
                 lr: float = 1e-3, weight_decay: float = 1e-4, batch_size: int = 1024,
                 max_epochs: int = 25, patience: int = 4, class_weight: str | None = "balanced",
                 emb_cap: int = 16, device: str | None = None, random_state: int = 0,
                 verbose: bool = False):
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.class_weight = class_weight
        self.emb_cap = emb_cap
        self.random_state = random_state
        self.verbose = verbose
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

    # ------------------------------------------------------------------ #
    def fit(self, X_num, X_cat, y, X_num_val=None, X_cat_val=None, y_val=None,
            cardinalities: list[int] | None = None):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        self.cardinalities_ = (list(cardinalities) if cardinalities is not None
                               else [int(X_cat[:, i].max()) + 1 for i in range(X_cat.shape[1])])
        n_num = X_num.shape[1]
        self.net_ = _Net(n_num, self.cardinalities_, self.emb_cap, self.hidden,
                         self.dropout).to(self.device)

        xn = torch.tensor(np.asarray(X_num, dtype=np.float32), device=self.device)
        xc = torch.tensor(np.asarray(X_cat, dtype=np.int64), device=self.device)
        yt = torch.tensor(np.asarray(y, dtype=np.float32), device=self.device)

        if y_val is None:
            # 内部切 10% 做早停（分层）
            rng = np.random.default_rng(self.random_state)
            pos = np.flatnonzero(y == 1)
            neg = np.flatnonzero(y == 0)
            rng.shuffle(pos)
            rng.shuffle(neg)
            n_pv, n_nv = int(0.1 * pos.size), int(0.1 * neg.size)
            val_idx = np.concatenate([pos[:n_pv], neg[:n_nv]])
            tr_mask = np.ones(len(y), dtype=bool)
            tr_mask[val_idx] = False
            xn_val, xc_val, yv = xn[val_idx], xc[val_idx], yt[val_idx]
            xn, xc, yt = xn[tr_mask], xc[tr_mask], yt[tr_mask]
        else:
            xn_val = torch.tensor(np.asarray(X_num_val, dtype=np.float32), device=self.device)
            xc_val = torch.tensor(np.asarray(X_cat_val, dtype=np.int64), device=self.device)
            yv = torch.tensor(np.asarray(y_val, dtype=np.float32), device=self.device)

        pos_w = 1.0
        if self.class_weight == "balanced":
            n_pos = float(np.asarray(y).sum())
            n_neg = float(len(y) - n_pos)
            pos_w = n_neg / max(n_pos, 1.0)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_w, device=self.device))
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr,
                                weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.max_epochs)

        n = xn.shape[0]
        best_auc, best_state, bad = -np.inf, None, 0
        self.history_ = []
        for ep in range(self.max_epochs):
            self.net_.train()
            perm = torch.randperm(n, device=self.device)
            tot = 0.0
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                if idx.numel() < 8:
                    continue
                opt.zero_grad()
                logits = self.net_(xn[idx], xc[idx])
                loss = loss_fn(logits, yt[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net_.parameters(), 5.0)
                opt.step()
                tot += float(loss.detach()) * idx.numel()
            sched.step()
            self.net_.eval()
            with torch.no_grad():
                pv = torch.sigmoid(self.net_(xn_val, xc_val)).cpu().numpy()
            auc = M.auroc(yv.cpu().numpy(), pv)
            self.history_.append({"epoch": ep + 1, "train_loss": tot / n, "val_auroc": auc})
            if self.verbose:
                print(f"    [MLP] epoch {ep + 1}: train_loss={tot / n:.5f} val_auroc={auc:.5f}")
            if auc > best_auc + 1e-5:
                best_auc, bad = auc, 0
                best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        self.best_val_auroc_ = float(best_auc)
        return self

    # ------------------------------------------------------------------ #
    def predict_proba(self, X_num, X_cat):
        self.net_.eval()
        xn = torch.tensor(np.asarray(X_num, dtype=np.float32), device=self.device)
        xc = torch.tensor(np.asarray(X_cat, dtype=np.int64), device=self.device)
        out = []
        with torch.no_grad():
            for start in range(0, xn.shape[0], 8192):
                z = self.net_(xn[start:start + 8192], xc[start:start + 8192])
                out.append(torch.sigmoid(z).cpu().numpy())
        p = np.concatenate(out)
        return np.column_stack([1 - p, p])
