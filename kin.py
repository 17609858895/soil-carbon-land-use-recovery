# -*- coding: utf-8 -*-
"""Tempo-magnitude structured learner for the SOC response to land-use change.

    lnRR(t | x) = A(x) * F(t | x),      F(t | x) = 1 - exp(-(k(x) * t) ** beta(x))

A(x): asymptotic (new-equilibrium) log response ratio  -> "how much"
F   : Weibull-type completion function (k = rate, beta = shape) -> "how fast"
Hard constraints by construction: lnRR(0) = 0, F monotone in t, F -> 1 as t -> inf, k in [kmin, kmax].

mode: "free"  - plain MLP with t as an input (no structure; capacity-matched ablation)
      "exp"   - beta fixed to 1 (first-order carbon response function with learned A(x), k(x))
      "weib"  - beta learned (distributed-rate kinetics)
      "kluc"  - beta = 1 and k depends on the transition only, A(x) learned (classical-CRF-like tempo)
      "trans" - "weib" plus a transient pulse B(x) * (k2 t) * exp(1 - k2 t), zero at t = 0 and t = inf
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import PowerTransformer

import os as _os
torch.set_num_threads(int(_os.environ.get("TM_THREADS", "2")))


class _Net(nn.Module):
    def __init__(self, p, n_luc, mode, hidden=(128, 64), drop=0.1, kmin=1 / 400, kmax=1.0):
        super().__init__()
        self.mode, self.kmin, self.kmax = mode, kmin, kmax
        pin = p + (1 if mode == "free" else 0)
        layers, h0 = [], pin
        for h in hidden:
            layers += [nn.Linear(h0, h), nn.SiLU(), nn.Dropout(drop)]
            h0 = h
        self.trunk = nn.Sequential(*layers)
        nout = {"free": 1, "exp": 2, "weib": 3, "kluc": 1, "trans": 5}[mode]
        self.head = nn.Linear(h0, nout)
        if mode == "kluc":
            self.kl = nn.Parameter(torch.zeros(n_luc))

    def rate(self, z):
        lo, hi = np.log(self.kmin), np.log(self.kmax)
        return torch.exp(lo + (hi - lo) * torch.sigmoid(z))

    def forward(self, x, t, luc=None, parts=False):
        if self.mode == "free":
            o = self.head(self.trunk(torch.cat([x, torch.log1p(t)[:, None] - 3.0], 1)))[:, 0]
            return (o, None, None, None) if parts else o
        o = self.head(self.trunk(x))
        A = o[:, 0]
        if self.mode == "kluc":
            k = self.rate(self.kl[luc] - 1.0)
            beta = torch.ones_like(k)
        else:
            k = self.rate(o[:, 1] - 1.0)
            if self.mode in ("weib", "trans"):
                beta = 0.4 + 1.6 * torch.sigmoid(o[:, 2] + 0.5)
            else:
                beta = torch.ones_like(k)
        F = 1 - torch.exp(-torch.pow(k * t + 1e-8, beta))
        mu = A * F
        if self.mode == "trans":
            k2 = self.rate(o[:, 4] + 1.0)
            mu = mu + 0.5 * torch.tanh(o[:, 3]) * (k2 * t) * torch.exp(1 - k2 * t)
        return (mu, A, k, beta) if parts else mu


class KinNet:
    def __init__(self, mode="weib", n_ens=5, epochs=300, lr=3e-3, wd=1e-4, batch=256, patience=30,
                 huber=0.5, seed=0, verbose=False, hidden=(128, 64), drop=0.1):
        self.mode, self.n_ens, self.epochs, self.lr, self.wd = mode, n_ens, epochs, lr, wd
        self.hidden, self.drop = tuple(hidden), drop
        self.batch, self.patience, self.huber, self.seed, self.verbose = batch, patience, huber, seed, verbose

    def _prep(self, X, fit=False):
        if fit:
            self.imp = SimpleImputer(strategy="median").fit(X)
            self.pt = PowerTransformer().fit(self.imp.transform(X))
        return torch.tensor(self.pt.transform(self.imp.transform(X)), dtype=torch.float32)

    def fit(self, X, t, y, groups, luc=None, sample_weight=None):
        Xt = self._prep(X, fit=True)
        t = torch.tensor(np.asarray(t), dtype=torch.float32)
        y = torch.tensor(np.asarray(y), dtype=torch.float32)
        w = torch.ones_like(y) if sample_weight is None else torch.tensor(np.asarray(sample_weight), dtype=torch.float32)
        luc_t = torch.tensor(np.asarray(luc), dtype=torch.long) if luc is not None else torch.zeros(len(y), dtype=torch.long)
        self.n_luc = int(luc_t.max()) + 1
        self.nets = []
        g = np.asarray(groups)
        ug = np.unique(g)
        lossf = nn.HuberLoss(delta=self.huber, reduction="none")
        for e in range(self.n_ens):
            rng = np.random.RandomState(self.seed * 100 + e)
            torch.manual_seed(self.seed * 100 + e)
            va_g = rng.choice(ug, max(1, int(0.12 * len(ug))), replace=False)   # inner validation = held-out studies
            va = np.isin(g, va_g)
            tr, va = np.where(~va)[0], np.where(va)[0]
            net = _Net(Xt.shape[1], self.n_luc, self.mode, hidden=self.hidden, drop=self.drop)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
            best, bad, state = 1e9, 0, None
            for ep in range(self.epochs):
                net.train()
                perm = rng.permutation(tr)
                for i in range(0, len(perm), self.batch):
                    b = perm[i:i + self.batch]
                    opt.zero_grad()
                    loss = (lossf(net(Xt[b], t[b], luc_t[b]), y[b]) * w[b]).mean()
                    loss.backward()
                    opt.step()
                sched.step()
                net.eval()
                with torch.no_grad():
                    v = (lossf(net(Xt[va], t[va], luc_t[va]), y[va]) * w[va]).mean().item()
                if v < best - 1e-5:
                    best, bad = v, 0
                    state = {k_: w_.clone() for k_, w_ in net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
            net.load_state_dict(state)
            net.eval()
            self.nets.append(net)
            if self.verbose:
                print("  ens", e, "epochs", ep + 1, "val", round(best, 4))
        return self

    def predict(self, X, t, luc=None, parts=False):
        Xt = self._prep(X)
        t = torch.tensor(np.asarray(t), dtype=torch.float32)
        luc_t = torch.tensor(np.asarray(luc), dtype=torch.long) if luc is not None else torch.zeros(len(t), dtype=torch.long)
        outs = []
        with torch.no_grad():
            for net in self.nets:
                o = net(Xt, t, luc_t, parts=True)
                outs.append([None if v is None else v.numpy() for v in o])
        mu = np.mean([o[0] for o in outs], 0)
        if not parts or self.mode == "free":
            return mu
        A = np.mean([o[1] for o in outs], 0)
        k = np.exp(np.mean([np.log(o[2]) for o in outs], 0))
        beta = np.mean([o[3] for o in outs], 0)
        return mu, A, k, beta, np.std([o[0] for o in outs], 0)
