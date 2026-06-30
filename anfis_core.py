"""
==============================================================================
 ANFIS (Adaptive Neuro-Fuzzy Inference System) - dari nol dengan numpy
==============================================================================
Arsitektur 5 layer standar ANFIS (Jang, 1993), Sugeno orde-1:

  Layer 1 (Fuzzifikasi)   : tiap input x_j dipetakan ke n_mf membership
                             function Gaussian -> mu_{j,k}(x_j)
  Layer 2 (Rule / firing)  : w_r = produk mu di semua input untuk rule r
                             (setiap rule = satu kombinasi MF dari semua input)
  Layer 3 (Normalisasi)    : wn_r = w_r / sum(w)
  Layer 4 (Konsekuensi)    : f_r(x) = p_r0 + p_r1.x1 + ... + p_rd.xd
  Layer 5 (Output)         : y_hat = sum_r ( wn_r * f_r(x) )

Pembelajaran HYBRID (ciri khas ANFIS, beda dari Sugeno-cluster biasa):
  - Forward pass : parameter KONSEKUENSI (p) dicari analitik dengan
                    Least Squares Estimation (LSE) -> selalu optimal
                    untuk premise yang sedang berlaku.
  - Backward pass: parameter PREMISE (center & sigma tiap MF Gaussian)
                    diperbarui dengan Gradient Descent berdasarkan
                    error output (analytic backpropagation, bukan numerik).

Ini adalah pembeda utama ANFIS dibanding Sugeno-FIS hasil clustering:
ANFIS "belajar" bentuk fuzzy set-nya sendiri lewat training,
sedangkan FIS-cluster fuzzy set-nya ditentukan sekali dari hasil clustering.
==============================================================================
"""

import itertools
import numpy as np


class ANFIS:
    def __init__(self, n_mf=2, n_epochs=60, lr=0.01, random_state=42):
        """
        n_mf       : jumlah membership function per input (umumnya 2 atau 3).
                     Jumlah rule = n_mf ** n_input  (5 input, n_mf=2 -> 32 rule)
        n_epochs   : jumlah iterasi hybrid learning
        lr         : learning rate untuk gradient descent parameter premise
        """
        self.n_mf = n_mf
        self.n_epochs = n_epochs
        self.lr = lr
        self.random_state = random_state

        self.c = None          # center MF, shape (d, n_mf)
        self.s = None          # sigma MF,  shape (d, n_mf)
        self.p = None          # parameter konsekuensi, shape (n_rules, d+1)
        self.rule_combos = None  # list kombinasi index MF tiap rule
        self.d = None
        self.loss_history_ = []

    # -------------------------------------------------------------- init
    def _init_premise(self, X):
        """Inisialisasi center & sigma MF berbasis kuantil data (bukan acak)."""
        d = X.shape[1]
        c = np.zeros((d, self.n_mf))
        s = np.zeros((d, self.n_mf))
        qs = np.linspace(10, 90, self.n_mf)  # titik kuantil utk tiap MF
        for j in range(d):
            centers = np.percentile(X[:, j], qs)
            c[j] = centers
            spread = (X[:, j].max() - X[:, j].min()) / (self.n_mf * 1.5)
            s[j] = max(spread, 1e-3)
        return c, s

    # ---------------------------------------------------------- layer 1
    def _membership(self, X):
        """
        Hitung mu_{j,k}(x_j) untuk semua sampel.
        Return shape (n_samples, d, n_mf)
        """
        n, d = X.shape
        mu = np.zeros((n, d, self.n_mf))
        for j in range(d):
            for k in range(self.n_mf):
                diff = (X[:, j] - self.c[j, k]) / self.s[j, k]
                mu[:, j, k] = np.exp(-0.5 * diff ** 2)
        return mu

    # ----------------------------------------------------- layer 2 & 3
    def _firing_strength(self, mu):
        """
        w_r untuk setiap rule (kombinasi index MF tiap input).
        Return W shape (n_samples, n_rules)
        """
        n = mu.shape[0]
        R = len(self.rule_combos)
        W = np.ones((n, R))
        for r, combo in enumerate(self.rule_combos):
            for j, k in enumerate(combo):
                W[:, r] *= mu[:, j, k]
        return W

    # ------------------------------------------------------ forward all
    def _forward(self, X):
        mu = self._membership(X)
        W = self._firing_strength(mu)                # (n, R)
        S = W.sum(axis=1)
        S[S == 0] = 1e-9
        wn = W / S[:, None]                           # (n, R) normalized
        Xb = np.hstack([np.ones((X.shape[0], 1)), X])  # (n, d+1)
        return mu, W, S, wn, Xb

    def _consequent_output(self, Xb):
        """f_r(x) untuk semua rule -> shape (n, R)"""
        return Xb @ self.p.T  # p: (R, d+1) -> hasil (n, R)

    # ----------------------------------------------------- LSE (layer4)
    def _solve_consequent_lse(self, Xb, wn, y):
        n, d1 = Xb.shape
        R = wn.shape[1]
        blocks = [Xb * wn[:, [r]] for r in range(R)]
        A = np.hstack(blocks)                # (n, R*d1)
        theta_flat, *_ = np.linalg.lstsq(A, y, rcond=None)
        self.p = theta_flat.reshape(R, d1)

    # ------------------------------------------------ gradient premise
    def _update_premise(self, X, mu, W, S, wn, Xb, y):
        """Gradient descent untuk center (c) & sigma (s) tiap MF Gaussian."""
        F = self._consequent_output(Xb)              # (n, R)
        yhat = np.sum(wn * F, axis=1)                 # (n,)
        e = yhat - y                                  # error, shape (n,)

        # dE/dw_r = e_i * (f_r(x_i) - yhat_i) / S_i   (lihat derivasi di docstring modul)
        dE_dw = e[:, None] * (F - yhat[:, None]) / S[:, None]   # (n, R)

        d, n_mf = self.d, self.n_mf
        grad_c = np.zeros_like(self.c)
        grad_s = np.zeros_like(self.s)

        for j in range(d):
            xj = X[:, j]
            for k in range(n_mf):
                # kumpulkan semua rule index r yang memakai MF (j,k)
                rule_idx = [r for r, combo in enumerate(self.rule_combos) if combo[j] == k]
                if not rule_idx:
                    continue
                w_sub = W[:, rule_idx]                       # (n, |rule_idx|)
                dEdw_sub = dE_dw[:, rule_idx]                # (n, |rule_idx|)
                diff = xj - self.c[j, k]
                common = np.sum(dEdw_sub * w_sub, axis=1)    # (n,)
                grad_c[j, k] = np.sum(common * diff / (self.s[j, k] ** 2))
                grad_s[j, k] = np.sum(common * (diff ** 2) / (self.s[j, k] ** 3))

        n_samples = X.shape[0]
        self.c -= self.lr * grad_c / n_samples
        self.s -= self.lr * grad_s / n_samples
        self.s = np.clip(self.s, 1e-3, None)

        mse = np.mean(e ** 2)
        return mse

    # ------------------------------------------------------------- fit
    def fit(self, X, y, verbose=True):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.d = X.shape[1]
        self.c, self.s = self._init_premise(X)
        self.rule_combos = list(itertools.product(range(self.n_mf), repeat=self.d))

        self.loss_history_ = []
        for epoch in range(self.n_epochs):
            mu, W, S, wn, Xb = self._forward(X)
            # 1) forward pass: solve consequent params secara analitik (LSE)
            self._solve_consequent_lse(Xb, wn, y)
            # 2) backward pass: update premise params (gradient descent)
            mu, W, S, wn, Xb = self._forward(X)  # firing strength tdk berubah (premise belum di-update)
            mse = self._update_premise(X, mu, W, S, wn, Xb, y)
            self.loss_history_.append(mse)
            if verbose and (epoch % max(1, self.n_epochs // 10) == 0 or epoch == self.n_epochs - 1):
                print(f"  [ANFIS] epoch {epoch+1:3d}/{self.n_epochs}  MSE={mse:.4f}  RMSE={np.sqrt(mse):.4f}")
        return self

    # --------------------------------------------------------- predict
    def predict(self, X_new):
        X_new = np.asarray(X_new, dtype=float)
        single = False
        if X_new.ndim == 1:
            X_new = X_new.reshape(1, -1)
            single = True
        mu, W, S, wn, Xb = self._forward(X_new)
        F = self._consequent_output(Xb)
        yhat = np.sum(wn * F, axis=1)
        return yhat[0] if single else yhat

    @property
    def n_rules(self):
        return len(self.rule_combos) if self.rule_combos else self.n_mf ** (self.d or 1)
