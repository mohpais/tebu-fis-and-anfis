"""
==============================================================================
 SUGENO FUZZY INFERENCE SYSTEM (FIS) berbasis CLUSTERING - untuk PREDIKSI
 PRODUKTIVITAS TEBU
 (Modul ini dipakai sebagai salah satu pilihan "Metode" di aplikasi desktop;
  bedanya dengan ANFIS: rule & fuzzy set TIDAK di-training, hanya ditentukan
  sekali dari hasil clustering data input.)
==============================================================================
Input  (5 variabel) : Curah Hujan, Jumlah Batang, Tinggi Batang,
                       Diameter Batang, Berat Batang
Output (1 variabel)  : Productivity (ton/ha)

Metodologi:
  1. FUZZIFIKASI     -> tiap variabel input dipetakan ke 3 himpunan fuzzy
                         (Rendah / Sedang / Tinggi) berbasis kuantil data.
  2. RULE GENERATION  -> rule base dibangun otomatis dengan clustering
                         (K-Means, mendekati Fuzzy C-Means) pada ruang
                         5 dimensi input -> setiap cluster = 1 rule.
  3. TRAINING         -> konsekuensi tiap rule berupa fungsi LINEAR
                         (Sugeno orde-1): a0 + a1.F + a2.J + a3.K + a4.L + a5.M
                         Parameter dicari dengan Weighted Least Squares
                         (mirip tahap LSE pada ANFIS).
  4. EVALUASI         -> RMSE, MAPE, R^2 pada data train & test.
  5. predict()        -> fungsi siap pakai untuk data baru.

Cara pakai singkat (lihat juga blok __main__ di bagian paling bawah):
    fis = SugenoFIS(n_rules=8)
    fis.fit(X_train, y_train)
    y_pred = fis.predict(X_baru)   # X_baru: array shape (n, 5)

Author: dibuat untuk riset prediksi produktivitas tebu berbasis FIS.
==============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


# Urutan kolom input WAJIB konsisten di seluruh kode & saat predict()
FEATURE_NAMES = [
    "Curah Hujan",
    "Jumlah Batang",
    "Tinggi Batang",
    "Diameter Batang",
    "Berat Batang",
]
TARGET_NAME = "Productivity (ton/ha)"


# ==============================================================================
# 1. FUZZIFIKASI
# ==============================================================================
class Fuzzifier:
    """
    Membagi setiap variabel input menjadi 3 himpunan fuzzy:
    Rendah, Sedang, Tinggi (triangular membership function),
    dengan titik potong berbasis kuantil 33% dan 66% dari data training.

    Fungsi ini TIDAK dipakai langsung untuk menghitung output (itu tugas
    rule berbasis cluster), tapi disediakan untuk:
      - interpretasi/label linguistik tiap rule,
      - keperluan laporan (menjelaskan "Rendah/Sedang/Tinggi").
    """

    def __init__(self, X, feature_names=FEATURE_NAMES):
        self.feature_names = feature_names
        X = np.asarray(X)
        self.q33 = np.percentile(X, 33, axis=0)
        self.q66 = np.percentile(X, 66, axis=0)
        self.xmin = X.min(axis=0)
        self.xmax = X.max(axis=0)

    def membership(self, x, col_idx):
        """
        Mengembalikan derajat keanggotaan (0..1) untuk Rendah, Sedang, Tinggi
        dari satu nilai x pada kolom ke-col_idx (triangular MF, overlap di
        titik kuantil).
        """
        lo, mid_lo, mid_hi, hi = (
            self.xmin[col_idx],
            self.q33[col_idx],
            self.q66[col_idx],
            self.xmax[col_idx],
        )

        def tri(x, a, b, c):
            # triangular membership: 0 di a & c, 1 di b
            if a == b:
                left = 1.0 if x <= b else 0.0
            else:
                left = (x - a) / (b - a)
            if c == b:
                right = 1.0 if x >= b else 0.0
            else:
                right = (c - x) / (c - b)
            return max(0.0, min(left, right, 1.0))

        rendah = tri(x, lo, lo, mid_lo) if x <= mid_lo else 0.0
        rendah = max(rendah, tri(x, lo - 1e-9, lo, mid_lo))
        sedang = tri(x, lo, mid_lo, hi) if False else tri(x, mid_lo, (mid_lo + mid_hi) / 2, mid_hi)
        tinggi = tri(x, mid_hi, hi, hi + 1e-9)

        # Normalisasi sederhana agar selalu ada nilai yang dominan
        vals = np.array([rendah, sedang, tinggi])
        if vals.sum() == 0:
            # fallback: tentukan berdasarkan posisi relatif
            if x < mid_lo:
                vals = np.array([1.0, 0.0, 0.0])
            elif x > mid_hi:
                vals = np.array([0.0, 0.0, 1.0])
            else:
                vals = np.array([0.0, 1.0, 0.0])
        return vals  # [Rendah, Sedang, Tinggi]

    def label(self, x, col_idx):
        """Label linguistik dominan (untuk laporan / interpretasi rule)."""
        m = self.membership(x, col_idx)
        return ["Rendah", "Sedang", "Tinggi"][int(np.argmax(m))]


# ==============================================================================
# 2 & 3. RULE GENERATION + TRAINING (Sugeno orde-1 via clustering + WLS)
# ==============================================================================
class SugenoFIS:
    """
    Takagi-Sugeno FIS orde-1 dengan rule base yang dibangun otomatis
    memakai clustering (K-Means sebagai pendekatan Fuzzy C-Means).

    Setiap rule i:
        IF (X dekat dengan centroid_i)  -> didekati dgn fungsi keanggotaan Gaussian
        THEN y_i = a0_i + a1_i*x1 + a2_i*x2 + ... + a5_i*x5

    Output akhir = rata-rata terbobot (weighted average) seluruh rule.
    """

    def __init__(self, n_rules=8, random_state=42):
        self.n_rules = n_rules
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.fuzzifier = None
        self.centers_ = None       # centroid cluster (skala asli)
        self.centers_scaled_ = None
        self.sigmas_ = None        # lebar gaussian per rule per dimensi
        self.theta_ = None         # parameter linear tiap rule
        self.feature_names = FEATURE_NAMES

    # ---------- bagian fuzzifikasi (firing strength tiap rule) ----------
    def _gaussian_membership(self, Xs):
        """
        Hitung derajat aktivasi (firing strength) tiap titik data ke
        tiap rule, berupa produk gaussian membership di setiap dimensi.
        Xs: data input yang SUDAH distandardisasi (StandardScaler).
        """
        n = Xs.shape[0]
        w = np.ones((n, self.n_rules))
        for r in range(self.n_rules):
            diff = (Xs - self.centers_scaled_[r]) / self.sigmas_[r]
            memb_per_dim = np.exp(-0.5 * diff ** 2)
            w[:, r] = np.prod(memb_per_dim, axis=1)
        return w

    def _normalized_weights(self, Xs):
        w = self._gaussian_membership(Xs)
        wsum = w.sum(axis=1, keepdims=True)
        wsum[wsum == 0] = 1e-9
        return w / wsum

    # ---------- training ----------
    def fit(self, X, y, min_sigma=0.3):
        """
        X: array-like shape (n_samples, 5)  -> urutan harus sesuai FEATURE_NAMES
        y: array-like shape (n_samples,)    -> Productivity (ton/ha)
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        # --- Fuzzifikasi (untuk pelabelan linguistik rule) ---
        self.fuzzifier = Fuzzifier(X, self.feature_names)

        # --- Rule generation: clustering ruang input ---
        Xs = self.scaler.fit_transform(X)
        km = KMeans(n_clusters=self.n_rules, random_state=self.random_state, n_init=10)
        labels = km.fit_predict(Xs)
        self.centers_scaled_ = km.cluster_centers_
        self.centers_ = self.scaler.inverse_transform(self.centers_scaled_)

        # --- lebar gaussian tiap rule (sigma) dari std anggota cluster ---
        d = Xs.shape[1]
        sigmas = np.ones((self.n_rules, d))
        for r in range(self.n_rules):
            members = Xs[labels == r]
            if len(members) > 3:
                s = members.std(axis=0)
                s[s < min_sigma] = min_sigma
                sigmas[r] = s
            else:
                sigmas[r] = min_sigma
        self.sigmas_ = sigmas

        # --- Training konsekuensi tiap rule (Weighted Least Squares global) ---
        wn = self._normalized_weights(Xs)               # (n, n_rules)
        Xb = np.hstack([np.ones((X.shape[0], 1)), X])     # tambah kolom bias
        blocks = [Xb * wn[:, [r]] for r in range(self.n_rules)]
        A = np.hstack(blocks)                             # (n, n_rules*(d+1))
        theta_flat, *_ = np.linalg.lstsq(A, y, rcond=None)
        self.theta_ = theta_flat.reshape(self.n_rules, d + 1)  # (n_rules, d+1)

        return self

    # ---------- prediksi ----------
    def predict(self, X_new):
        """
        Prediksi Productivity (ton/ha) untuk data baru.
        X_new: array-like shape (n, 5) atau (5,) untuk satu sampel,
               urutan kolom HARUS: Curah Hujan, Jumlah Batang, Tinggi Batang,
                                    Diameter Batang, Berat Batang
        """
        X_new = np.asarray(X_new, dtype=float)
        single = False
        if X_new.ndim == 1:
            X_new = X_new.reshape(1, -1)
            single = True

        Xs = self.scaler.transform(X_new)
        wn = self._normalized_weights(Xs)
        Xb = np.hstack([np.ones((X_new.shape[0], 1)), X_new])

        out = np.zeros(X_new.shape[0])
        for r in range(self.n_rules):
            out += wn[:, r] * (Xb @ self.theta_[r])

        return out[0] if single else out

    # ---------- interpretasi rule (untuk laporan) ----------
    def describe_rules(self, y_train=None, labels_train=None):
        """
        Mengembalikan DataFrame berisi label linguistik tiap rule
        (Rendah/Sedang/Tinggi) berdasarkan posisi centroid-nya,
        plus rata-rata Productivity anggota cluster (jika diberikan).
        """
        rows = []
        for r in range(self.n_rules):
            row = {"Rule": f"R{r + 1}"}
            for j, name in enumerate(self.feature_names):
                row[name] = self.fuzzifier.label(self.centers_[r, j], j)
            if y_train is not None and labels_train is not None:
                mask = labels_train == r
                row["Rata-rata Productivity (cluster)"] = (
                    y_train[mask].mean() if mask.sum() > 0 else np.nan
                )
                row["Jumlah anggota"] = int(mask.sum())
            rows.append(row)
        return pd.DataFrame(rows)


# ==============================================================================
# 4. EVALUASI
# ==============================================================================
def evaluate(y_true, y_pred, name=""):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mae = np.mean(np.abs(y_true - y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    print(f"[{name}] RMSE={rmse:.4f} | MAE={mae:.4f} | MAPE={mape:.2f}% | R2={r2:.4f}")
    return {"rmse": rmse, "mae": mae, "mape": mape, "r2": r2}


# ==============================================================================
# 5. CONTOH PEMAKAIAN LENGKAP (training dari file Excel -> evaluasi -> predict)
# ==============================================================================
if __name__ == "__main__":

    # ---- 1) Load data ----
    EXCEL_PATH = "Data_Taksasi_Maret_R1_-_FRITZ.xlsx"   # ganti sesuai lokasi file Anda
    df = pd.read_excel(EXCEL_PATH)
    df = df.dropna(subset=FEATURE_NAMES + [TARGET_NAME]).reset_index(drop=True)

    X = df[FEATURE_NAMES].values
    y = df[TARGET_NAME].values

    # ---- 2) Split train/test ----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ---- 3) Buat & latih model FIS ----
    fis = SugenoFIS(n_rules=8, random_state=42)
    fis.fit(X_train, y_train)

    # ---- 4) Evaluasi ----
    y_pred_train = fis.predict(X_train)
    y_pred_test = fis.predict(X_test)

    print("\n=== HASIL EVALUASI MODEL ===")
    evaluate(y_train, y_pred_train, "Train")
    evaluate(y_test, y_pred_test, "Test")

    # ---- 5) Tampilkan rule base hasil training (untuk laporan/skripsi) ----
    Xs_train = fis.scaler.transform(X_train)
    train_labels = np.argmax(fis._gaussian_membership(Xs_train), axis=1)
    print("\n=== RULE BASE (linguistik) ===")
    rules_df = fis.describe_rules(y_train=y_train, labels_train=train_labels)
    print(rules_df.to_string(index=False))

    # ---- 6) Contoh prediksi untuk data baru ----
    # urutan: [Curah Hujan, Jumlah Batang, Tinggi Batang, Diameter Batang, Berat Batang]
    contoh_baru = [
        [2000, 6.5, 2.8, 2.6, 0.45],   # contoh 1
        [2500, 7.0, 3.0, 2.8, 0.52],   # contoh 2
    ]
    pred_baru = fis.predict(contoh_baru)
    print("\n=== CONTOH PREDIKSI DATA BARU ===")
    for inp, p in zip(contoh_baru, pred_baru):
        print(f"Input {inp} -> Prediksi Productivity = {p:.2f} ton/ha")
