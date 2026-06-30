"""
==============================================================================
 APLIKASI DESKTOP - PREDIKSI PRODUKTIVITAS TEBU (FIS / ANFIS)
==============================================================================
Fitur:
  1. Tab "Upload Data"  -> pilih file Excel (.xlsx), preview data, pemetaan
                            kolom (jika nama kolom di file Anda berbeda).
  2. Tab "Training"     -> pilih metode (FIS-Clustering / ANFIS), atur
                            parameter, latih model, lihat metrik evaluasi
                            (RMSE/MAE/MAPE/R2) + grafik aktual vs prediksi.
  3. Tab "Prediksi"     -> input 5 variabel baru -> hasil prediksi
                            Productivity (ton/ha).
  4. Tab "Diagram"      -> diagram arsitektur ANFIS & FIS-Clustering.

Jalankan dengan:
    python app.py

Dependensi (lihat requirements.txt):
    pandas, numpy, scikit-learn, matplotlib, openpyxl
    (tkinter biasanya sudah bawaan Python; di Linux mungkin perlu
     `sudo apt install python3-tk`)
==============================================================================
"""

import threading
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from sugeno_cluster_core import SugenoFIS, evaluate as evaluate_metrics
from anfis_core import ANFIS
from diagram import draw_anfis_architecture, draw_fis_cluster_architecture

FEATURES = ["Curah Hujan", "Jumlah Batang", "Tinggi Batang",
            "Diameter Batang", "Berat Batang"]
TARGET = "Productivity (ton/ha)"


# ==============================================================================
# APLIKASI UTAMA
# ==============================================================================
class TebuApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Prediksi Produktivitas Tebu - FIS & ANFIS")
        self.geometry("1080x720")

        self.df = None              # data hasil upload
        self.col_map = {}           # mapping nama field -> nama kolom asli
        self.model = None           # model terlatih (SugenoFIS atau ANFIS)
        self.model_kind = None      # "FIS" atau "ANFIS"
        self.X_train = self.X_test = self.y_train = self.y_test = None

        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True)

        self.tab_upload = ttk.Frame(notebook)
        self.tab_train = ttk.Frame(notebook)
        self.tab_predict = ttk.Frame(notebook)
        self.tab_diagram = ttk.Frame(notebook)

        notebook.add(self.tab_upload, text="1. Upload Data")
        notebook.add(self.tab_train, text="2. Training")
        notebook.add(self.tab_predict, text="3. Prediksi")
        notebook.add(self.tab_diagram, text="4. Diagram")

        self._build_upload_tab()
        self._build_train_tab()
        self._build_predict_tab()
        self._build_diagram_tab()

    # ========================================================== TAB 1
    def _build_upload_tab(self):
        f = self.tab_upload
        top = ttk.Frame(f)
        top.pack(fill="x", padx=10, pady=10)

        ttk.Button(top, text="Pilih File Excel (.xlsx)...",
                   command=self._on_browse_excel).pack(side="left")
        self.lbl_filepath = ttk.Label(top, text="(belum ada file dipilih)")
        self.lbl_filepath.pack(side="left", padx=10)

        # --- Pemetaan kolom ---
        map_frame = ttk.LabelFrame(f, text="Pemetaan Kolom (sesuaikan jika nama kolom berbeda)")
        map_frame.pack(fill="x", padx=10, pady=5)

        self.col_combos = {}
        all_fields = FEATURES + [TARGET]
        for i, field in enumerate(all_fields):
            ttk.Label(map_frame, text=field + " :").grid(row=i // 3, column=(i % 3) * 2,
                                                           sticky="w", padx=5, pady=4)
            cb = ttk.Combobox(map_frame, state="readonly", width=22)
            cb.grid(row=i // 3, column=(i % 3) * 2 + 1, padx=5, pady=4)
            self.col_combos[field] = cb

        ttk.Button(f, text="Terapkan Pemetaan & Tampilkan Preview",
                   command=self._apply_mapping).pack(pady=8)

        # --- preview table ---
        preview_frame = ttk.LabelFrame(f, text="Preview Data (20 baris pertama)")
        preview_frame.pack(fill="both", expand=True, padx=10, pady=5)
        self.tree = ttk.Treeview(preview_frame, show="headings")
        vsb = ttk.Scrollbar(preview_frame, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(preview_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        preview_frame.rowconfigure(0, weight=1)
        preview_frame.columnconfigure(0, weight=1)

        self.lbl_status_upload = ttk.Label(f, text="Status: menunggu file diupload.")
        self.lbl_status_upload.pack(pady=5, anchor="w", padx=10)

    def _on_browse_excel(self):
        path = filedialog.askopenfilename(
            title="Pilih file Excel data taksasi",
            filetypes=[("Excel files", "*.xlsx *.xls")]
        )
        if not path:
            return
        try:
            self.df_raw = pd.read_excel(path)
        except Exception as e:
            messagebox.showerror("Gagal membaca file", str(e))
            return

        self.lbl_filepath.config(text=path.split("/")[-1])
        cols = list(self.df_raw.columns)

        # auto-guess pemetaan kolom berdasarkan kemiripan nama
        for field, cb in self.col_combos.items():
            cb["values"] = cols
            guess = self._guess_column(field, cols)
            if guess:
                cb.set(guess)

        self.lbl_status_upload.config(
            text=f"File terbaca: {len(self.df_raw)} baris, {len(cols)} kolom. "
                 f"Silakan cek pemetaan kolom, lalu klik 'Terapkan Pemetaan'."
        )

    @staticmethod
    def _guess_column(field, cols):
        field_low = field.lower()
        for c in cols:
            if field_low in str(c).lower() or str(c).lower() in field_low:
                return c
        return None

    def _apply_mapping(self):
        if not hasattr(self, "df_raw"):
            messagebox.showwarning("Belum ada data", "Silakan pilih file Excel terlebih dahulu.")
            return

        mapping = {}
        for field, cb in self.col_combos.items():
            val = cb.get()
            if not val:
                messagebox.showwarning("Pemetaan belum lengkap",
                                        f"Kolom untuk '{field}' belum dipilih.")
                return
            mapping[field] = val
        self.col_map = mapping

        all_fields = FEATURES + [TARGET]
        df = self.df_raw[[mapping[f] for f in all_fields]].copy()
        df.columns = all_fields
        df = df.dropna(subset=all_fields).reset_index(drop=True)
        for c in all_fields:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=all_fields).reset_index(drop=True)
        self.df = df

        self._refresh_preview(df)
        self.lbl_status_upload.config(
            text=f"Data siap dipakai: {len(df)} baris valid (setelah pembersihan nilai kosong/non-numerik)."
        )

    def _refresh_preview(self, df):
        self.tree.delete(*self.tree.get_children())
        self.tree["columns"] = list(df.columns)
        for c in df.columns:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=110, anchor="center")
        for _, row in df.head(20).iterrows():
            self.tree.insert("", "end", values=list(row))

    # ========================================================== TAB 2
    def _build_train_tab(self):
        f = self.tab_train

        opt_frame = ttk.LabelFrame(f, text="Pengaturan Training")
        opt_frame.pack(fill="x", padx=10, pady=10)

        ttk.Label(opt_frame, text="Metode:").grid(row=0, column=0, padx=5, pady=5, sticky="w")
        self.method_var = tk.StringVar(value="ANFIS")
        ttk.Radiobutton(opt_frame, text="FIS (Clustering, non-training)",
                         variable=self.method_var, value="FIS",
                         command=self._toggle_params).grid(row=0, column=1, sticky="w")
        ttk.Radiobutton(opt_frame, text="ANFIS (Hybrid Learning)",
                         variable=self.method_var, value="ANFIS",
                         command=self._toggle_params).grid(row=0, column=2, sticky="w")

        # parameter FIS
        ttk.Label(opt_frame, text="Jumlah Rule (FIS):").grid(row=1, column=0, sticky="w", padx=5)
        self.spin_n_rules = ttk.Spinbox(opt_frame, from_=2, to=30, width=6)
        self.spin_n_rules.set(8)
        self.spin_n_rules.grid(row=1, column=1, sticky="w")

        # parameter ANFIS
        ttk.Label(opt_frame, text="Jumlah MF per Input (ANFIS):").grid(row=2, column=0, sticky="w", padx=5)
        self.spin_n_mf = ttk.Spinbox(opt_frame, from_=2, to=3, width=6)
        self.spin_n_mf.set(2)
        self.spin_n_mf.grid(row=2, column=1, sticky="w")

        ttk.Label(opt_frame, text="Epoch (ANFIS):").grid(row=3, column=0, sticky="w", padx=5)
        self.spin_epochs = ttk.Spinbox(opt_frame, from_=10, to=500, width=6)
        self.spin_epochs.set(60)
        self.spin_epochs.grid(row=3, column=1, sticky="w")

        ttk.Label(opt_frame, text="Learning Rate (ANFIS):").grid(row=4, column=0, sticky="w", padx=5)
        self.entry_lr = ttk.Entry(opt_frame, width=8)
        self.entry_lr.insert(0, "0.05")
        self.entry_lr.grid(row=4, column=1, sticky="w")

        ttk.Label(opt_frame, text="Proporsi Data Test:").grid(row=5, column=0, sticky="w", padx=5)
        self.entry_test_size = ttk.Entry(opt_frame, width=8)
        self.entry_test_size.insert(0, "0.2")
        self.entry_test_size.grid(row=5, column=1, sticky="w")

        self.btn_train = ttk.Button(opt_frame, text="Latih Model", command=self._on_train_click)
        self.btn_train.grid(row=6, column=0, columnspan=3, pady=10)

        self.progress = ttk.Progressbar(opt_frame, mode="indeterminate", length=300)
        self.progress.grid(row=7, column=0, columnspan=3, pady=4)

        # output: log + grafik
        body = ttk.Frame(f)
        body.pack(fill="both", expand=True, padx=10, pady=5)

        log_frame = ttk.LabelFrame(body, text="Log & Metrik Evaluasi")
        log_frame.pack(side="left", fill="both", expand=True, padx=5)
        self.txt_log = tk.Text(log_frame, height=20, width=45)
        self.txt_log.pack(fill="both", expand=True, padx=5, pady=5)

        self.plot_frame = ttk.LabelFrame(body, text="Grafik Aktual vs Prediksi")
        self.plot_frame.pack(side="left", fill="both", expand=True, padx=5)

    def _toggle_params(self):
        pass  # spinbox tetap ditampilkan semua; user cukup isi yang relevan

    def _log(self, msg):
        self.txt_log.insert("end", msg + "\n")
        self.txt_log.see("end")
        self.update_idletasks()

    def _on_train_click(self):
        if self.df is None:
            messagebox.showwarning("Data belum siap",
                                    "Silakan upload & terapkan pemetaan data di Tab 1 terlebih dahulu.")
            return
        self.btn_train.config(state="disabled")
        self.progress.start(10)
        self.txt_log.delete("1.0", "end")
        thread = threading.Thread(target=self._train_worker, daemon=True)
        thread.start()

    def _train_worker(self):
        try:
            method = self.method_var.get()
            test_size = float(self.entry_test_size.get())

            X = self.df[FEATURES].values
            y = self.df[TARGET].values
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            self.X_train, self.X_test, self.y_train, self.y_test = X_train, X_test, y_train, y_test

            self._log(f"Mulai training metode: {method}")
            self._log(f"Data: {len(X_train)} train / {len(X_test)} test")

            if method == "FIS":
                n_rules = int(self.spin_n_rules.get())
                model = SugenoFIS(n_rules=n_rules, random_state=42)
                model.fit(X_train, y_train)
                self.model_kind = "FIS"
            else:
                n_mf = int(self.spin_n_mf.get())
                epochs = int(self.spin_epochs.get())
                lr = float(self.entry_lr.get())
                model = ANFIS(n_mf=n_mf, n_epochs=epochs, lr=lr)
                model.fit(X_train, y_train, verbose=False)
                self._log(f"Jumlah rule ANFIS: {model.n_rules}")
                self.model_kind = "ANFIS"

            self.model = model

            pred_train = model.predict(X_train)
            pred_test = model.predict(X_test)

            m_train = self._compute_metrics(y_train, pred_train)
            m_test = self._compute_metrics(y_test, pred_test)

            self._log("\n=== HASIL EVALUASI ===")
            self._log(f"[Train] RMSE={m_train['rmse']:.3f}  MAE={m_train['mae']:.3f}  "
                      f"MAPE={m_train['mape']:.2f}%  R2={m_train['r2']:.4f}")
            self._log(f"[Test ] RMSE={m_test['rmse']:.3f}  MAE={m_test['mae']:.3f}  "
                      f"MAPE={m_test['mape']:.2f}%  R2={m_test['r2']:.4f}")

            self.after(0, self._plot_actual_vs_pred, y_test, pred_test)

        except Exception:
            err = traceback.format_exc()
            self._log("ERROR:\n" + err)
        finally:
            self.after(0, self._training_done)

    @staticmethod
    def _compute_metrics(y_true, y_pred):
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        mae = np.mean(np.abs(y_true - y_pred))
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - y_true.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        return {"rmse": rmse, "mae": mae, "mape": mape, "r2": r2}

    def _plot_actual_vs_pred(self, y_true, y_pred):
        for w in self.plot_frame.winfo_children():
            w.destroy()
        fig = plt.Figure(figsize=(5, 4.5))
        ax = fig.add_subplot(111)
        ax.scatter(y_true, y_pred, alpha=0.4, s=15, color="#4472C4")
        lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        ax.plot(lims, lims, "r--", lw=1.5, label="Ideal (y=x)")
        ax.set_xlabel("Aktual (ton/ha)")
        ax.set_ylabel("Prediksi (ton/ha)")
        ax.set_title(f"Aktual vs Prediksi ({self.model_kind}) - Data Test")
        ax.legend()
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def _training_done(self):
        self.progress.stop()
        self.btn_train.config(state="normal")
        if self.model is not None:
            self._refresh_predict_labels()
            messagebox.showinfo("Selesai", "Training selesai. Anda bisa langsung memprediksi di Tab 3.")

    # ========================================================== TAB 3
    def _build_predict_tab(self):
        f = self.tab_predict
        frame = ttk.LabelFrame(f, text="Input Data Baru")
        frame.pack(fill="x", padx=15, pady=15)

        self.predict_entries = {}
        for i, feat in enumerate(FEATURES):
            ttk.Label(frame, text=feat + " :").grid(row=i, column=0, sticky="w", padx=8, pady=8)
            ent = ttk.Entry(frame, width=18)
            ent.grid(row=i, column=1, padx=8, pady=8)
            self.predict_entries[feat] = ent

        ttk.Button(frame, text="Prediksi Productivity (ton/ha)",
                   command=self._on_predict_click).grid(row=len(FEATURES), column=0,
                                                          columnspan=2, pady=12)

        self.lbl_predict_result = ttk.Label(f, text="Hasil prediksi akan tampil di sini.",
                                             font=("Segoe UI", 14, "bold"))
        self.lbl_predict_result.pack(pady=20)

        self.lbl_model_info = ttk.Label(f, text="Model belum dilatih.")
        self.lbl_model_info.pack(pady=5)

    def _refresh_predict_labels(self):
        self.lbl_model_info.config(
            text=f"Model aktif: {self.model_kind}"
                 + (f" ({self.model.n_rules} rule)" if hasattr(self.model, "n_rules") else "")
        )

    def _on_predict_click(self):
        if self.model is None:
            messagebox.showwarning("Model belum ada", "Silakan latih model dulu di Tab 2.")
            return
        try:
            values = []
            for feat in FEATURES:
                v = self.predict_entries[feat].get().strip()
                if v == "":
                    raise ValueError(f"Kolom '{feat}' masih kosong.")
                values.append(float(v))
        except ValueError as e:
            messagebox.showerror("Input tidak valid", str(e))
            return

        try:
            pred = self.model.predict(values)
        except Exception as e:
            messagebox.showerror("Gagal memprediksi", str(e))
            return

        self.lbl_predict_result.config(
            text=f"Prediksi Productivity = {pred:.2f} ton/ha  (metode: {self.model_kind})"
        )

    # ========================================================== TAB 4
    def _build_diagram_tab(self):
        f = self.tab_diagram
        btn_frame = ttk.Frame(f)
        btn_frame.pack(fill="x", pady=5)
        ttk.Button(btn_frame, text="Tampilkan Diagram ANFIS",
                   command=lambda: self._show_diagram("ANFIS")).pack(side="left", padx=10)
        ttk.Button(btn_frame, text="Tampilkan Diagram FIS-Clustering",
                   command=lambda: self._show_diagram("FIS")).pack(side="left", padx=10)

        self.diagram_canvas_frame = ttk.Frame(f)
        self.diagram_canvas_frame.pack(fill="both", expand=True)

        self._show_diagram("ANFIS")

    def _show_diagram(self, kind):
        for w in self.diagram_canvas_frame.winfo_children():
            w.destroy()
        if kind == "ANFIS":
            n_mf = int(self.spin_n_mf.get()) if hasattr(self, "spin_n_mf") else 2
            fig = draw_anfis_architecture(n_mf=n_mf)
        else:
            n_rules = int(self.spin_n_rules.get()) if hasattr(self, "spin_n_rules") else 8
            fig = draw_fis_cluster_architecture(n_rules=n_rules)
        canvas = FigureCanvasTkAgg(fig, master=self.diagram_canvas_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)


if __name__ == "__main__":
    app = TebuApp()
    app.mainloop()
