# main_interface.py
"""Tkinter GUI to run PID/AI simulations, manage scenarios, tariffs, buffer, and train AI from buffer.

New in this version:
- No dummy JSON anywhere; AI requires a trained .zip
- If AI zip is missing: show "No trained ZIP file"
- PID gains (Kp, Ki, Kd) configurable in the GUI (defaults preserved)
- Setpoint mode: single OR five setpoints (fixed time blocks)
- Separate energy totals reported for PID and AI runs
- Status bar during training
- Thinner plot lines (lw=1.0)
"""
from __future__ import annotations
import os, sys, json, time, subprocess, datetime as dt
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from docs_window import open_docs_window

APP_TITLE = "Heat Pump System Modelling"
APP_GEOM  = "1200x1020" #1200x820

SCRIPTS = {
    "PID": "PID_controller.py",
    "AI":  "AI_controller.py",
    "TRAIN": "heat_pump_env_train.py",
}

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry(APP_GEOM)
        self.resizable(True, True)

        # ---- state ----
        self.controller_var = tk.StringVar(value="PID")
        self.scenario_var   = tk.StringVar(value="S0")
        self.day_price_var  = tk.StringVar(value="0.2573")
        self.night_price_var= tk.StringVar(value="0.18")
        self.night_start_var= tk.StringVar(value="22:00")
        self.night_end_var  = tk.StringVar(value="07:00")
        self.model_path_var = tk.StringVar(value="ppo_hp_from_csv.zip")

        # PID gains as default
        self.pid_kp_var = tk.StringVar(value="0.35")
        self.pid_ki_var = tk.StringVar(value="0.00001")
        self.pid_kd_var = tk.StringVar(value="42.5")

        # setpoints
        self.use_five_var = tk.BooleanVar(value=False)
        self.sp_single_var = tk.StringVar(value="20.0")
        # Five blocks: [00–06, 06–10, 10–16, 16–22, 22–24]
        self.sp1_var = tk.StringVar(value="20.0")
        self.sp2_var = tk.StringVar(value="22.0")
        self.sp3_var = tk.StringVar(value="20.0")
        self.sp4_var = tk.StringVar(value="17.0")
        self.sp5_var = tk.StringVar(value="22.0")

        self.buffer: dict[str, list[str]] = {s: [] for s in ["S0","S1","S2","S3"]}
        self.last_csv_path: str|None = None

        # energy tallies
        self.pid_energy_kwh: float|None = None
        self.ai_energy_kwh: float|None = None

        # cost tallies (GBP)
        self.pid_cost_gbp: float|None = None
        self.ai_cost_gbp: float|None = None

        # safe energy
        self.min_energy_var = tk.BooleanVar(value=False)

        self.hp_params = {
        "p1_cop": -0.005, "p2_cop": 0.00233, "p3_cop": 3.376, "p4_cop": 0.152,
        "p1_p_el": 0.002, "p2_p_el": -0.0023, "p3_p_el": 1.735, "p4_p_el": -0.104,
        "p_el_ref": 3000.0, "delta_t": 10.0, "cp": 4200.0,}

        self._build_ui()
        self._build_plot()

    # ---------- UI ----------
    def _build_ui(self):
        top = ttk.Frame(self); top.pack(fill=tk.X, padx=8, pady=6)

        ttk.Label(top, text="Controller:").grid(row=0, column=0, sticky="w")
        self.cmb_ctrl = ttk.Combobox(top, width=8, textvariable=self.controller_var,
                                     values=["PID","AI"], state="readonly")
        self.cmb_ctrl.grid(row=0, column=1, padx=6)

        ttk.Label(top, text="Scenario:").grid(row=0, column=2, sticky="w")
        self.cmb_scen = ttk.Combobox(top, width=6, textvariable=self.scenario_var,
                                     values=["S0","S1","S2","S3"], state="readonly")
        self.cmb_scen.grid(row=0, column=3, padx=6)

        # Tariffs
        ttk.Label(top, text="Day £/kWh:").grid(row=0, column=4, sticky="e")
        ttk.Entry(top, width=8, textvariable=self.day_price_var).grid(row=0, column=5, padx=4)
        ttk.Label(top, text="Night £/kWh:").grid(row=0, column=6, sticky="e")
        ttk.Entry(top, width=8, textvariable=self.night_price_var).grid(row=0, column=7, padx=4)
        ttk.Label(top, text="Night start:").grid(row=0, column=8, sticky="e")
        ttk.Entry(top, width=6, textvariable=self.night_start_var).grid(row=0, column=9, padx=4)
        ttk.Label(top, text="Night end:").grid(row=0, column=10, sticky="e")
        ttk.Entry(top, width=6, textvariable=self.night_end_var).grid(row=0, column=11, padx=4)

        # PID gains
        gains = ttk.Frame(self); gains.pack(fill=tk.X, padx=8)
        ttk.Label(gains, text="PID gains:").grid(row=0, column=0, sticky="w")
        ttk.Label(gains, text="Kp").grid(row=0, column=1); ttk.Entry(gains, width=8, textvariable=self.pid_kp_var).grid(row=0, column=2, padx=4)
        ttk.Label(gains, text="Ki").grid(row=0, column=3); ttk.Entry(gains, width=10, textvariable=self.pid_ki_var).grid(row=0, column=4, padx=4)
        ttk.Label(gains, text="Kd").grid(row=0, column=5); ttk.Entry(gains, width=8, textvariable=self.pid_kd_var).grid(row=0, column=6, padx=4)

        # Setpoints
        spf = ttk.Frame(self); spf.pack(fill=tk.X, padx=8, pady=4)
        ttk.Checkbutton(spf, text="Use five setpoints (00–06, 06–10, 10–16, 16–22, 22–24)",
                        variable=self.use_five_var, command=self._toggle_sp).grid(row=0, column=0, columnspan=10, sticky="w")
        self.sp_single_entry = ttk.Entry(spf, width=6, textvariable=self.sp_single_var)
        ttk.Label(spf, text="Single setpoint (°C):").grid(row=1, column=0, sticky="e")
        self.sp_single_entry.grid(row=1, column=1, sticky="w", padx=4)

        ttk.Label(spf, text="SP1 00–06").grid(row=2, column=0, sticky="e")
        e1 = ttk.Entry(spf, width=6, textvariable=self.sp1_var); e1.grid(row=2, column=1, padx=2)
        ttk.Label(spf, text="SP2 06–10").grid(row=2, column=2, sticky="e")
        e2 = ttk.Entry(spf, width=6, textvariable=self.sp2_var); e2.grid(row=2, column=3, padx=2)
        ttk.Label(spf, text="SP3 10–16").grid(row=2, column=4, sticky="e")
        e3 = ttk.Entry(spf, width=6, textvariable=self.sp3_var); e3.grid(row=2, column=5, padx=2)
        ttk.Label(spf, text="SP4 16–22").grid(row=2, column=6, sticky="e")
        e4 = ttk.Entry(spf, width=6, textvariable=self.sp4_var); e4.grid(row=2, column=7, padx=2)
        ttk.Label(spf, text="SP5 22–24").grid(row=2, column=8, sticky="e")
        e5 = ttk.Entry(spf, width=6, textvariable=self.sp5_var); e5.grid(row=2, column=9, padx=2)
        self.sp_entries = [e1, e2, e3, e4, e5]
        self._toggle_sp()

        # Model path (AI)
        airow = ttk.Frame(self); airow.pack(fill=tk.X, padx=8)
        ttk.Label(airow, text="AI model (.zip):").pack(side=tk.LEFT)
        ttk.Entry(airow, textvariable=self.model_path_var, width=25).pack(side=tk.LEFT, padx=4)
        ttk.Button(airow, text="Browse…", command=self._browse_model).pack(side=tk.LEFT)

        # Buttons
        btns = ttk.Frame(self); btns.pack(fill=tk.X, padx=8, pady=6)
        ttk.Button(btns, text="Run simulation", command=self.on_run).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="Save last CSV → Buffer", command=self.on_save_to_buffer).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="Clear buffer (scenario)", command=self.on_clear_buffer).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="Train AI (from buffer)", command=self.on_train).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="Model docs", command=lambda: open_docs_window(self)).pack(side=tk.LEFT, padx=4)
        ttk.Checkbutton(btns, text="Minimize Energy", variable=self.min_energy_var).pack(side=tk.LEFT, padx=8)
        
        # Metrics (now show separate energies)
        self.metrics_var = tk.StringVar(value="Metrics: —")
        ttk.Label(self, textvariable=self.metrics_var, anchor="w", justify="left").pack(fill=tk.X, padx=8, pady=4)

        # Log
        self.log = tk.Text(self, height=10)
        self.log.pack(fill=tk.BOTH, expand=False, padx=8, pady=6)

        # --- Status bar (always at the bottom) ---
        self.status_var = tk.StringVar(value="Status: Ready")
        self.status_lbl = tk.Label(self, textvariable=self.status_var, anchor="w")
        self.status_lbl.pack(fill="x", side="bottom")

    def _build_plot(self):
        # fixed figure size and stable margins (nothing jumps after drawing)
        self.fig = plt.Figure(figsize=(10, 6), dpi=100)  # without constrained_layout
        self.ax1 = self.fig.add_subplot(2, 1, 1)
        self.ax2 = self.fig.add_subplot(2, 1, 2, sharex=self.ax1)  # common X axis

        # stable spacing between plots and edges
        self.fig.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.10, hspace=0.28)

        # common start limits/axes — initial view looks like “after run”
        for ax in (self.ax1, self.ax2):
            ax.set_xlim(0, 25)                          # 0..25 hours
            ax.set_xticks(range(0, 26, 1))              # 1-hour step
            ax.tick_params(axis='both', labelsize=8)    # small tick labels
            ax.grid(True, which="both", alpha=0.3, linewidth=0.5)

        self.ax1.set_ylabel("°C", fontsize=7)
        self.ax1.set_title("Temperatures", fontsize=9)
        self.ax2.set_xlabel("Hours", fontsize=7)
        self.ax2.set_ylabel("kW / —", fontsize=7)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

    # ---------- Helpers ----------
    def _toggle_sp(self):
        five = self.use_five_var.get()
        state_single = "disabled" if five else "normal"
        self.sp_single_entry.configure(state=state_single)
        state_five = "normal" if five else "disabled"
        for e in getattr(self, "sp_entries", []):
            e.configure(state=state_five)

    def _log(self, msg: str):
        ts = dt.datetime.now().strftime("%H:%M:%S")
        self.log.insert(tk.END, f"[{ts}] {msg}\n")
        self.log.see(tk.END)

    def _browse_model(self):
        p = filedialog.askopenfilename(title="Select model (.zip)",
                                       filetypes=[("SB3 model zip","*.zip"), ("All","*.*")])
        if p:
            self.model_path_var.set(p)

    def _parse_tariffs(self):
        try:
            dp = float(self.day_price_var.get()); np_ = float(self.night_price_var.get())
            ns = self.night_start_var.get(); ne = self.night_end_var.get()
            return dp, np_, ns, ne
        except Exception:
            raise ValueError("Invalid tariff inputs")

    def _setpoint_args(self) -> list[str]:
        """Build CLI args for setpoints."""
        if self.use_five_var.get():
            return [
                "--setpoint-mode", "five",
                "--sp1", self.sp1_var.get(),
                "--sp2", self.sp2_var.get(),
                "--sp3", self.sp3_var.get(),
                "--sp4", self.sp4_var.get(),
                "--sp5", self.sp5_var.get(),
            ]
        else:
            return ["--setpoint-mode", "single", "--sp1", self.sp_single_var.get()]

    def _pid_gain_args(self) -> list[str]:
        return ["--Kp", self.pid_kp_var.get(), "--Ki", self.pid_ki_var.get(), "--Kd", self.pid_kd_var.get()]

    def _call_script(self, script: str, args: list[str]) -> tuple[int,str,str]:
        py = sys.executable
        script_path = script if os.path.isabs(script) else os.path.join(os.path.dirname(__file__), script)
        cmd = [py, script_path] + args
        self._log("$ " + " ".join(cmd))
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.stdout:
            self._log(r.stdout.strip())
        if r.stderr:
            self._log("[stderr]\n" + r.stderr.strip())
        return r.returncode, r.stdout, r.stderr

    # ---------- Actions ----------
    def on_run(self):
        ctrl = self.controller_var.get();
        
        if self.min_energy_var.get() and ctrl != "AI":
         self._log("Minimize Energy → switching controller to AI")
         self.controller_var.set("AI")
         ctrl = "AI"

        scen = self.scenario_var.get()
        dp, np_, ns, ne = self._parse_tariffs()
        os.makedirs("outputs", exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_csv = os.path.join("outputs", f"sim_{ctrl}_{scen}_{stamp}.csv")

        setpoint_args = self._setpoint_args()

        if ctrl == "PID":
            script = SCRIPTS["PID"]
            argv = ["--scenario", scen, "--csv-out", out_csv,
                    "--day-price", str(dp), "--night-price", str(np_),
                    "--night-start", ns, "--night-end", ne,
                    *self._pid_gain_args(), *setpoint_args, "--no-plot"]
        else:
            script = SCRIPTS["AI"]
            model = self.model_path_var.get().strip()
            if not (model and model.lower().endswith(".zip") and os.path.exists(model)):
                messagebox.showerror("AI model", "No trained ZIP file")
                self._log("No trained ZIP file")
                return
            argv = ["--scenario", scen, "--model", model, "--csv-out", out_csv,
                    "--day-price", str(dp), "--night-price", str(np_),
                    "--night-start", ns, "--night-end", ne,
                    *setpoint_args, "--no-plot"]

        rc, out, err = self._call_script(script, argv)
        if rc != 0:
            messagebox.showerror("Run failed", f"Return code {rc}\nSee log below.")
            return

        # Parse JSON last line for metrics
        metrics = None
        for line in (out or "").splitlines()[::-1]:
            try:
                obj = json.loads(line)
                metrics = obj; break
            except Exception:
                continue

        if metrics and "csv" in metrics:
            self.last_csv_path = metrics["csv"]
            # store energies separately
            if ctrl == "PID" and "energy_kWh" in metrics:
                self.pid_energy_kwh = float(metrics["energy_kWh"])
            if ctrl == "AI" and "energy_kWh" in metrics:
                self.ai_energy_kwh = float(metrics["energy_kWh"])
            if ctrl == "PID" and "cost_gbp" in metrics:
                self.pid_cost_gbp = float(metrics["cost_gbp"])
            if ctrl == "AI" and "cost_gbp" in metrics:
                self.ai_cost_gbp = float(metrics["cost_gbp"])                
                
            self._update_metrics_label(metrics)
            self._plot_csv(self.last_csv_path)
        else:
            self.last_csv_path = out_csv
            self._plot_csv(out_csv)

    def _update_metrics_label(self, last_metrics: dict | None):
        pid_e = f"{self.pid_energy_kwh:.2f} kWh" if self.pid_energy_kwh is not None else "—"
        ai_e  = f"{self.ai_energy_kwh:.2f} kWh"  if self.ai_energy_kwh  is not None else "—"

        pid_c = f" (£{self.pid_cost_gbp:.2f})" if self.pid_cost_gbp is not None else ""
        ai_c  = f" (£{self.ai_cost_gbp:.2f})"  if self.ai_cost_gbp  is not None else ""

        last = f"\nLast run: {last_metrics}" if last_metrics else ""
        self.metrics_var.set(
            f"Metrics:\n  PID energy: {pid_e}{pid_c}\n  AI  energy: {ai_e}{ai_c}{last}"
        )

    def on_save_to_buffer(self):
        if not self.last_csv_path or not os.path.exists(self.last_csv_path):
            messagebox.showwarning("No CSV", "Run a simulation first.")
            return
        scen = self.scenario_var.get()
        self.buffer[scen].append(self.last_csv_path)
        self._log(f"Added to buffer[{scen}]: {self.last_csv_path}")

    def on_clear_buffer(self):
        scen = self.scenario_var.get()
        self.buffer[scen] = []
        self._log(f"Cleared buffer[{scen}]")

    def on_train(self):
        # status immediately
        self.status_var.set("Status: Training in progress...")
        self.update_idletasks()

        scen = self.scenario_var.get()
        files = self.buffer.get(scen, [])
        if not files:
            messagebox.showwarning("Buffer empty", f"No CSVs in buffer for {scen}.")
            self.status_var.set("Status: Failed – buffer empty ✖")
            return

        os.makedirs("buffer", exist_ok=True)
        agg_path = os.path.join("buffer", f"agg_{scen}_{int(time.time())}.csv")
        self._concat_csv(files, agg_path)
        self._log(f"Aggregated {len(files)} file(s) → {agg_path}")

        dp, np_, ns, ne = self._parse_tariffs()
        if self.min_energy_var.get():
            out_model = "ppo_hp_from_csv_energy.zip"   # new model with separate name
            argv = ["--csv", agg_path, "--scenario", scen, "--timesteps", "500000",
                    "--out", out_model, "--day-price", str(dp), "--night-price", str(np_),
                    "--night-start", ns, "--night-end", ne,
                    "--energy-weight", "0.40"]         # λ = 0.10 default
        else:
            out_model = "ppo_hp_from_csv.zip"
            argv = ["--csv", agg_path, "--scenario", scen, "--timesteps", "500000",
                    "--out", out_model, "--day-price", str(dp), "--night-price", str(np_),
                    "--night-start", ns, "--night-end", ne]
    
        rc, out, err = self._call_script(SCRIPTS["TRAIN"], argv)
        if rc == 0:
            # expect JSON with "out": "path/to/zip"
            model_path = None
            for line in (out or "").splitlines()[::-1]:
                try:
                    obj = json.loads(line)
                    model_path = obj.get("out"); break
                except Exception:
                    continue
            if model_path and model_path.lower().endswith(".zip") and os.path.exists(model_path):
                self.model_path_var.set(model_path)
                self._log(f"Model ready: {model_path}")
                messagebox.showinfo("Training done", f"Model saved: {model_path}")
                self.status_var.set("Status: Training done ✔")
            else:
                self._log("Training finished but model path not detected; see log.")
                self.status_var.set("Status: Training failed ✖ (no model)")
        else:
            messagebox.showerror("Training failed", f"Return code {rc}\nSee log.")
            self.status_var.set(f"Status: Training failed ✖ (rc={rc})")

    # ---------- Data/Plot ----------
    def _concat_csv(self, paths: list[str], out_path: str):
        dfs = []
        for p in paths:
            try:
                df = pd.read_csv(p)
                keep = [c for c in ("T_set", "T_outdoor", "T_room") if c in df.columns]
                if len(keep) < 2:
                    self._log(f"Skip {p}: missing cols (have: {list(df.columns)})")
                    continue
                df2 = df[keep].copy()
                if "T_room" not in df2.columns:
                    df2["T_room"] = df2["T_set"]
                dfs.append(df2)
            except Exception as e:
                self._log(f"Skip {p}: {e}")

        if not dfs:
            raise RuntimeError("No valid CSVs to aggregate")

        pd.concat(dfs, ignore_index=True).to_csv(out_path, index=False)

    def _plot_csv(self, csv_path: str):
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            self._log(f"Failed to read CSV: {e}")
            return

        self.ax1.clear(); self.ax2.clear()
        if "time_s" in df.columns:
            th = df["time_s"].to_numpy() / 3600.0
        else:
            th = np.arange(len(df)) / 360.0  # fallback

        # top plot — temperatures (thin lines)
        if all(c in df.columns for c in ("T_set","T_room","T_outdoor")):
            self.ax1.plot(th, df["T_set"], linestyle="--", lw=0.8, label="T_set")
            self.ax1.plot(th, df["T_room"], lw=0.8, label="T_room")
            self.ax1.plot(th, df["T_outdoor"], lw=0.8, label="T_outdoor")
            self.ax1.set_ylabel("°C"); 
            self.ax1.set_title("Temperatures")
            self.ax1.set_xticks(range(0, 26, 1))          # 1-hour step
            self.ax1.tick_params(axis='both', labelsize=8)
            self.ax1.legend(loc="best", fontsize=8)
            self.ax1.grid(True, which="both", alpha=0.3, linewidth=0.5)

        # bottom plot — power and COP (thin lines)
        if "P_el_W" in df.columns:
            self.ax2.plot(th, df["P_el_W"]/1000.0, lw=0.8, label="P_el (kW)")
        if "COP" in df.columns:
            self.ax2.plot(th, df["COP"], lw=0.8, label="COP")
        self.ax2.set_xlabel("Hours"); 
        self.ax2.set_ylabel("kW / —")
        self.ax2.set_xticks(range(0, 26, 1))
        self.ax2.tick_params(axis='both', labelsize=8)
        self.ax2.legend(loc="best", fontsize=8)
        self.ax2.grid(True, which="both", alpha=0.3, linewidth=0.5)

        self.fig.tight_layout()
        self.canvas.draw_idle()


if __name__ == "__main__":
    app = App()
    app.mainloop()
