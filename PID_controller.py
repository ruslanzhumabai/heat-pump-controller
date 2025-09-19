"""Daily PID simulation → CSV with metrics & plots (no GUI).

Args added:
  --Kp --Ki --Kd          : PID gains (defaults keep your original values)
  --setpoint-mode         : single|five|default
  --sp1 [--sp2 --sp3 --sp4 --sp5] : setpoints for chosen mode
  (five blocks fixed: 00–06, 06–10, 10–16, 16–22, 22–24)
"""
from __future__ import annotations
import argparse, os, sys, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
from heat_pump_system import HeatPumpSystem
from sensors import FirstOrderSensor

SECONDS_PER_DAY = 24*3600

class PIDController:
    def __init__(self, Kp, Ki, Kd, setpoint, min_out=0.0, max_out=1.0, dt=1.0):
        import numpy as _np
        self.np = _np
        self.Kp = float(Kp); self.Ki=float(Ki); self.Kd=float(Kd)
        self.setpoint = float(setpoint); self.min_out=float(min_out); self.max_out=float(max_out); self.dt=float(dt)
        self.integral=0.0; self.prev_error=0.0
    def step(self, current_value: float) -> float:
        error = self.setpoint - float(current_value)
        self.integral += error * self.dt
        derivative = (error - self.prev_error) / self.dt if self.dt > 0 else 0.0
        output = self.Kp*error + self.Ki*self.integral + self.Kd*derivative
        output = float(self.np.clip(output, self.min_out, self.max_out))
        self.prev_error = error
        return output

def hhmm_to_sec(s: str) -> int:
    hh,mm = s.split(":"); return int(hh)*3600+int(mm)*60

def price_at(t_sec: int, day_price: float, night_price: float, night_start: int, night_end: int) -> float:
    t = t_sec % SECONDS_PER_DAY
    if night_start <= night_end: is_night = night_start <= t < night_end
    else:                         is_night = (t >= night_start) or (t < night_end)
    return night_price if is_night else day_price

def compute_cost(power_W: np.ndarray, dt_s: float, day_price: float, night_price: float, night_start: int, night_end: int) -> float:
    cost = 0.0
    for i, pW in enumerate(power_W):
        t = int(i * dt_s)
        kWh = max(0.0, float(pW)) / 1000.0 * (dt_s / 3600.0)
        cost += kWh * price_at(t, day_price, night_price, night_start, night_end)
    return float(cost)

def scenario_config(name: str) -> Dict:
    n = (name or "S0").upper()
    if n == "S0": return dict(noise=0.0, quant=0.0, drafts=[], desc="Ideal")
    if n == "S1": return dict(noise=0.2, quant=0.1, drafts=[], desc="Noisy+quant")
    if n == "S2": return dict(noise=0.0, quant=0.0, drafts=[], use_window_event=True, desc="Drafts")
    if n == "S3": return dict(noise=0.0, quant=0.0, drafts=[], desc="Tariff scenario")
    raise ValueError(f"Unknown scenario: {name}")

def draft_delta_at(t_sec: int, drafts: List[Tuple[str,int,float]]) -> float:
    for hhmm, dur_min, dC in drafts:
        start = hhmm_to_sec(hhmm)
        if start <= (t_sec % SECONDS_PER_DAY) < start + dur_min*60:
            return float(dC)
    return 0.0

def setpoint_fn(mode: str, sp1: float, sp2: float|None=None, sp3: float|None=None, sp4: float|None=None, sp5: float|None=None):
    """Return function t->T_set according to selected mode."""
    m = (mode or "default").lower()
    if m == "single":
        s1 = float(sp1)
        return lambda t: s1
    if m == "five":
        s = [float(sp1), float(sp2), float(sp3), float(sp4), float(sp5)]
        def _sp(tsec):
            h = tsec/3600.0
            if h < 6: return s[0]
            if h <10: return s[1]
            if h <16: return s[2]
            if h <22: return s[4]
            return s[4]
        return _sp
    def _default(t):
        if t < 14400: return 20.0
        elif t < 25200: return 22.0
        elif t < 46800: return 20.0
        elif t < 57600: return 22.0
        elif t < 68400: return 17.0
        elif t < 79200: return 20.0
        else: return 22.0
    return _default

def run_pid_sim(scenario: str, csv_out: str, day_price: float, night_price: float,
                night_start: str, night_end: str, Kp: float, Ki: float, Kd: float,
                setpoint_mode: str, sp_values: list[float], plot: bool=True) -> Dict:
    DT = 10.0; N = int(SECONDS_PER_DAY/DT)
    cfg = scenario_config(scenario)
    n_std = float(cfg["noise"]); q_step=float(cfg["quant"])
    use_window_event = cfg.get("use_window_event", False)

    system = HeatPumpSystem.build_default(
        {"T_room":20.0,"T_tank":20.0,"T_outdoor":3.0},
        {"tank_mass":500.0,"room_capacity":3e5,"building_heat_loss":300.0,"pump_max_flow":0.3}
    )
    
    # Устанавливаем флаг использования события окна
    system.hl.use_window_event = use_window_event

    pid = PIDController(Kp=Kp, Ki=Ki, Kd=Kd, setpoint=20.0, dt=DT)
    sensor = FirstOrderSensor(dt=DT, tau_s=120.0, delay_s=10.0, sigma=n_std, bias=0.2)
    sensor.reset(system.room.T)

    sp_fn = setpoint_fn(setpoint_mode, *sp_values)
    time_s = np.arange(N)*DT
    T_outdoor_base = 5*np.sin(7.27e-5*time_s - 1.57)+3

    rec = {"time_s":time_s.copy(), "hour":(time_s/3600.0).astype(float),
           "T_set":np.zeros(N), "T_room":np.zeros(N), "T_tank":np.zeros(N),
           "T_outdoor":np.zeros(N), "T_outdoor_real":np.zeros(N),
           "phi_el":np.zeros(N), "COP":np.zeros(N),
           "P_el_W":np.zeros(N), "P_th_W":np.zeros(N)}
    night_start_s = hhmm_to_sec(night_start); night_end_s = hhmm_to_sec(night_end)

    for i in range(N):
        t = int(i*DT)
        T_set = float(sp_fn(t))
        pid.setpoint = T_set

        T_true = system.room.T
        T_meas = sensor.update(T_true)
        phi = pid.step(T_meas)
        if q_step > 0:
            phi = float(np.clip(round(phi/q_step)*q_step, 0.0, 1.0))

        Tout = T_outdoor_base[i]
        dC = draft_delta_at(t, cfg["drafts"]) if cfg.get("drafts") else 0.0
        Tout_eff = Tout - dC

        out = system.step(phi_el=phi, T_outdoor=Tout_eff, dt=DT, t=t)
        rec["T_set"][i]=T_set; rec["T_room"][i]=out["T_room"]
        rec["T_tank"][i]=out["T_tank"]
        rec["T_outdoor"][i]=Tout_eff
        rec["T_outdoor_real"][i]=Tout
        rec["phi_el"][i]=phi; rec["COP"][i]=out["COP"]
        rec["P_el_W"][i]=out["P_el"]; rec["P_th_W"][i]=out["P_th"]

    energy_kWh = float(np.sum(np.clip(rec["P_el_W"],0,None))/1000.0*(DT/3600.0))
    mae = float(np.mean(np.abs(rec["T_room"]-rec["T_set"])))
    cost_gbp = compute_cost(rec["P_el_W"], DT, day_price, night_price, night_start_s, night_end_s)

    os.makedirs(os.path.dirname(csv_out) or ".", exist_ok=True)
    pd.DataFrame(rec).to_csv(csv_out, index=False)

    print(json.dumps({"energy_kWh": round(energy_kWh,3), "cost_gbp": round(cost_gbp,2),
                      "MAE": round(mae,3), "csv": csv_out}))
    if plot:
        th = rec["hour"]
        plt.figure(figsize=(14,8))
        plt.plot(th, rec["T_set"],"--", lw=1.0, label="T_set")
        plt.plot(th, rec["T_room"], lw=1.0, label="T_room")
        plt.plot(th, rec["T_outdoor"], lw=1.0, label="T_outdoor")
        plt.ylabel("\u00b0C"); plt.xlabel("Hours"); plt.title(f"PID — Temperatures ({scenario})")
        plt.grid(True); plt.legend(); plt.tight_layout()
        plt.figure(figsize=(14,6))
        plt.plot(th, rec["P_el_W"]/1000.0, lw=1.0, label="P_el (kW)")
        plt.plot(th, rec["COP"], lw=1.0, label="COP"); plt.grid(True); plt.legend(); plt.tight_layout()
        plt.show()
    return {"energy_kWh": energy_kWh, "cost_gbp": cost_gbp, "MAE": mae, "csv": csv_out}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="S0", choices=["S0","S1","S2","S3"])
    ap.add_argument("--csv-out", default=os.path.join("outputs","pid_results.csv"))
    ap.add_argument("--day-price", type=float, default=0.2573)
    ap.add_argument("--night-price", type=float, default=0.18)
    ap.add_argument("--night-start", type=str, default="22:00")
    ap.add_argument("--night-end", type=str, default="07:00")
    ap.add_argument("--Kp", type=float, default=0.45)
    ap.add_argument("--Ki", type=float, default=0.000001)
    ap.add_argument("--Kd", type=float, default=50.0)
    ap.add_argument("--setpoint-mode", choices=["single","five","default"], default="default")
    ap.add_argument("--sp1", type=float, default=20.0)
    ap.add_argument("--sp2", type=float, default=22.0)
    ap.add_argument("--sp3", type=float, default=20.0)
    ap.add_argument("--sp4", type=float, default=17.0)
    ap.add_argument("--sp5", type=float, default=22.0)
    ap.add_argument("--no-plot", action="store_true")

    a = ap.parse_args()

    sp_vals = [a.sp1]
    if a.setpoint_mode == "five":
        sp_vals = [a.sp1, a.sp2, a.sp3, a.sp4, a.sp5]

    run_pid_sim(
        scenario=a.scenario, csv_out=a.csv_out, day_price=a.day_price, night_price=a.night_price,
        night_start=a.night_start, night_end=a.night_end,
        Kp=a.Kp, Ki=a.Ki, Kd=a.Kd,
        setpoint_mode=a.setpoint_mode, sp_values=sp_vals, plot=not a.no_plot
    )

if __name__ == "__main__":
    main()