# docs_window.py
from __future__ import annotations
import tkinter as tk
from tkinter import ttk

DOC_TEXT = r"""HEAT PUMP SYSTEM — concise equations (algorithm adapted from hplib; library not used directly)
----------------------------------------------------------------------------------------------

Signal flow (per timestep):
  HeatPump → (P_th, m_dot) → PlateHeatExchanger → (Q_HX, T_ref) → UnitDelay → HeatPump.t_in
  ThermalStorageTank → (via pump) Radiator → Room
  Room + OutdoorTemp → HeatLoss → Q_loss

1) HeatPump  — algorithm adapted from hplib
   t_out = T_tank + ΔT
   COP   = p1_cop*t_in + p2_cop*t_out + p3_cop + p4_cop*t_amb
   P_el  = φ_el * P_ref * (p1_p_el*t_in + p2_p_el*t_out + p3_p_el + p4_p_el*t_amb)
   P_th  = P_el * COP
   m_dot = | P_th / (ΔT * c_p) |   (ΔT>0 else 0)

2) PlateHeatExchanger (PHE) — static mixing/transfer
   T_ref = P_th / (m_dot * c_p) + T_tank
   Q_HX  = m_dot * c_p * max(T_ref - T_tank, 0)

3) UnitDelay — one-sample delay (reference feedback)
   y[k] = x[k-1]        --> HeatPump.t_in := T_ref from previous step

4) ThermalStorageTank — energy balance
   Q_loss = k_loss * (T - T_outdoor)
   Q_rad  = m_dot * c_p * (T - T_rad)
   dT/dt  = (Q_in - Q_rad - Q_loss) / (M * c_p)
   Discrete update:  T ← T + (dT/dt)*dt

5) CirculatingPump — fixed characteristic (used as constant in sim)
   m_dot = ctrl * m_dot_max     (ctrl = 1.0 during runs)

6) HeatDistribution (Radiator) — node temperature & convection
   dT_rad/dt = [ m_dot*c_p*(T_tank - T_rad) - U*A*(T_rad - T_room) ] / C
   Q_conv    = U*A*(T_rad - T_room)
   Discrete:  T_rad ← T_rad + (dT_rad/dt)*dt

7) Room — indoor air lumped-capacitance
   dT_room/dt = (Q_conv - Q_loss) / C_room
   Discrete:    T_room ← T_room + (dT_room/dt)*dt

8) HeatLoss — building envelope + infiltration event
   Base loss:   (Q_wall + Q_ceiling + Q_window) * (T_room - T_outdoor)
   Infiltration: + Q_air_flow  if window_event(t) else 0
   Hence:       Q_loss = envelope_loss + infiltration

9) HeatPumpSystem.step(...) — one simulation step
   - Use UnitDelay(T_ref_prev) → HeatPump(t_in, T_tank, T_amb, φ_el) → {P_el, P_th, COP, m_dot}
   - PHE(P_th, m_dot, T_tank) → Q_HX, T_ref;  delay.update(T_ref)
   - Pump → m_dot_rad
   - Radiator(m_dot_rad, T_tank, T_room, dt) → Q_conv, T_rad
   - HeatLoss(T_room, T_outdoor, t) → Q_loss
   - Tank(Q_in=Q_HX, mdot=m_dot_rad, T_rad, T_outdoor, dt) → T_tank
   - Room(Q_conv, Q_loss, dt) → T_room
   - Return: T_room, T_tank, P_el, P_th, COP, m_dot, Q_conv, T_rad, T_ref

Units: SI (W, J, kg, °C). Time step dt in seconds.
"""

def open_docs_window(parent: tk.Tk | tk.Toplevel) -> None:
    """Open a movable window with concise equations (English)."""
    win = tk.Toplevel(parent)
    win.title("Heat pump model — equations & blocks")
    win.geometry("860x640")
    win.transient(parent)

    frm = ttk.Frame(win); frm.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

    # Header
    top = ttk.Frame(frm); top.pack(fill=tk.X, pady=(0, 6))
    ttk.Label(top, text="Model Overview (equations)", font=("Segoe UI", 11, "bold")).pack(side=tk.LEFT)
    ttk.Button(top, text="Close", command=win.destroy).pack(side=tk.RIGHT)

    # Scrollable text
    body = ttk.Frame(frm); body.pack(fill=tk.BOTH, expand=True)
    txt = tk.Text(body, wrap="word", font=("Consolas", 10))
    ysb = ttk.Scrollbar(body, orient="vertical", command=txt.yview)
    txt.configure(yscrollcommand=ysb.set)
    txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    ysb.pack(side=tk.RIGHT, fill=tk.Y)

    txt.insert("1.0", DOC_TEXT)
    txt.mark_set("insert", "1.0")
    txt.focus_set()
