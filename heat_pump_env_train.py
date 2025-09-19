# heat_pump_env_train.py
"""PPO training from CSV trajectories → model zip (SB3 required).

Scenario parity with PID_controller.py:
  S0: Ideal (no noise, no quantization, no drafts)
  S1: Noisy+quant (measurement noise σ=0.02, action quant step=0.01)
  S2: Drafts at 10:00 (12 min, -5°C) and 18:00 (10 min, -6°C) → lower T_outdoor
  S3: Tariff scenario (dynamic power weight in reward: w_power_eff = 0.02*price(t))

- No dummy JSON: if SB3 is not installed, exit with error code 2.
- CSV must contain columns: T_set, T_outdoor
"""
from __future__ import annotations
import argparse, os, json, sys
from typing import List, Tuple, Dict
import numpy as np
import pandas as pd

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    import gymnasium as gym
    from gymnasium import spaces
except Exception:
    print("Stable-Baselines3 not installed; cannot train.")
    sys.exit(2)

from sensors import FirstOrderSensor

SECONDS_PER_DAY = 24 * 3600

# ----------------------- Utilities -----------------------

def hhmm_to_sec(s: str) -> int:
    hh, mm = s.split(":")
    return int(hh) * 3600 + int(mm) * 60

def price_at(t_sec: int, day_price: float, night_price: float,
             night_start: int, night_end: int) -> float:
    t = t_sec % SECONDS_PER_DAY
    if night_start <= night_end:
        is_night = night_start <= t < night_end
    else:
        is_night = (t >= night_start) or (t < night_end)
    return night_price if is_night else day_price

def scenario_config(name: str) -> Dict:
    """Mirror of PID_controller.py::scenario_config."""
    n = (name or "S0").upper()
    if n == "S0": return dict(noise=0.0, quant=0.0, drafts=[], desc="Ideal", tariff=False)
    if n == "S1": return dict(noise=0.2, quant=0.1, drafts=[], desc="Noisy+quant", tariff=False)
    if n == "S2": return dict(noise=0.0, quant=0.0,
                              drafts=[("10:00", 12, 5.0), ("18:00", 10, 6.0)],
                              desc="Drafts", tariff=False)
    if n == "S3": return dict(noise=0.0, quant=0.0, drafts=[], desc="Tariff scenario", tariff=True)
    raise ValueError(f"Unknown scenario: {name}")

def compile_drafts(drafts: List[Tuple[str, int, float]]) -> List[Tuple[int, int, float]]:
    """('HH:MM', minutes, dC) → (start_s, end_s, dC)."""
    out = []
    for hhmm, dur_min, dC in drafts:
        start = hhmm_to_sec(hhmm)
        end = start + int(dur_min) * 60
        out.append((start, end, float(dC)))
    return out

def draft_delta_at(t_sec: int, compiled: List[Tuple[int, int, float]]) -> float:
    t = t_sec % SECONDS_PER_DAY
    for start, end, dC in compiled:
        if start <= t < end:
            return dC
    return 0.0

# ----------------------- Environment -----------------------

class HeatPumpEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self,
                 csv_path: str,
                 dt_sec: int,
                 C: float,
                 U: float,
                 Q_heat_max: float,
                 w_err: float,
                 w_power_base: float,
                 w_over: float,
                 day_price: float,
                 night_price: float,
                 night_start_s: int,
                 night_end_s: int,
                 scenario: str,
                 energy_lambda: float = 0.0,     # ← λ
                 cop_nominal: float = 3.376 ):   # ← для оценки P_el             
        super().__init__()
        
        self.scenario = scenario
        self.energy_lambda = float(energy_lambda)
        self.cop_nominal  = float(cop_nominal) if cop_nominal > 1e-6 else 3.376

        # Data
        df = pd.read_csv(csv_path)
        if not {"T_set", "T_outdoor"}.issubset(df.columns):
            raise ValueError("CSV must contain T_set,T_outdoor")
        self.t_set = df["T_set"].to_numpy(np.float32)
        self.t_out_base = df["T_outdoor"].to_numpy(np.float32)
        self.N = len(self.t_set)

        # Physics
        self.dt = float(dt_sec)
        self.C = float(C)            # thermal capacity
        self.U = float(U)            # overall heat loss coefficient
        self.Q_heat_max = float(Q_heat_max)

        # Reward weights
        self.w_err = float(w_err)
        self.w_power_base = float(w_power_base)
        self.w_over = float(w_over)

        # Tariff
        self.day_price = float(day_price)
        self.night_price = float(night_price)
        self.night_start_s = int(night_start_s)
        self.night_end_s = int(night_end_s)

        # Scenario specifics (parity with PID)
        cfg = scenario_config(scenario)
        self.noise_std = float(cfg["noise"])
        self.quant_step = float(cfg["quant"])
        self.drafts = compile_drafts(cfg["drafts"])
        self.use_dyn_tariff = bool(cfg["tariff"])

        # Sensor: та же инерция/задержка, шум = noise_std из сценария
        self.sensor = FirstOrderSensor(dt=self.dt, tau_s=60.0, delay_s=30.0,
                                       sigma=self.noise_std, bias=0.0)

        # Spaces
        self.observation_space = spaces.Box(low=np.array([-50, -50, -50], np.float32),
                                            high=np.array([50, 50, 50], np.float32),
                                            dtype=np.float32)
        self.action_space = spaces.Box(low=np.array([0.0], np.float32),
                                       high=np.array([1.0], np.float32),
                                       dtype=np.float32)

        self.reset()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.i = 0
        self.t_room = float(self.t_set[0])  # start from setpoint
        self.sensor.reset(self.t_room)      # синхронизация датчика
        return self._obs(), {}

    def step(self, action):
        # Action ∈ [0,1], с возможным квантованием (S1)
        a = float(np.clip(action[0], 0.0, 1.0))
        if self.quant_step > 0.0:
            a = float(np.clip(np.round(a / self.quant_step) * self.quant_step, 0.0, 1.0))

        # Time & scenario effects
        t_set = float(self.t_set[self.i])
        t_out = float(self.t_out_base[self.i])
        t_sec = int(self.i * self.dt)

        # Drafts (S2): decrease outdoor temperature
        dC = draft_delta_at(t_sec, self.drafts) if self.drafts else 0.0
        t_out_eff = t_out - dC

        # Room physics
        Qh = a * self.Q_heat_max
        Q_loss = self.U * (self.t_room - t_out_eff)
        self.t_room += (self.dt / self.C) * (Qh - Q_loss)

        # Reward
        #abs_err = abs(self.t_room - t_set)
        deadband = 0.2
        abs_err = max(0.0, abs(self.t_room - t_set) - deadband)

        # Оценка потребляемой электрической мощности: P_el ≈ Qh / COP_nominal
        p_el_kw = (max(0.0, Qh) / 1000.0) / self.cop_nominal

        # Тарифный компонент (как было) + новый компонент λ*P_el
        power_penalty = 0.0

        if self.scenario != "S3":
            power_penalty += 0.0002 * p_el_kw
        else:
            # Только для S3 используем динамический тариф
            price = price_at(t_sec, self.day_price, self.night_price,
                            self.night_start_s, self.night_end_s)
            # Увеличиваем коэффициент для заметного эффекта
            power_penalty += (0.02 * price) * p_el_kw
        
        # Добавляем energy_lambda компонент (только для S3)
        if self.scenario == "S3":
            power_penalty += self.energy_lambda * p_el_kw

        reward = -(
            self.w_err * abs_err
            + power_penalty
            + self.w_over * max(0.0, self.t_room - (t_set + 0.25)) #0.5
        )

        self.i += 1
        done = self.i >= (self.N - 1)
        return self._obs(t_out_eff=t_out_eff), float(reward), False, done, {}

    def _obs(self, *, t_out_eff: float | None = None):
        i = min(self.i, self.N - 1)
        t_set_i = float(self.t_set[i])
        t_out_i = float(self.t_out_base[i]) if t_out_eff is None else float(t_out_eff)

        # Измерение через датчик (инерция/задержка/шум)
        t_room_meas = self.sensor.update(self.t_room)

        return np.array([t_set_i, t_room_meas, t_out_i], np.float32)

# ----------------------- Training -----------------------

def train(csv_path: str,
          scenario: str,
          timesteps: int,
          out_path: str,
          day_price: float,
          night_price: float,
          night_start: str,
          night_end: str,
          energy_weight: float = 0.0,   
          cop_nominal: float = 3.376):  
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    env = HeatPumpEnv(
        csv_path=csv_path,
        dt_sec=10,
        C=3e5,
        U=180.0,
        Q_heat_max=10000.0,
        w_err=7.0,
        w_power_base=0.0,
        w_over=0.35, #0.2
        day_price=day_price,
        night_price=night_price,
        night_start_s=hhmm_to_sec(night_start),
        night_end_s=hhmm_to_sec(night_end),
        scenario=scenario,
        energy_lambda=energy_weight,   
        cop_nominal=cop_nominal        
    )
    env = Monitor(env)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        n_steps=1024,
        batch_size=256,
        gamma=0.99,
        gae_lambda=0.95,
        learning_rate=3e-4,
        ent_coef=0.02, #0.01
    )
    model.learn(total_timesteps=int(timesteps))

    out_zip = out_path if out_path.lower().endswith(".zip") else (os.path.splitext(out_path)[0] + ".zip")
    model.save(out_zip)
    print(json.dumps({"ok": True, "out": out_zip}))
    return out_zip

# ----------------------- CLI -----------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--scenario", default="S0", choices=["S0", "S1", "S2", "S3"])
    ap.add_argument("--timesteps", type=int, default=500_000)
    ap.add_argument("--out", default="ppo_hp_from_csv.zip")
    ap.add_argument("--day-price", type=float, default=0.2573)
    ap.add_argument("--night-price", type=float, default=0.18)
    ap.add_argument("--night-start", type=str, default="22:00")
    ap.add_argument("--night-end", type=str, default="07:00")
    ap.add_argument("--energy-weight", type=float, default=0.0, help="λ: weight for P_el (kW) in reward")
    a = ap.parse_args()

    train(
        a.csv,
        a.scenario,
        a.timesteps,
        a.out,
        a.day_price,
        a.night_price,
        a.night_start,
        a.night_end,
        energy_weight=a.energy_weight
    )

if __name__ == "__main__":
    main()
