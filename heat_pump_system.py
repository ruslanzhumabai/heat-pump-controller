import numpy as np
from typing import Dict, Tuple

# -------------------------------
# Heat Pump class
# -------------------------------
class HeatPump:
    def __init__(self, p1_cop, p2_cop, p3_cop, p4_cop,
                 p1_p_el, p2_p_el, p3_p_el, p4_p_el,
                 p_el_ref, delta_t=10.0, cp=4200.0):
        self.p1_cop = float(p1_cop)
        self.p2_cop = float(p2_cop)
        self.p3_cop = float(p3_cop)
        self.p4_cop = float(p4_cop)
        self.p1_p_el = float(p1_p_el)
        self.p2_p_el = float(p2_p_el)
        self.p3_p_el = float(p3_p_el)
        self.p4_p_el = float(p4_p_el)
        self.p_el_ref = float(p_el_ref)
        self.delta_t = float(delta_t)
        self.cp = float(cp)

    def simulate(self, t_in: float, t_tank: float, t_amb: float, phi_el: float = 1.0) -> Dict[str, float]:
        """
        One step of heat pump calculation (without integration).
        Returns: dict {P_el, P_th, COP, T_out, m_dot}
        """
        # Simple model: supply ΔT above the tank temperature
        t_out = t_tank + self.delta_t

        # COP
        cop = (self.p1_cop * t_in + self.p2_cop * t_out +
               self.p3_cop + self.p4_cop * t_amb)

        # P_el
        p_el = phi_el * self.p_el_ref * (
            self.p1_p_el * t_in + self.p2_p_el * t_out +
            self.p3_p_el + self.p4_p_el * t_amb
        )

        # P_th
        p_th = p_el * cop

        # Mass flow in heat exchanger loop
        m_dot = abs(p_th / (self.delta_t * self.cp)) if self.delta_t > 0 else 0.0

        return {'P_el': p_el, 'P_th': p_th, 'COP': cop, 'T_out': t_out, 'm_dot': m_dot}


# -------------------------------
# Plate heat exchanger
# -------------------------------
class PlateHeatExchanger:
    def __init__(self, cp: float = 4200.0, eps_mdot: float = 1e-6):
        self.cp = float(cp)
        self.eps_mdot = float(eps_mdot)

    def simulate(self, P_th: float, m_dot: float, T_tank: float) -> Tuple[float, float]:
        """
        Returns: (Q_HX, T_ref)
        """
        m_dot_safe = max(float(m_dot), self.eps_mdot)
        T_ref = P_th / (m_dot_safe * self.cp) + T_tank
        deltaT = max(T_ref - T_tank, 0.0)
        Q_HX = m_dot_safe * self.cp * deltaT
        return Q_HX, T_ref


# -------------------------------
# Discrete delay (1/z)
# -------------------------------
class UnitDelay:
    def __init__(self, initial_value: float = 20.0):
        self.prev = float(initial_value)

    def update(self, new_value: float) -> float:
        old = self.prev
        self.prev = float(new_value)
        return old


# -------------------------------
# Thermal storage tank
# -------------------------------
class ThermalStorageTank:
    def __init__(self, initial_temp: float, M: float, cp: float = 4200.0, k_loss: float = 5.0):
        self.T = float(initial_temp)    # °C
        self.M = float(M)               # kg
        self.cp = float(cp)             # J/(kg·°C)
        self.k_loss = float(k_loss)     # W/°C

    def simulate(self, Q_in: float, mdot: float, T_rad: float, T_outdoor: float, dt: float = 60.0) -> float:
        # Heat losses through the tank shell
        Q_loss = self.k_loss * (self.T - T_outdoor)
        # Heat delivered to radiator
        Q_rad = mdot * self.cp * (self.T - T_rad)
        # Energy balance
        dT_dt = (Q_in - Q_rad - Q_loss) / (self.M * self.cp)
        self.T += dT_dt * dt
        return self.T


# -------------------------------
# Circulation pump
# -------------------------------
class CirculatingPump:
    def __init__(self, mdot_max: float):
        self.mdot_max = float(mdot_max)

    def simulate(self, ctrl: float) -> float:
        return float(ctrl) * self.mdot_max


# -------------------------------
# Radiator / heat distribution
# -------------------------------
class HeatDistribution:
    """
      dT_rad/dt = (mdot*cp*(T_tank - T_rad) - UA*(T_rad - T_room)) / C
      Q_conv     = UA*(T_rad - T_room)
    """
    def __init__(self, cp: float = 4180.0, UA_rad: float = 120.0,
                 C_rad: float = 67000.0, T_rad_init: float = 10.0):
        self.cp = float(cp)
        self.UA = float(UA_rad)
        self.C  = float(C_rad)
        self.T_rad = float(T_rad_init)

    def step(self, mdot: float, T_tank: float, T_room: float, dt: float) -> Tuple[float, float]:
        Q_flow = float(mdot) * self.cp * (float(T_tank) - self.T_rad)
        Q_conv = self.UA * (self.T_rad - float(T_room))
        dT = (Q_flow - Q_conv) / self.C
        self.T_rad += dT * float(dt)
        return Q_conv, self.T_rad


# -------------------------------
# Room
# -------------------------------
class Room:
    def __init__(self, initial_temp: float, C_room: float):
        self.T = float(initial_temp)
        self.C_room = float(C_room)

    def simulate(self, Q_conv: float, Q_loss: float, dt: float = 60.0) -> float:
        dT_dt = (float(Q_conv) - float(Q_loss)) / self.C_room
        self.T += dT_dt * float(dt)
        return self.T


# -------------------------------
# Building heat losses
# -------------------------------
class HeatLoss:
    def __init__(self, K_building: float):
        self.Q_wall = 0.42 * float(K_building)
        self.Q_ceiling = 0.25 * float(K_building)
        self.Q_window = 0.25 * float(K_building)
        self.Q_air_flow = 12.0 * float(K_building)
        self.use_window_event = False  # Disabled by default

    @staticmethod
    def window_event(t: float) -> int:
        # First: 1:00-1:15 (3600-4500 s)
        # Second: 3:00-3:15 (10800-11700 s)
        # Third: 20:00-20:15 (72000-72900 s)
        if (36000 <= t <= 36900) or (54000 <= t <= 54900) or (72000 <= t <= 72900):
            return 1
        return 0

    def simulate(self, T_room: float, T_outdoor: float, t: float) -> float:
        delta_T = float(T_room) - float(T_outdoor)
        loss = (self.Q_wall + self.Q_ceiling + self.Q_window) * delta_T
        if self.use_window_event and self.window_event(float(t)):
            loss += self.Q_air_flow
        return loss


# -------------------------------
# Full system with internal connections
# -------------------------------
class HeatPumpSystem:
    """
    HP -> (P_th,m_dot) -> PHE -> Q_HX, T_ref --[UnitDelay]--> HP.t_in
    Tank --(mdot)-> Radiator -> Room
    Room + T_outdoor -> HeatLoss -> Q_loss
    """
    def __init__(self,
                 hp: HeatPump,
                 phe: PlateHeatExchanger,
                 tank: ThermalStorageTank,
                 pump: CirculatingPump,
                 hd: HeatDistribution,
                 room: Room,
                 hl: HeatLoss,
                 initial_T_ref: float = None):
        self.hp = hp
        self.phe = phe
        self.tank = tank
        self.pump = pump
        self.hd = hd
        self.room = room
        self.hl = hl
        init_ref = float(tank.T) if initial_T_ref is None else float(initial_T_ref)
        self.delay_ref = UnitDelay(initial_value=init_ref)

    @classmethod
    def build_default(cls,
                      initial_conditions: Dict[str, float] = None,
                      system_params: Dict[str, float] = None) -> "HeatPumpSystem":
        ic = {'T_room': 20.0, 'T_tank': 20.0, 'T_outdoor': 3.0}
        if initial_conditions:
            ic.update(initial_conditions)

        sp = {'tank_mass': 500.0, 'room_capacity': 3e5,
              'building_heat_loss': 300.0, 'pump_max_flow': 0.3}
        if system_params:
            sp.update(system_params)

        hp = HeatPump(
            p1_cop = -0.005000000000001216,
            p2_cop = 0.0023300000000003682,
            p3_cop = 3.375999999999995,
            p4_cop = 0.15200000000001837,
            p1_p_el = 0.0019999999999999775,
            p2_p_el = -0.0023000000000000186,
            p3_p_el = 1.735000000000021,
            p4_p_el = -0.10400000000000098,
            p_el_ref = 3240.0
        )

        phe  = PlateHeatExchanger()
        tank = ThermalStorageTank(ic['T_tank'], sp['tank_mass'])
        pump = CirculatingPump(sp['pump_max_flow'])
        hd   = HeatDistribution()
        room = Room(ic['T_room'], sp['room_capacity'])
        hl   = HeatLoss(sp['building_heat_loss'])

        return cls(hp, phe, tank, pump, hd, room, hl, initial_T_ref=ic['T_tank'])

    def step(self, phi_el: float, T_outdoor: float, dt: float, t: float) -> Dict[str, float]:
        # 1) HP uses previous T_ref as t_in
        hp_out = self.hp.simulate(
            t_in=self.delay_ref.prev,
            t_tank=self.tank.T,
            t_amb=T_outdoor,
            phi_el=phi_el
        )

        # 2) Plate heat exchanger
        Q_HX, T_ref = self.phe.simulate(hp_out['P_th'], hp_out['m_dot'], self.tank.T)

        # 3) Update delay
        self.delay_ref.update(T_ref)

        # 4) Radiator loop pump
        mdot_rad = self.pump.simulate(1.0)

        # 5) Radiator
        Q_conv, T_rad = self.hd.step(mdot_rad, self.tank.T, self.room.T, dt)

        # 6) Building heat losses
        Q_loss = self.hl.simulate(self.room.T, T_outdoor, t)

        # 7) Update tank and room
        self.tank.simulate(Q_in=Q_HX, mdot=mdot_rad, T_rad=T_rad, T_outdoor=T_outdoor, dt=dt)
        self.room.simulate(Q_conv=Q_conv, Q_loss=Q_loss, dt=dt)

        return {
            'T_room': self.room.T,
            'T_tank': self.tank.T,
            'P_el':   hp_out['P_el'],
            'P_th':   hp_out['P_th'],
            'COP':    hp_out['COP'],
            'm_dot':  hp_out['m_dot'],
            'Q_conv': Q_conv,
            'T_rad':  T_rad,
            'T_ref':  T_ref,
        }
