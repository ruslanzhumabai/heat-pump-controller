# sensors.py
from collections import deque
import numpy as np

class FirstOrderSensor:
    """
    Инерционный датчик 1-го порядка с транспортной задержкой и шумом.
      tau_s   — постоянная времени датчика (сек)
      delay_s — транспортная задержка (сек)
      sigma   — СКО шума измерения (в тех же единицах, °C)
      bias    — постоянное смещение (°C)
    """
    def __init__(self, dt: float, tau_s: float = 60.0, delay_s: float = 30.0,
                 sigma: float = 0.0, bias: float = 0.0):
        self.dt = float(dt)
        self.tau = max(1e-6, float(tau_s))
        self.alpha = self.dt / self.tau
        self.sigma = float(sigma)
        self.bias = float(bias)
        self.x = None
        dlen = max(1, int(round(float(delay_s) / self.dt)))
        self.buf = deque([0.0] * dlen, maxlen=dlen)

    def reset(self, init_value: float | None = None):
        self.x = None if init_value is None else float(init_value)
        if self.x is None:
            base = 0.0
        else:
            base = self.x
        for i in range(len(self.buf)):
            self.buf[i] = base

    def update(self, true_value: float) -> float:
        # Инерция 1-го порядка
        tv = float(true_value)
        if self.x is None:
            self.x = tv
        else:
            self.x = self.x + self.alpha * (tv - self.x)

        # Задержка
        self.buf.append(self.x)
        delayed = self.buf[0]

        # Шум + смещение
        meas = delayed + (np.random.normal(0.0, self.sigma) if self.sigma > 0.0 else 0.0) + self.bias
        return float(meas)
