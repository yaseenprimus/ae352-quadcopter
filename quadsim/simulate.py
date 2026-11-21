"""
Fixed-step simulator.

  * plant integrated with classical RK4 at dt_plant (default 1 kHz)
  * controller runs at its own rate (default 500 Hz) with zero-order hold,
    exactly like a real flight controller's main loop
  * results logged at log_hz
"""
import time

import numpy as np

from .controller import Controller
from .dynamics import NX, QuadDynamics, rk4_step
from .params import QuadParams


def initial_state_on_ground(params: QuadParams, xy=(0.0, 0.0), psi=0.0):
    x = np.zeros(NX)
    x[0:2] = xy
    x[2] = -params.mass * 9.81 / params.k_ground      # static spring compression
    x[8] = psi
    return x


def simulate(traj, t_final, plant: QuadDynamics = None, ctrl: Controller = None,
             x0=None, sensors=None, dt_plant=1e-3, log_hz=100.0, verbose=True):
    plant = plant or QuadDynamics()
    ctrl = ctrl or Controller(plant.P)
    ctrl.reset()
    x = initial_state_on_ground(plant.P) if x0 is None else np.array(x0, float)

    n_steps = int(round(t_final / dt_plant))
    ctrl_every = max(1, int(round(ctrl.dt / dt_plant)))
    log_every = max(1, int(round(1.0 / log_hz / dt_plant)))
    n_log = n_steps // log_every + 1

    L = {k: np.zeros((n_log, d)) for k, d in
         dict(x=NX, u=4, thrust=4, I_motor=4, p_ref=3, v_ref=3, Om_d=4, wind=3,
              tau_c=3, eR=3).items()}
    for k in ("t", "psi_ref", "T_c", "I_batt", "P_batt", "V_batt", "soc"):
        L[k] = np.zeros(n_log)

    u = np.zeros(4)
    ref = traj(0.0)
    tic = time.time()
    j = 0
    for i in range(n_steps + 1):
        t = i * dt_plant
        if i % ctrl_every == 0:
            ref = traj(t)
            x_meas = sensors(x) if sensors is not None else x
            u = ctrl.compute(t, x_meas, ref, dt=ctrl_every * dt_plant)
        if i % log_every == 0 and j < n_log:
            out = plant.outputs(t, x, u)
            L["t"][j] = t
            L["x"][j] = x
            L["u"][j] = out["tau_m"]
            L["thrust"][j] = out["thrust"]
            L["I_motor"][j] = out["I_motor"]
            L["I_batt"][j] = out["I_batt"]
            L["P_batt"][j] = out["P_batt"]
            L["V_batt"][j] = out["V_batt"]
            L["soc"][j] = out["soc"]
            L["p_ref"][j] = ref["p"]
            L["v_ref"][j] = ref["v"]
            L["psi_ref"][j] = ref["psi"]
            L["wind"][j] = plant.wind(t)
            lg = ctrl.log
            L["T_c"][j] = lg.get("T_c", 0.0)
            L["tau_c"][j] = lg.get("tau_c", np.zeros(3))
            L["Om_d"][j] = lg.get("Om_d", np.zeros(4))
            L["eR"][j] = lg.get("eR", np.zeros(3))
            j += 1
        if i < n_steps:
            x = rk4_step(plant.deriv, t, x, u, dt_plant)
            if not np.all(np.isfinite(x)):
                raise FloatingPointError(f"state diverged at t = {t:.3f} s")
    for k in L:
        L[k] = L[k][:j]
    if verbose:
        print(f"  simulated {t_final:.0f} s in {time.time() - tic:.1f} s wall time")
    L["params"] = plant.P
    return L
