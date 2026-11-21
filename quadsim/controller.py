r"""
Flight controller: cascaded position -> attitude -> rotor-speed loops.

    reference (p_d, v_d, a_d, psi_d)
        |
  [1] position PID  -> desired force F_d (inertial)        ~ 2 rad/s bandwidth
        |               thrust  T_c = F_d . (R e3)
        |               desired attitude R_d from F_d, psi_d
  [2] geometric attitude PD on SO(3) -> body torques tau_c  ~ 12 rad/s
        |
  [3] mixer (allocation matrix inverse) -> rotor thrusts f_i -> speeds O_i,d
        |
  [4] rotor-speed loop -> MOTOR TORQUES tau_m,i  (the plant input, ER2)  ~ 60 rad/s

Loop [2] is the Lee-Leok-McClamroch geometric controller (IEEE CDC 2010).
It is singularity-free, so the same code handles the 90 deg yaw in goal 3.

The controller only uses the *nominal* model (hover-fit kT, kQ, nominal m, J).
The plant uses the full measured C_T(n), C_P(n) tables, drag, ground, and can
be given a different mass/inertia -> the integrator has real work to do.
"""
import numpy as np

from .dynamics import EUL, OM, P, V, W, rotation_matrix
from .params import G, QuadParams


def vee(S):
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def pid_triple_pole(wn):
    """Gains placing all three closed-loop poles of the PID-on-double-integrator at s = -wn.
    (s + wn)^3 = s^3 + 3wn s^2 + 3wn^2 s + wn^3  ->  Kd = 3wn, Kp = 3wn^2, Ki = wn^3."""
    return 3 * wn**2, 3 * wn, wn**3


class Allocator:
    """Maps [T, tau_x, tau_y, tau_z] <-> rotor thrusts f (4,)."""

    def __init__(self, P: QuadParams):
        c = P.kQ / P.kT                                # yaw torque per newton of thrust
        x, y = P.r_rotor[:, 0], P.r_rotor[:, 1]
        self.A = np.vstack([np.ones(4), y, -x, -P.spin * c])
        self.Ainv = np.linalg.inv(self.A)

    @staticmethod
    def _max_scale(f0, df, f_min, f_max):
        """Largest s in [0, 1] with f_min <= f0 + s*df <= f_max (elementwise)."""
        s = 1.0
        for a, d in zip(f0, df):
            if d > 1e-12:
                s = min(s, (f_max - a) / d)
            elif d < -1e-12:
                s = min(s, (f_min - a) / d)
        return max(s, 0.0)

    def thrusts(self, T, tau, f_min, f_max):
        """Prioritised allocation:  thrust  >  roll/pitch  >  yaw.
        f = f_T + beta * f_rp + alpha * f_yaw, with beta, alpha in [0, 1] chosen as large
        as the rotor thrust limits allow. Yaw is the weakest axis (drag torque only)
        and the least safety-critical, so it is the first to be scaled back."""
        f_T = self.Ainv @ np.array([T, 0.0, 0.0, 0.0])
        f_T = np.clip(f_T, f_min, f_max)
        f_rp = self.Ainv @ np.array([0.0, tau[0], tau[1], 0.0])
        f_y = self.Ainv @ np.array([0.0, 0.0, 0.0, tau[2]])
        beta = self._max_scale(f_T, f_rp, f_min, f_max)
        f = f_T + beta * f_rp
        alpha = self._max_scale(f, f_y, f_min, f_max)
        self.last_scales = (beta, alpha)
        return np.clip(f + alpha * f_y, f_min, f_max)


class Controller:
    def __init__(self, params: QuadParams = None, rate_hz=500.0,
                 wn_xy=1.4, wn_z=2.0, wn_att=12.0, zeta_att=0.9, wn_yaw=5.0,
                 k_rotor=60.0, max_tilt_deg=30.0, i_limit=0.5):
        self.P = params or QuadParams()
        self.dt = 1.0 / rate_hz
        Pm = self.P
        kp_xy, kd_xy, ki_xy = pid_triple_pole(wn_xy)
        kp_z, kd_z, ki_z = pid_triple_pole(wn_z)
        self.Kp = np.diag([kp_xy, kp_xy, kp_z])
        self.Kd = np.diag([kd_xy, kd_xy, kd_z])
        self.Ki = np.diag([ki_xy, ki_xy, ki_z])
        Jd = np.diag(Pm.J)
        wn = np.array([wn_att, wn_att, wn_yaw])
        self.KR = Jd * wn**2
        self.Kw = Jd * 2 * zeta_att * wn
        self.k_rotor = k_rotor
        self.tan_tilt = np.tan(np.radians(max_tilt_deg))
        self.i_limit = i_limit
        self.alloc = Allocator(Pm)
        # thrust envelope per rotor used by the mixer (keep 5 % headroom each side)
        Tmax, _ = Pm.max_thrust_per_rotor(Pm.battery_ocv(0.2))
        self.f_min, self.f_max = 0.02 * Tmax, 0.95 * Tmax
        self.reset()

    def reset(self):
        self.e_int = np.zeros(3)
        self.armed = False
        self.log = {}

    # ------------------------------------------------------------------
    def compute(self, t, x, ref, dt=None):
        """One controller update. x is the *measured* state. Returns motor torques (4,)."""
        dt = self.dt if dt is None else dt
        Pm = self.P
        m, J = Pm.mass, Pm.J
        p, v, w, Om = x[P], x[V], x[W], x[OM]
        R = rotation_matrix(*x[EUL])

        if not ref.get("armed", True):          # motors off (on the ground, pre-arm)
            self.log = dict(T_c=0.0, tau_c=np.zeros(3), Om_d=np.zeros(4), eR=np.zeros(3))
            return np.zeros(4)

        # ---------------- [1] position loop -----------------------------------
        e_p = p - ref["p"]
        e_v = v - ref["v"]
        self.e_int = np.clip(self.e_int + e_p * dt, -self.i_limit, self.i_limit)
        a_c = ref["a"] - self.Kp @ e_p - self.Kd @ e_v - self.Ki @ self.e_int
        F_d = m * (a_c + G * E3)
        F_d[2] = max(F_d[2], 0.2 * m * G)                      # never command inverted flight
        h = np.linalg.norm(F_d[:2])                            # tilt limit
        if h > F_d[2] * self.tan_tilt:
            F_d[:2] *= F_d[2] * self.tan_tilt / h

        # desired attitude: b3 along F_d, heading psi_d
        b3 = F_d / np.linalg.norm(F_d)
        b1c = np.array([np.cos(ref["psi"]), np.sin(ref["psi"]), 0.0])
        b2 = np.cross(b3, b1c); b2 /= np.linalg.norm(b2)
        b1 = np.cross(b2, b3)
        R_d = np.column_stack([b1, b2, b3])
        T_c = float(F_d @ (R @ E3))

        # ---------------- [2] geometric attitude loop ------------------------
        e_R = 0.5 * vee(R_d.T @ R - R.T @ R_d)
        w_d = np.array([0.0, 0.0, ref.get("psi_rate", 0.0)])   # feed-forward yaw rate
        e_w = w - R.T @ R_d @ w_d
        tau_c = -self.KR * e_R - self.Kw * e_w + np.cross(w, J @ w)

        # ---------------- [3] mixer ------------------------------------------
        f = self.alloc.thrusts(T_c, tau_c, self.f_min, self.f_max)
        Om_d = np.sqrt(f / Pm.kT)

        # ---------------- [4] rotor-speed loop -> motor torque ---------------
        tau_m = Pm.kQ * Om_d**2 + Pm.J_rotor * self.k_rotor * (Om_d - Om)

        self.log = dict(T_c=T_c, tau_c=tau_c, Om_d=Om_d, eR=e_R)
        return tau_m


E3 = np.array([0.0, 0.0, 1.0])
