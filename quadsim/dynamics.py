r"""
6-DOF rigid-body + rotor + battery equations of motion  (ER1, ER2).

State vector  x  (17 entries)
-----------------------------
  x[0:3]   p      = [x, y, z]           CoM position in N              [m]
  x[3:6]   v      = [vx, vy, vz]        CoM velocity in N              [m/s]
  x[6:9]   eta    = [phi, theta, psi]   Z-Y-X Euler angles (roll, pitch, yaw) [rad]
  x[9:12]  w      = [p, q, r]           body angular velocity in B     [rad/s]
  x[12:16] Omega  = [O1..O4]            rotor speed magnitudes         [rad/s]
  x[16]    q_used                       charge drawn from battery      [C]

Input  u = [tau_m1 .. tau_m4]  motor shaft torques [N m]  (the ONLY control input)

Equations of motion
-------------------
  R = Rz(psi) Ry(theta) Rx(phi)                          (B -> N)

  p_dot     = v
  m v_dot   = R [0, 0, sum T_i]^T - m g e3 + F_drag + F_ground
  eta_dot   = W(phi, theta) w
  J w_dot   = tau_T - (sum s_i tau_m,i) e3 - w x (J w + h_r) + M_ground
  Jr O_i_dot = tau_m,i - Q_i(O_i)
  q_used_dot = I_batt

with
  T_i   = C_T(n_i) rho n_i^2 D^4,   Q_i = C_P(n_i)/(2 pi) rho n_i^2 D^5,  n_i = O_i / 2 pi
  tau_T = sum r_i x (T_i e3)          (roll/pitch torque from differential thrust)
  h_r   = Jr (sum s_i O_i) e3         (rotor angular momentum -> gyroscopic coupling)
  F_drag = -1/2 rho CdA |v - v_wind| (v - v_wind)

The yaw term -(sum s_i tau_m,i) e3 is the motor reaction torque on the frame.
In steady state tau_m,i = Q_i and it reduces to the familiar -sum s_i Q_i.
It comes from writing angular momentum balance for body + rotors and
substituting the rotor equation (see README, "Derivation of the yaw term").
"""
import numpy as np

from .params import G, RHO, QuadParams

# state slices
P, V, EUL, W, OM, QC = slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12), slice(12, 16), 16
NX = 17
E3 = np.array([0.0, 0.0, 1.0])


def rotation_matrix(phi, theta, psi):
    """Body->inertial rotation, Z-Y-X (yaw-pitch-roll) sequence."""
    cf, sf = np.cos(phi), np.sin(phi)
    ct, st = np.cos(theta), np.sin(theta)
    cp, sp = np.cos(psi), np.sin(psi)
    return np.array([
        [cp * ct, cp * st * sf - sp * cf, cp * st * cf + sp * sf],
        [sp * ct, sp * st * sf + cp * cf, sp * st * cf - cp * sf],
        [-st,     ct * sf,                ct * cf],
    ])


def euler_rate_matrix(phi, theta):
    """W such that [phi_dot, theta_dot, psi_dot] = W [p, q, r]. Singular at theta = +-90 deg."""
    cf, sf = np.cos(phi), np.sin(phi)
    ct, tt = np.cos(theta), np.tan(theta)
    return np.array([
        [1.0, sf * tt, cf * tt],
        [0.0, cf,      -sf],
        [0.0, sf / ct, cf / ct],
    ])


def rot_to_euler(R):
    """Inverse of rotation_matrix (Z-Y-X)."""
    theta = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))
    phi = np.arctan2(R[2, 1], R[2, 2])
    psi = np.arctan2(R[1, 0], R[0, 0])
    return np.array([phi, theta, psi])


class QuadDynamics:
    """Plant model. `deriv(t, x, u)` returns x_dot; `outputs(...)` returns logged extras."""

    def __init__(self, params: QuadParams = None, wind=None, enable_ground=True,
                 enable_drag=True, mass_scale=1.0, inertia_scale=1.0):
        self.P = params or QuadParams()
        # plant may differ from what the controller assumes (robustness studies)
        self.m = self.P.mass * mass_scale
        self.J = self.P.J * inertia_scale
        self.Jinv = np.linalg.inv(self.J)
        self.wind = wind if wind is not None else (lambda t: np.zeros(3))
        self.enable_ground = enable_ground
        self.enable_drag = enable_drag

    # -------------------------------------------------------------- helpers
    def soc(self, q_used):
        return 1.0 - q_used / (self.P.capacity_Ah * 3600.0)

    def clip_motor_torque(self, u, Omega, q_used):
        """Physical actuator envelope: -tau_brake <= tau_m <= tau_max(Omega, V_bus).
        Negative torque = active braking (BLHeli_32 'damped light' / complementary PWM),
        limited to the same current limit; braking current is fed back (regenerated)."""
        V_bus = self.P.battery_ocv(self.soc(q_used))
        tau_brake = self.P.Kt * self.P.I_max * (Omega > 1.0)
        return np.clip(u, -tau_brake, self.P.motor_torque_limit(Omega, V_bus))

    def electrical(self, u, Omega, q_used):
        """Motor currents, battery current and power (DC motor + ESC + avionics)."""
        Pm = self.P
        I_m = u / Pm.Kt + Pm.I_noload * (Omega > 1.0)
        V_m = I_m * Pm.R_winding + Pm.Kt * Omega          # terminal voltage seen by motor
        P_motor_in = np.sum(V_m * I_m)
        P_batt = P_motor_in / Pm.eta_esc + Pm.P_avionics
        V_oc = Pm.battery_ocv(self.soc(q_used))
        # terminal voltage with internal resistance: V = Voc - I R,  P = V I  -> quadratic
        disc = V_oc**2 - 4.0 * Pm.R_internal * P_batt
        I_b = (V_oc - np.sqrt(max(disc, 0.0))) / (2.0 * Pm.R_internal)
        return I_m, I_b, P_batt, V_oc - I_b * Pm.R_internal

    # ----------------------------------------------------------- equations
    def deriv(self, t, x, u):
        Pm = self.P
        phi, theta, psi = x[EUL]
        v = x[V]
        w = x[W]
        Om = np.maximum(x[OM], 0.0)
        R = rotation_matrix(phi, theta, psi)

        u = self.clip_motor_torque(u, Om, x[QC])

        # rotor forces & torques
        T = Pm.thrust(Om)                         # (4,)
        Q = Pm.prop_torque(Om)                    # (4,)
        F_thrust_B = np.array([0.0, 0.0, T.sum()])
        tau_T = np.cross(Pm.r_rotor, np.outer(T, E3)).sum(axis=0)
        tau_react = -np.dot(Pm.spin, u) * E3
        h_r = Pm.J_rotor * np.dot(Pm.spin, Om) * E3

        # environment
        F = R @ F_thrust_B - self.m * G * E3
        if self.enable_drag:
            v_rel = v - self.wind(t)
            F += -0.5 * RHO * Pm.CdA * np.linalg.norm(v_rel) * v_rel
        M_ground = np.zeros(3)
        if self.enable_ground and x[2] < 0.0:
            z, vz = x[2], v[2]
            Fn = max(-Pm.k_ground * z - Pm.c_ground * vz, 0.0)
            vxy = v[:2]
            # smoothed Coulomb friction (tanh) so RK4 stays well behaved
            Ff = -Pm.mu_ground * Fn * np.tanh(vxy / 0.05)
            F += np.array([Ff[0], Ff[1], Fn])
            # landing gear keeps the frame level while resting on the ground
            k_rot, c_rot = 5.0, 0.5
            M_ground[:2] = (-k_rot * x[6:8] - c_rot * w[:2]) * min(Fn / (self.m * G), 1.0)
            M_ground[2] = -c_rot * w[2] * min(Fn / (self.m * G), 1.0)

        xdot = np.empty(NX)
        xdot[P] = v
        xdot[V] = F / self.m
        xdot[EUL] = euler_rate_matrix(phi, theta) @ w
        xdot[W] = self.Jinv @ (tau_T + tau_react + M_ground - np.cross(w, self.J @ w + h_r))
        xdot[OM] = (u - Q) / Pm.J_rotor
        _, I_b, _, _ = self.electrical(u, Om, x[QC])
        xdot[QC] = I_b
        return xdot

    def outputs(self, t, x, u):
        """Quantities worth logging (not integrated)."""
        Om = np.maximum(x[OM], 0.0)
        u_c = self.clip_motor_torque(u, Om, x[QC])
        I_m, I_b, P_b, V_t = self.electrical(u_c, Om, x[QC])
        return dict(tau_m=u_c, thrust=self.P.thrust(Om), I_motor=I_m, I_batt=I_b,
                    P_batt=P_b, V_batt=V_t, soc=self.soc(x[QC]))


def rk4_step(f, t, x, u, dt):
    k1 = f(t, x, u)
    k2 = f(t + dt / 2, x + dt / 2 * k1, u)
    k3 = f(t + dt / 2, x + dt / 2 * k2, u)
    k4 = f(t + dt, x + dt * k3, u)
    return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
