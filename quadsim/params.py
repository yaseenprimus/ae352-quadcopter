r"""
Physical parameters of the quadcopter digital twin.

Every number here traces back to an off-the-shelf part (ER4) or to a stated,
documented estimate. Values marked [VERIFY] are nominal datasheet / typical
values that the Procurement & QC lead should confirm against the exact SKU
the team lists in the "Reality Check" bill of materials.

Frame convention (used everywhere in this package)
--------------------------------------------------
Inertial frame  N : x-East, y-North, z-Up  (gravity = -g * z_hat)
Body frame      B : x-forward, y-left, z-up (FLU), origin at the CoM
Configuration     : "X" quad, rotors on the diagonals at 45 deg to x_B

        front (+x_B)
     R2 (CW)   R1 (CCW)          R1 = (+a, -a)  front-right,  spins CCW (s=+1)
          \     /                R2 = (+a, +a)  front-left,   spins CW  (s=-1)
           \   /                 R3 = (-a, +a)  back-left,    spins CCW (s=+1)
     +y_B   [CoM]                R4 = (-a, -a)  back-right,   spins CW  (s=-1)
           /   \
          /     \                s_i = +1 means rotor angular velocity points +z_B
     R3 (CCW)  R4 (CW)                 (counter-clockwise seen from above)
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

G = 9.81          # m/s^2
RHO = 1.225       # kg/m^3, ISA sea level (Champaign is ~230 m; <3% difference)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# ---------------------------------------------------------------------------
# Bill of materials -> mass budget  (ER4: 0.1 kg < m < 10 kg)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Part:
    role: str
    part: str
    unit_mass: float  # kg
    qty: int
    note: str = ""

    @property
    def mass(self) -> float:
        return self.unit_mass * self.qty


BOM = [
    Part("Frame", "DJI Flame Wheel F450 (450 mm wheelbase, incl. PDB)", 0.282, 1, "DJI spec"),
    Part("Motor", "DJI 2212/920KV brushless outrunner", 0.056, 4, "[VERIFY]"),
    Part("Propeller", "APC 10x4.7 SF (2x CW 'P', 2x CCW)", 0.014, 4, "[VERIFY]"),
    Part("ESC", "20 A BLHeli_32 ESC w/ RPM telemetry (bidirectional DShot)", 0.025, 4, "[VERIFY]"),
    Part("Battery", "3S 2200 mAh 30C LiPo (11.1 V nominal, 24.4 Wh)", 0.188, 1, "[VERIFY]"),
    Part("Flight controller", "Holybro Pixhawk 6C Mini", 0.040, 1, "[VERIFY]"),
    Part("Height/flow sensor", "Optical flow + ToF rangefinder module", 0.010, 1, "[VERIFY]"),
    Part("GPS/compass", "u-blox M10 GPS + compass module", 0.032, 1, "[VERIFY]"),
    Part("Power module", "Current/voltage sense power module", 0.020, 1, "[VERIFY]"),
    Part("Receiver", "2.4 GHz RC receiver", 0.010, 1, "[VERIFY]"),
    Part("Hardware", "Wiring, connectors, screws, straps", 0.050, 1, "estimate"),
]


def total_mass(bom=BOM) -> float:
    return float(sum(p.mass for p in bom))


# ---------------------------------------------------------------------------
# Propeller aerodynamics - measured UIUC static data (APC 10x4.7 SF)
#   T = C_T(n) * rho * n^2 * D^4          n in rev/s
#   P = C_P(n) * rho * n^3 * D^5,  Q = P / (2 pi n) = C_P/(2 pi) * rho n^2 D^5
# ---------------------------------------------------------------------------
def load_prop_table(fname="apcsf_10x4.7_static_kt0835.txt"):
    arr = np.loadtxt(DATA_DIR / fname, comments="#", skiprows=4)
    return arr[:, 0], arr[:, 1], arr[:, 2]   # RPM, CT, CP


@dataclass
class QuadParams:
    # --- geometry ---------------------------------------------------------
    wheelbase: float = 0.450            # m, motor-to-motor diagonal (F450)
    prop_diameter: float = 0.254        # m, 10 in

    # --- rotor / motor (DJI 2212 920KV) -------------------------------------
    KV: float = 920.0                   # rpm/V
    R_winding: float = 0.12             # ohm   [VERIFY]
    I_noload: float = 0.4               # A     [VERIFY]
    I_max: float = 15.0                 # A, continuous ESC/motor limit [VERIFY]
    J_rotor: float = field(default=None)  # kg m^2, computed below if None
    eta_esc: float = 0.95               # ESC electrical efficiency

    # --- battery (3S LiPo) ------------------------------------------------
    n_cells: int = 3
    capacity_Ah: float = 2.2
    R_internal: float = 0.030           # ohm, whole pack [VERIFY]
    usable_fraction: float = 0.80       # never discharge below 20 % SoC
    P_avionics: float = 3.0             # W, FC + sensors + receiver

    # --- airframe aero ----------------------------------------------------
    CdA: float = 0.035                  # m^2, body drag area (estimate)

    # --- ground contact (penalty model, environment only) ------------------
    k_ground: float = 3.0e3             # N/m
    c_ground: float = 1.2e2             # N s/m
    mu_ground: float = 0.6              # Coulomb-like friction (smoothed)

    def __post_init__(self):
        self.mass = total_mass()
        self.arm = self.wheelbase / 2.0                 # CoM -> motor axis
        a = self.arm / np.sqrt(2.0)                     # x/y offset in X config
        # rotor positions in B (rows) and spin directions
        self.r_rotor = np.array([[+a, -a, 0.0],
                                 [+a, +a, 0.0],
                                 [-a, +a, 0.0],
                                 [-a, -a, 0.0]])
        self.spin = np.array([+1.0, -1.0, +1.0, -1.0])

        # motor constants (SI): Kt [N m/A] == Ke [V s/rad]
        self.Kt = 60.0 / (2.0 * np.pi * self.KV)

        # propeller table
        self.prop_rpm, self.prop_CT, self.prop_CP = load_prop_table()

        # rotor inertia: prop as a slender bar + motor bell as a thin ring
        if self.J_rotor is None:
            m_prop = next(p.unit_mass for p in BOM if p.role == "Propeller")
            m_bell, r_bell = 0.020, 0.014                 # rotating bell (estimate)
            self.J_rotor = m_prop * self.prop_diameter**2 / 12.0 + m_bell * r_bell**2

        self.J = self._inertia_tensor()
        self.Jinv = np.linalg.inv(self.J)

        # constant-coefficient fits at hover (what the flight controller "knows")
        Om_h = self.hover_speed()
        self.kT = self.thrust(Om_h) / Om_h**2           # T = kT * Omega^2
        self.kQ = self.prop_torque(Om_h) / Om_h**2      # Q = kQ * Omega^2

    # ------------------------------------------------------------------ props
    def _coeffs(self, Omega):
        rpm = np.abs(Omega) * 60.0 / (2.0 * np.pi)
        CT = np.interp(rpm, self.prop_rpm, self.prop_CT)   # clamps at table ends
        CP = np.interp(rpm, self.prop_rpm, self.prop_CP)
        return CT, CP

    def thrust(self, Omega):
        """Thrust [N] of one rotor at angular speed Omega [rad/s] (measured C_T)."""
        CT, _ = self._coeffs(Omega)
        n = Omega / (2.0 * np.pi)
        return CT * RHO * n * np.abs(n) * self.prop_diameter**4

    def prop_torque(self, Omega):
        """Aerodynamic drag torque [N m] on one rotor (opposes its spin)."""
        _, CP = self._coeffs(Omega)
        n = Omega / (2.0 * np.pi)
        return CP / (2.0 * np.pi) * RHO * n * np.abs(n) * self.prop_diameter**5

    def hover_speed(self):
        """Rotor speed [rad/s] at which 4 rotors carry the weight (Newton solve)."""
        T_req = self.mass * G / 4.0
        Om = 400.0
        for _ in range(50):
            f = self.thrust(Om) - T_req
            df = (self.thrust(Om + 1e-3) - self.thrust(Om - 1e-3)) / 2e-3
            Om -= f / df
        return float(Om)

    # ------------------------------------------------------------- inertia
    def _inertia_tensor(self):
        """Point-mass/box estimate of J about the CoM, in B."""
        J = np.zeros((3, 3))
        # masses that sit at the motor positions (motor + prop + ESC on arm)
        m_tip = sum(p.unit_mass for p in BOM if p.role in ("Motor", "Propeller", "ESC"))
        for r in self.r_rotor:
            J += m_tip * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
        # arms: 4 slender rods from centre to motor (approx 60 % of frame mass)
        m_arm = 0.6 * BOM[0].mass / 4.0
        L = self.arm
        for r in self.r_rotor:
            u = r / np.linalg.norm(r)
            Irod = m_arm * L**2 / 3.0
            J += Irod * (np.eye(3) - np.outer(u, u))
        # central hub: everything else as a solid box 0.15 x 0.15 x 0.07 m
        m_hub = self.mass - 4 * m_tip - 4 * m_arm
        bx, by, bz = 0.15, 0.15, 0.07
        J += m_hub / 12.0 * np.diag([by**2 + bz**2, bx**2 + bz**2, bx**2 + by**2])
        return J

    # ------------------------------------------------------------- battery
    def battery_ocv(self, soc):
        """Open-circuit voltage [V] vs state of charge (linear LiPo approx 3.6-4.2 V/cell)."""
        soc = np.clip(soc, 0.0, 1.0)
        return self.n_cells * (3.6 + 0.6 * soc)

    def motor_torque_limit(self, Omega, V_bus):
        """Max shaft torque the motor can make at speed Omega with bus voltage V_bus.

        DC-motor torque-speed line, clipped by the current limit:
            I_avail = min(I_max, (V_bus - Ke*Omega)/R)
            tau_max = Kt * (I_avail - I_noload)
        """
        I_volt = (V_bus - self.Kt * Omega) / self.R_winding
        I_av = np.minimum(self.I_max, I_volt)
        return np.maximum(self.Kt * (I_av - self.I_noload), 0.0)

    def max_thrust_per_rotor(self, V_bus=None):
        V_bus = self.battery_ocv(1.0) if V_bus is None else V_bus
        Om = self.hover_speed()
        for _ in range(60):   # find Omega where prop torque = available torque
            g = self.prop_torque(Om) - self.motor_torque_limit(Om, V_bus)
            dg = (self.prop_torque(Om + 1e-2) - self.motor_torque_limit(Om + 1e-2, V_bus) - g) / 1e-2
            Om -= g / dg
        return float(self.thrust(Om)), float(Om)

    def summary(self) -> str:
        Om_h = self.hover_speed()
        Tmax, Om_max = self.max_thrust_per_rotor()
        lines = [
            f"mass                    m   = {self.mass:.3f} kg",
            f"inertia diag            J   = [{self.J[0,0]:.4e}, {self.J[1,1]:.4e}, {self.J[2,2]:.4e}] kg m^2",
            f"arm length              L   = {self.arm:.3f} m",
            f"rotor inertia           Jr  = {self.J_rotor:.3e} kg m^2",
            f"hover rotor speed       Om_h= {Om_h:.1f} rad/s ({Om_h*60/2/np.pi:.0f} RPM)",
            f"kT (hover fit)              = {self.kT:.4e} N s^2",
            f"kQ (hover fit)              = {self.kQ:.4e} N m s^2",
            f"max thrust / rotor          = {Tmax:.2f} N at {Om_max*60/2/np.pi:.0f} RPM",
            f"thrust-to-weight            = {4*Tmax/(self.mass*G):.2f}",
            f"Kt = Ke                     = {self.Kt:.5f} N m/A",
        ]
        return "\n".join(lines)


if __name__ == "__main__":
    P = QuadParams()
    print(P.summary())
    for p in BOM:
        print(f"{p.role:20s} {p.qty} x {p.unit_mass*1000:6.1f} g  {p.part}")
