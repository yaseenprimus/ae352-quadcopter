"""
Requirement checks, hover metrics, momentum-theory sanity check and
linearised closed-loop stability (eigenvalues) at hover.
"""
import numpy as np

from .controller import Controller
from .dynamics import QuadDynamics
from .params import G, RHO, QuadParams


# ---------------------------------------------------------------------------
def hover_metrics(L, t_start, duration=120.0, z_ref=1.0, tol_z=0.05, tol_xy=0.10):
    t, x = L["t"], L["x"]
    k = (t >= t_start) & (t <= t_start + duration + 1e-9)
    P = L["params"]
    z_err = x[k, 2] - z_ref
    xy_err = np.linalg.norm(x[k, 0:2] - L["p_ref"][k, 0:2], axis=1)
    tilt = np.degrees(np.arccos(np.cos(x[k, 6]) * np.cos(x[k, 7])))
    E_Wh = np.trapezoid(L["P_batt"], t) / 3600.0
    usable_Wh = P.capacity_Ah * P.n_cells * 3.7 * P.usable_fraction
    P_mean = L["P_batt"][k].mean()
    Om_max_rpm = L["x"][:, 12:16].max() * 60 / (2 * np.pi)
    m = dict(
        window=(t[k][0], t[k][-1]),
        window_len=t[k][-1] - t[k][0],
        z_mean=x[k, 2].mean(),
        z_rms_err=np.sqrt(np.mean(z_err**2)),
        z_max_err=np.abs(z_err).max(),
        xy_rms_err=np.sqrt(np.mean(xy_err**2)),
        xy_max_err=xy_err.max(),
        tilt_max_deg=tilt.max(),
        yaw_max_deg=np.degrees(np.abs(x[k, 8]).max()),
        P_mean_W=P_mean,
        E_used_Wh=E_Wh,
        soc_end=L["soc"][-1],
        soc_min_allowed=1 - P.usable_fraction,
        I_motor_max=L["I_motor"].max(),
        rpm_max=Om_max_rpm,
        endurance_min=usable_Wh / P_mean * 60,
    )
    m["pass_z"] = m["z_max_err"] <= tol_z
    m["pass_xy"] = m["xy_max_err"] <= tol_xy
    m["pass_duration"] = m["window_len"] >= duration - 1e-6
    m["pass_battery"] = m["soc_end"] > m["soc_min_allowed"]
    m["pass_current"] = m["I_motor_max"] <= P.I_max + 1e-9
    m["PASS"] = all(m[k] for k in ("pass_z", "pass_xy", "pass_duration", "pass_battery", "pass_current"))
    m["tol_z"], m["tol_xy"] = tol_z, tol_xy
    return m


def format_metrics(name, m):
    ok = lambda b: "PASS" if b else "FAIL"
    return "\n".join([
        f"=== {name} ===",
        f"  hover window              : {m['window'][0]:.1f} s -> {m['window'][1]:.1f} s  ({m['window_len']:.1f} s)  [{ok(m['pass_duration'])}]",
        f"  mean altitude             : {m['z_mean']:.4f} m",
        f"  altitude error  RMS / max : {m['z_rms_err']*100:.3f} / {m['z_max_err']*100:.3f} cm   (tol {m['tol_z']*100:.0f} cm) [{ok(m['pass_z'])}]",
        f"  horizontal drift RMS / max: {m['xy_rms_err']*100:.3f} / {m['xy_max_err']*100:.3f} cm  (tol {m['tol_xy']*100:.0f} cm) [{ok(m['pass_xy'])}]",
        f"  max tilt                  : {m['tilt_max_deg']:.3f} deg",
        f"  mean battery power        : {m['P_mean_W']:.1f} W",
        f"  energy used (whole run)   : {m['E_used_Wh']:.2f} Wh",
        f"  final state of charge     : {m['soc_end']*100:.1f} %  (floor {m['soc_min_allowed']*100:.0f} %) [{ok(m['pass_battery'])}]",
        f"  peak motor current        : {m['I_motor_max']:.2f} A  (limit {15:.0f} A) [{ok(m['pass_current'])}]",
        f"  peak rotor speed          : {m['rpm_max']:.0f} RPM",
        f"  predicted hover endurance : {m['endurance_min']:.1f} min (to 20 % SoC)",
        f"  GOAL 1 OVERALL            : {ok(m['PASS'])}",
    ])


# ---------------------------------------------------------------------------
def momentum_theory_check(P: QuadParams):
    """Compare measured-prop hover power with ideal (actuator-disk) power.
    Ideal induced power per rotor: P_i = T^(3/2) / sqrt(2 rho A).
    Figure of merit FM = P_ideal / P_shaft  (good small props: 0.5-0.7)."""
    Om = P.hover_speed()
    T = P.thrust(Om)
    A = np.pi * (P.prop_diameter / 2) ** 2
    P_ideal = T**1.5 / np.sqrt(2 * RHO * A)
    P_shaft = P.prop_torque(Om) * Om
    v_i = np.sqrt(T / (2 * RHO * A))
    return dict(T_rotor=T, disk_loading=T / A, v_induced=v_i, P_ideal=P_ideal,
                P_shaft=P_shaft, FM=P_ideal / P_shaft)


# ---------------------------------------------------------------------------
def closed_loop_eigs(P: QuadParams = None, z0=1.0, eps=1e-6):
    """Numerically linearise plant + controller (continuous-time idealisation of the
    500 Hz loop) about hover and return the eigenvalues of the 19x19 Jacobian.
    Augmented state: 16 mechanical states + 3 position integrators."""
    P = P or QuadParams()
    plant = QuadDynamics(P, enable_ground=False, enable_drag=False)
    ctrl = Controller(P)
    ref = dict(p=np.array([0, 0, z0]), v=np.zeros(3), a=np.zeros(3), psi=0.0, psi_rate=0.0, armed=True)
    x_eq = np.zeros(17)
    x_eq[2] = z0
    x_eq[12:16] = P.hover_speed()

    def f(zz):
        x = np.concatenate([zz[:16], [0.0]])
        ctrl.e_int = zz[16:19].copy()
        u = ctrl.compute(0.0, x, ref, dt=0.0)       # dt=0 -> integrator not advanced here
        xd = plant.deriv(0.0, x, u)[:16]
        return np.concatenate([xd, x[0:3] - ref["p"]])

    # find the exact equilibrium integrator value (absorbs kT-fit mismatch)
    z_eq = np.concatenate([x_eq[:16], np.zeros(3)])
    for _ in range(30):                              # Newton on the full equilibrium
        F = f(z_eq)
        Jm = np.column_stack([(f(z_eq + eps * e) - f(z_eq - eps * e)) / (2 * eps)
                              for e in np.eye(19)])
        z_eq = z_eq - np.linalg.lstsq(Jm, F, rcond=None)[0]
    Jm = np.column_stack([(f(z_eq + eps * e) - f(z_eq - eps * e)) / (2 * eps) for e in np.eye(19)])
    return np.linalg.eigvals(Jm), np.max(np.abs(f(z_eq)))
