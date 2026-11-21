"""
AE352 Performance Goal 1 - hover 1 m above ground for 2 minutes.

Runs three cases and writes figures + metrics to results/goal1/:
  A. nominal       : ideal sensors, still air, plant == controller model
  B. disturbed     : 1.6 m/s mean wind + turbulence + 3 m/s discrete gust,
                     IMU/flow/rangefinder noise + attitude bias,
                     +8 % unmodelled mass, +10 % inertia error
  C. upset recovery: released at 1 m with 25 deg roll, -20 deg pitch, 30 deg yaw
                     and 1 rad/s body rates (shows large-angle nonlinear stability)

Usage:  python scripts/run_goal1_hover.py [--fast]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from quadsim import plotting as qp                                  # noqa: E402
from quadsim.analysis import (closed_loop_eigs, format_metrics,      # noqa: E402
                              hover_metrics, momentum_theory_check)
from quadsim.controller import Controller                            # noqa: E402
from quadsim.dynamics import QuadDynamics                            # noqa: E402
from quadsim.environment import Sensors, Wind                        # noqa: E402
from quadsim.params import BOM, QuadParams, total_mass               # noqa: E402
from quadsim.simulate import simulate                                # noqa: E402
from quadsim.trajectory import Segment, SegmentTrajectory, hover_mission  # noqa: E402

OUT = ROOT / "results" / "goal1"


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    qp.plt.close(fig)


def main(fast=False):
    OUT.mkdir(parents=True, exist_ok=True)
    P = QuadParams()
    HOVER = 120.0
    SETTLE = 3.0                                  # s after reaching 1 m before the clock starts
    traj = hover_mission(z_hover=1.0)
    t0 = traj.t_hover_start + SETTLE
    T_END = t0 + HOVER + 2.0
    if fast:
        HOVER, T_END = 20.0, t0 + 22.0

    report = []
    report.append("AE352 GOAL 1 - HOVER AT 1 m FOR 2 MIN\n")
    report.append(P.summary())
    report.append(f"  (mass from BOM: {total_mass():.3f} kg, within 0.1-10 kg -> ER4 OK)\n")

    mt = momentum_theory_check(P)
    report.append("Momentum-theory sanity check (per rotor, hover):")
    report.append(f"  thrust {mt['T_rotor']:.3f} N, disk loading {mt['disk_loading']:.1f} N/m^2, "
                  f"induced velocity {mt['v_induced']:.2f} m/s")
    report.append(f"  ideal power {mt['P_ideal']:.2f} W, measured-prop shaft power {mt['P_shaft']:.2f} W, "
                  f"figure of merit {mt['FM']:.3f}\n")

    ev, res = closed_loop_eigs(P)
    report.append(f"Linearised closed loop at hover: 19 poles, max Re = {ev.real.max():.3f} 1/s "
                  f"({'STABLE' if ev.real.max() < 0 else 'UNSTABLE'})\n")
    save(qp.fig_eigs(ev), "eigenvalues")

    # ---------------- A: nominal ------------------------------------------
    print("Case A: nominal hover")
    LA = simulate(traj, T_END, QuadDynamics(P), Controller(P))
    mA = hover_metrics(LA, t0, HOVER)
    report.append(format_metrics("Case A - nominal", mA))

    # ---------------- B: disturbed ----------------------------------------
    print("Case B: disturbed hover")
    wind = Wind(mean=(1.5, 0.5, 0.0), turb_amp=0.6, gust_amp=3.0, gust_t0=t0 + 50.0,
                gust_len=3.0, gust_dir=(1.0, 1.0, 0.0))
    plantB = QuadDynamics(P, wind=wind, mass_scale=1.08, inertia_scale=1.10)
    LB = simulate(traj, T_END, plantB, Controller(P), sensors=Sensors())
    mB = hover_metrics(LB, t0, HOVER)
    report.append(format_metrics("Case B - wind + gust + sensor noise + 8% mass / 10% inertia error", mB))

    # ---------------- C: upset recovery -----------------------------------
    print("Case C: attitude-upset recovery")
    x0 = np.zeros(17)
    x0[2] = 1.0
    x0[6:9] = np.radians([25.0, -20.0, 30.0])
    x0[9:12] = [1.0, -1.0, 0.5]
    x0[12:16] = P.hover_speed()
    hold = SegmentTrajectory([Segment(0.0, 1.0, [0, 0, 1.0], [0, 0, 1.0])])
    LC = simulate(hold, 10.0, QuadDynamics(P), Controller(P), x0=x0)
    tilt = np.degrees(np.arccos(np.cos(LC["x"][:, 6]) * np.cos(LC["x"][:, 7])))
    k_set = np.where(tilt > 2.0)[0]
    t_set = LC["t"][k_set[-1]] if k_set.size else 0.0
    zmin = LC["x"][:, 2].min()
    report.append("=== Case C - upset recovery ===")
    report.append(f"  initial tilt {tilt[0]:.1f} deg -> within 2 deg after {t_set:.2f} s; "
                  f"min altitude {zmin:.3f} m (never touches ground: {zmin > 0})")

    # ---------------- figures ---------------------------------------------
    save(qp.fig_position(LA, mA, " - case A nominal"), "A_position")
    save(qp.fig_euler(LA, mA, " - case A nominal"), "A_euler")
    save(qp.fig_rotors(LA, " - case A, takeoff", t_zoom=(0, 12)), "A_rotors_takeoff")
    save(qp.fig_power(LA, mA, " - case A nominal"), "A_power")
    save(qp.fig_3d(LA, " - case A"), "A_3d")
    save(qp.fig_position(LB, mB, " - case B disturbed"), "B_position")
    save(qp.fig_euler(LB, mB, " - case B disturbed"), "B_euler")
    save(qp.fig_rotors(LB, " - case B disturbed"), "B_rotors")
    save(qp.fig_power(LB, mB, " - case B disturbed"), "B_power")
    save(qp.fig_3d(LB, " - case B"), "B_3d")
    save(qp.fig_hover_error([("A nominal", LA, mA), ("B disturbed", LB, mB)]), "AB_hover_error")
    save(qp.fig_recovery(LC), "C_recovery")

    # ---------------- data exports ----------------------------------------
    for tag, L in (("A", LA), ("B", LB), ("C", LC)):
        k = slice(None, None, 10)    # 10 Hz CSV for the report / teammates
        cols = np.column_stack([L["t"][k], L["x"][k, :12], np.degrees(L["x"][k, 6:9]),
                                L["x"][k, 12:16] * 60 / (2 * np.pi), L["u"][k], L["thrust"][k],
                                L["P_batt"][k], L["soc"][k]])
        hdr = ("t,x,y,z,vx,vy,vz,phi,theta,psi,p,q,r,phi_deg,theta_deg,psi_deg,"
               "rpm1,rpm2,rpm3,rpm4,tau1,tau2,tau3,tau4,T1,T2,T3,T4,P_batt,soc")
        np.savetxt(OUT / f"{tag}_timeseries.csv", cols, delimiter=",", header=hdr, comments="", fmt="%.6g")

    with open(OUT / "bom.csv", "w") as f:
        f.write("role,part,qty,unit_mass_g,total_mass_g,note\n")
        for p in BOM:
            f.write(f"{p.role},\"{p.part}\",{p.qty},{p.unit_mass*1e3:.1f},{p.mass*1e3:.1f},{p.note}\n")
        f.write(f"TOTAL,,,,{total_mass()*1e3:.1f},\n")

    clean = lambda m: {k: (float(v) if np.isscalar(v) else [float(a) for a in v]) for k, v in m.items()}
    json.dump(dict(A=clean(mA), B=clean(mB), eig_max_real=float(ev.real.max()),
                   FM=float(mt["FM"]), C_settle_s=float(t_set)), open(OUT / "metrics.json", "w"), indent=2)

    text = "\n".join(report)
    (OUT / "summary.txt").write_text(text + "\n")
    print("\n" + text)
    return mA, mB


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="20 s hover window for quick checks")
    main(**vars(ap.parse_args()))
