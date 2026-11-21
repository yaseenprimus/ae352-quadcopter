"""
3-D animation of takeoff + hover in wind (first 15 s of case B).
Writes results/goal1/takeoff.mp4  (needs ffmpeg on PATH).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib                                                       # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402
from matplotlib.animation import FFMpegWriter                           # noqa: E402

from quadsim.controller import Controller                               # noqa: E402
from quadsim.dynamics import QuadDynamics, rotation_matrix              # noqa: E402
from quadsim.environment import Sensors, Wind                           # noqa: E402
from quadsim.params import QuadParams                                   # noqa: E402
from quadsim.plotting import C, INK2                                    # noqa: E402
from quadsim.simulate import simulate                                   # noqa: E402
from quadsim.trajectory import hover_mission                            # noqa: E402

FPS, T = 25, 15.0


def main():
    P = QuadParams()
    wind = Wind(mean=(1.5, 0.5, 0.0), turb_amp=0.6, gust_amp=3.0, gust_t0=9.0, gust_dir=(1, 1, 0))
    L = simulate(hover_mission(), T, QuadDynamics(P, wind=wind, mass_scale=1.08, inertia_scale=1.1),
                 Controller(P), sensors=Sensors(), log_hz=FPS)
    th = np.linspace(0, 2 * np.pi, 24)
    rp = P.prop_diameter / 2
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(projection="3d")
    out = ROOT / "results" / "goal1" / "takeoff.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = FFMpegWriter(fps=FPS, bitrate=2400)
    with writer.saving(fig, str(out), dpi=110):
        for k in range(len(L["t"])):
            ax.cla()
            x = L["x"][k]
            R = rotation_matrix(*x[6:9])
            c = x[0:3]
            ax.plot(L["x"][:k + 1, 0], L["x"][:k + 1, 1], L["x"][:k + 1, 2], color=INK2, lw=0.8)
            for i, r in enumerate(P.r_rotor):
                tip = c + R @ r
                ax.plot(*np.c_[c, tip], color="#333333", lw=2.5)
                ring = np.array([tip + R @ (rp * np.array([np.cos(a), np.sin(a), 0])) for a in th])
                ax.plot(ring[:, 0], ring[:, 1], ring[:, 2], color=C[i], lw=1.5)
            ax.quiver(*c, *(R @ [0.25, 0, 0]), color=C[1], lw=1.5)      # nose direction
            ax.set_xlim(-0.6, 0.6); ax.set_ylim(-0.6, 0.6); ax.set_zlim(0, 1.3)
            ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
            w = L["wind"][k]
            ax.set_title(f"t = {L['t'][k]:5.2f} s   z = {x[2]:.3f} m   wind = {np.linalg.norm(w):.1f} m/s",
                         loc="left", fontsize=10)
            writer.grab_frame()
    print("wrote", out)


if __name__ == "__main__":
    main()
