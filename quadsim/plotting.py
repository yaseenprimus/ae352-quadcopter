"""Report-quality figures (matplotlib)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# validated categorical palette (fixed order) + recessive ink/grid
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID, REF = "#1f1f1e", "#5f5e58", "#e4e3de", "#8a8983"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 11,
    "axes.labelsize": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.6, "legend.frameon": False, "figure.constrained_layout.use": True,
})


def _shade_window(ax, m):
    if m is not None:
        ax.axvspan(*m["window"], color=C[0], alpha=0.06, lw=0)


def fig_position(L, m=None, title=""):
    t, x, r = L["t"], L["x"], L["p_ref"]
    fig, axs = plt.subplots(3, 1, figsize=(7.5, 6.2), sharex=True)
    for i, (ax, lab) in enumerate(zip(axs, ["x  [m]", "y  [m]", "z (altitude)  [m]"])):
        _shade_window(ax, m)
        ax.plot(t, r[:, i], color=REF, ls="--", lw=1.2, label="reference")
        ax.plot(t, x[:, i], color=C[0], label="simulated CoM")
        ax.set_ylabel(lab)
    axs[0].legend(loc="upper right", ncol=2)
    axs[-1].set_xlabel("time  [s]")
    fig.suptitle(f"Centre-of-mass position vs time{title}", x=0.01, ha="left")
    return fig


def fig_euler(L, m=None, title=""):
    t, x = L["t"], L["x"]
    fig, axs = plt.subplots(3, 1, figsize=(7.5, 6.2), sharex=True)
    names = ["roll  φ  [deg]", "pitch  θ  [deg]", "yaw  ψ  [deg]"]
    for i, ax in enumerate(axs):
        _shade_window(ax, m)
        if i == 2:
            ax.plot(t, np.degrees(L["psi_ref"]), color=REF, ls="--", lw=1.2, label="reference")
        ax.plot(t, np.degrees(x[:, 6 + i]), color=C[0], label="simulated")
        ax.set_ylabel(names[i])
    axs[2].legend(loc="upper right", ncol=2)
    axs[-1].set_xlabel("time  [s]")
    fig.suptitle(f"Euler angles (Z-Y-X) vs time{title}", x=0.01, ha="left")
    return fig


def fig_rotors(L, title="", t_zoom=None):
    t = L["t"]
    k = slice(None) if t_zoom is None else (t >= t_zoom[0]) & (t <= t_zoom[1])
    rpm = L["x"][:, 12:16] * 60 / (2 * np.pi)
    fig, axs = plt.subplots(3, 1, figsize=(7.5, 6.6), sharex=True)
    for i in range(4):
        lab = f"rotor {i+1} ({'CCW' if i % 2 == 0 else 'CW'})"
        axs[0].plot(t[k], rpm[k, i], color=C[i], lw=1.3, label=lab)
        axs[1].plot(t[k], L["u"][k, i] * 1e3, color=C[i], lw=1.3)
        axs[2].plot(t[k], L["thrust"][k, i], color=C[i], lw=1.3)
    axs[0].set_ylabel("rotor speed  [RPM]")
    axs[1].set_ylabel("motor torque  [mN m]")
    axs[2].set_ylabel("rotor thrust  [N]")
    axs[2].axhline(L["params"].mass * 9.81 / 4, color=REF, ls="--", lw=1.0)
    axs[2].annotate("m g / 4", (t[k][-1], L["params"].mass * 9.81 / 4), color=INK2,
                    ha="right", va="bottom", fontsize=9)
    axs[0].legend(loc="lower right", ncol=2, fontsize=8.5)
    axs[-1].set_xlabel("time  [s]")
    fig.suptitle(f"Actuators: rotor speed, motor torque (control input), thrust{title}", x=0.01, ha="left")
    return fig


def fig_power(L, m=None, title=""):
    t = L["t"]
    fig, axs = plt.subplots(3, 1, figsize=(7.5, 6.0), sharex=True)
    for ax in axs:
        _shade_window(ax, m)
    axs[0].plot(t, L["P_batt"], color=C[0]); axs[0].set_ylabel("battery power  [W]")
    axs[1].plot(t, L["V_batt"], color=C[0]); axs[1].set_ylabel("pack voltage  [V]")
    axs[2].plot(t, L["soc"] * 100, color=C[0]); axs[2].set_ylabel("state of charge  [%]")
    axs[2].axhline(20, color=REF, ls="--", lw=1.0)
    axs[2].annotate("20 % reserve floor", (t[0], 20), color=INK2, va="bottom", fontsize=9)
    axs[2].set_ylim(0, 105)
    axs[-1].set_xlabel("time  [s]")
    fig.suptitle(f"Power system{title}", x=0.01, ha="left")
    return fig


def fig_hover_error(runs, title="Hover accuracy during the 2-minute window"):
    """runs: list of (label, L, metrics)."""
    fig, axs = plt.subplots(2, 1, figsize=(7.5, 5.0), sharex=True)
    for j, (lab, L, m) in enumerate(runs):
        t = L["t"]
        k = (t >= m["window"][0]) & (t <= m["window"][1])
        tt = t[k] - m["window"][0]
        axs[0].plot(tt, (L["x"][k, 2] - 1.0) * 100, color=C[j], lw=1.2, label=lab)
        d = np.linalg.norm(L["x"][k, 0:2] - L["p_ref"][k, 0:2], axis=1) * 100
        axs[1].plot(tt, d, color=C[j], lw=1.2, label=lab)
    tz, txy = runs[0][2]["tol_z"] * 100, runs[0][2]["tol_xy"] * 100
    for s in (-1, 1):
        axs[0].axhline(s * tz, color=REF, ls="--", lw=1.0)
    axs[1].axhline(txy, color=REF, ls="--", lw=1.0)
    axs[0].annotate(f"±{tz:.0f} cm tolerance", (0, tz), color=INK2, va="bottom", fontsize=9)
    axs[1].annotate(f"{txy:.0f} cm tolerance", (0, txy), color=INK2, va="bottom", fontsize=9)
    axs[0].set_ylabel("altitude error  z - 1 m  [cm]")
    axs[1].set_ylabel("horizontal drift  [cm]")
    axs[1].set_xlabel("time since start of hover window  [s]")
    axs[0].legend(loc="lower right", ncol=len(runs))
    fig.suptitle(title, x=0.01, ha="left")
    return fig


def fig_3d(L, title=""):
    x = L["x"]
    fig = plt.figure(figsize=(6.5, 5.5))
    ax = fig.add_subplot(projection="3d")
    ax.plot(x[:, 0], x[:, 1], x[:, 2], color=C[0], lw=1.2)
    ax.scatter(*x[0, 0:3], color=C[2], s=30, label="start (on ground)")
    ax.scatter(*x[-1, 0:3], color=C[1], s=30, label="end")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    lim = max(0.15, np.abs(x[:, 0:2]).max() * 1.3)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(0, 1.2)
    ax.legend(loc="upper left")
    ax.set_title(f"3-D CoM trajectory{title}", loc="left")
    return fig


def fig_recovery(L, title="Recovery from a large initial attitude upset"):
    t, x = L["t"], L["x"]
    fig, axs = plt.subplots(2, 1, figsize=(7.5, 5.0), sharex=True)
    for i, lab in enumerate(["roll φ", "pitch θ", "yaw ψ"]):
        axs[0].plot(t, np.degrees(x[:, 6 + i]), color=C[i], label=lab)
    for i, lab in enumerate(["x", "y", "z"]):
        axs[1].plot(t, x[:, i], color=C[i], label=lab)
    axs[0].set_ylabel("Euler angle  [deg]"); axs[0].legend(ncol=3, loc="upper right")
    axs[1].set_ylabel("CoM position  [m]"); axs[1].legend(ncol=3, loc="upper right")
    axs[1].set_xlabel("time  [s]")
    fig.suptitle(title, x=0.01, ha="left")
    return fig


def fig_eigs(ev, title="Closed-loop poles, linearised about hover"):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.axvline(0, color=INK2, lw=1.0)
    ax.scatter(ev.real, ev.imag, s=40, color=C[0], edgecolor="white", linewidth=1.5, zorder=3)
    ax.set_xscale("symlog", linthresh=5)
    ax.set_xlabel("Re(λ)  [1/s]   (symlog)")
    ax.set_ylabel("Im(λ)  [rad/s]")
    ax.annotate(f"slowest pole: Re = {ev.real.max():.2f} 1/s", (ev.real.max(), 0),
                xytext=(8, 12), textcoords="offset points", color=INK2, fontsize=9)
    ax.set_title(title, loc="left")
    return fig
