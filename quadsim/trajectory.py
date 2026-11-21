"""
Reference trajectories.  Every trajectory is a callable  ref = traj(t)  returning

    {"p": (3,), "v": (3,), "a": (3,), "psi": float, "psi_rate": float, "armed": bool}

Segments use quintic (minimum-jerk) blends: zero velocity AND acceleration at both
ends, so the commanded motion never asks for a step in thrust or attitude.
The same machinery is built to be reused for goals 2 (circle) and 3 (waypoints).
"""
import numpy as np


def min_jerk(s):
    """Normalised quintic: returns (sigma, dsigma/ds, d2sigma/ds2) for s in [0, 1]."""
    s = np.clip(s, 0.0, 1.0)
    sig = 10 * s**3 - 15 * s**4 + 6 * s**5
    dsig = 30 * s**2 - 60 * s**3 + 30 * s**4
    ddsig = 60 * s - 180 * s**2 + 120 * s**3
    return sig, dsig, ddsig


class Segment:
    """Straight min-jerk move from (p0, psi0) to (p1, psi1) over [t0, t0 + T]."""

    def __init__(self, t0, T, p0, p1, psi0=0.0, psi1=None):
        self.t0, self.T = t0, T
        self.p0, self.p1 = np.asarray(p0, float), np.asarray(p1, float)
        self.psi0 = psi0
        self.psi1 = psi0 if psi1 is None else psi1

    @property
    def t1(self):
        return self.t0 + self.T

    def __call__(self, t):
        s = (t - self.t0) / self.T
        sig, ds, dds = min_jerk(s)
        dp = self.p1 - self.p0
        dpsi = self.psi1 - self.psi0
        return dict(p=self.p0 + sig * dp, v=ds / self.T * dp, a=dds / self.T**2 * dp,
                    psi=self.psi0 + sig * dpsi, psi_rate=ds / self.T * dpsi, armed=True)


class SegmentTrajectory:
    """Chain of Segments; holds the final point after the last one."""

    def __init__(self, segments, t_arm=0.0):
        self.segments = segments
        self.t_arm = t_arm

    def __call__(self, t):
        if t < self.t_arm:
            seg = self.segments[0]
            r = seg(seg.t0)
            r["armed"] = False
            return r
        for seg in self.segments:
            if t <= seg.t1:
                return seg(max(t, seg.t0))
        return self.segments[-1](self.segments[-1].t1)


def hover_mission(z_hover=1.0, t_arm=0.5, t_takeoff=1.0, climb_time=4.0, p_xy=(0.0, 0.0)):
    """Performance goal 1: start on the ground, climb to z_hover, then hold."""
    x0, y0 = p_xy
    climb = Segment(t_takeoff, climb_time, [x0, y0, 0.0], [x0, y0, z_hover])
    pad = Segment(t_arm, t_takeoff - t_arm, [x0, y0, 0.0], [x0, y0, 0.0])   # spin-up on pad
    traj = SegmentTrajectory([pad, climb], t_arm=t_arm)
    traj.t_hover_start = climb.t1
    traj.z_hover = z_hover
    return traj
