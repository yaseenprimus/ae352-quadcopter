"""
Disturbances and sensor models for robustness testing.

Wind:  steady wind + multi-sine turbulence + one discrete "1-cosine" gust
       (the 1-cos gust shape is the standard discrete-gust form in FAR 25.341 / MIL-F-8785C).
Sensors: additive Gaussian noise + constant bias, sampled at the controller rate.
         Default sigmas are typical of a Pixhawk-class IMU fused with optical flow
         and a ToF rangefinder indoors.
"""
import numpy as np


class Wind:
    def __init__(self, mean=(0.0, 0.0, 0.0), turb_amp=0.0, gust_amp=0.0,
                 gust_t0=60.0, gust_len=3.0, gust_dir=(1.0, 0.0, 0.0), seed=0):
        rng = np.random.default_rng(seed)
        self.mean = np.asarray(mean, float)
        self.turb_amp = turb_amp
        # 6 incommensurate sinusoids per axis between 0.05 and 1.5 Hz
        self.freqs = rng.uniform(0.05, 1.5, size=(3, 6)) * 2 * np.pi
        self.phases = rng.uniform(0, 2 * np.pi, size=(3, 6))
        self.amps = rng.uniform(0.5, 1.0, size=(3, 6))
        self.amps /= np.sqrt((self.amps**2).sum(axis=1, keepdims=True) / 2)  # unit RMS per axis
        self.amps[2] *= 0.3                                                  # weaker vertical gusts
        self.gust_amp, self.gust_t0, self.gust_len = gust_amp, gust_t0, gust_len
        d = np.asarray(gust_dir, float)
        self.gust_dir = d / np.linalg.norm(d)

    def __call__(self, t):
        w = self.mean.copy()
        if self.turb_amp:
            w += self.turb_amp * (self.amps * np.sin(self.freqs * t + self.phases)).sum(axis=1)
        if self.gust_amp and self.gust_t0 <= t <= self.gust_t0 + self.gust_len:
            s = (t - self.gust_t0) / self.gust_len
            w += self.gust_dir * self.gust_amp * 0.5 * (1 - np.cos(2 * np.pi * s))
        return w


class Sensors:
    """Corrupts the true state before the controller sees it."""

    def __init__(self, sig_pos=0.01, sig_vel=0.02, sig_att_deg=0.3, sig_rate=0.005,
                 sig_rotor_rpm=20.0, bias_att_deg=0.2, seed=1):
        self.rng = np.random.default_rng(seed)
        self.sig = np.concatenate([
            np.full(3, sig_pos), np.full(3, sig_vel),
            np.full(3, np.radians(sig_att_deg)), np.full(3, sig_rate),
            np.full(4, sig_rotor_rpm * 2 * np.pi / 60), [0.0]])
        self.bias = np.zeros(17)
        self.bias[6:8] = np.radians(bias_att_deg) * self.rng.choice([-1, 1], 2)

    def __call__(self, x):
        return x + self.bias + self.sig * self.rng.standard_normal(x.size)
