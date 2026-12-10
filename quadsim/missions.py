"""Goal 2 and 3 references and reproducible simulation cases."""
import numpy as np

from .trajectory import Segment, SegmentTrajectory, hover_mission
from .simulate import simulate, initial_state_on_ground
from .controller import Controller
from .dynamics import QuadDynamics
from .environment import Wind, Sensors


def ramp(t, T=4.0):
    """Integral, value and derivative of a smooth unit speed ramp."""
    if t >= T:
        return t - T / 2, 1., 0.
    s = t / T
    return T * (s**3 - 0.5*s**4), s*s*(3-2*s), 6*s*(1-s)/T


class CircleMission:
    xy = (2., 0.)
    gust_time = 47.
    t_start, t_final = 17., 77.
    radius, speed = 2., 0.5

    def __init__(self):
        self.takeoff = hover_mission(p_xy=self.xy)

    def __call__(self, t):
        if t <= 8:
            return self.takeoff(t)
        theta, w, alpha = np.multiply(self.speed/self.radius, ramp(t-8))
        c, s = np.cos(theta), np.sin(theta)
        radial = self.radius * np.array([c, s, 0.])
        tangent = self.radius * np.array([-s, c, 0.])
        return dict(p=radial+[0., 0., 1.], v=w*tangent,
                    a=alpha*tangent-w*w*radial, psi=0., psi_rate=0., armed=True)


class WaypointMission:
    xy = (0., 0.)
    gust_time = 10.
    t_land = 34.
    landing_speed = 0.005
    t_final = t_land + 2 + 1/landing_speed + 4

    def __init__(self):
        a, b, c, d = (0,0,0), (0,0,1), (5,0,1), (5,5,1)
        yaw = np.pi/2
        self.flight = SegmentTrajectory([
            Segment(.5, .5, a, a), Segment(1, 4, a, b),
            Segment(5, 3, b, b), Segment(8, 5, b, c),
            Segment(13, 4, c, c), Segment(17, 4, c, c, 0, yaw),
            Segment(21, 3, c, c, yaw), Segment(24, 5, c, d, yaw),
            Segment(29, 5, d, d, yaw)
        ], t_arm=.5)

    def __call__(self, t):
        if t <= self.t_land:
            return self.flight(t)
        h, v, a = np.multiply(self.landing_speed, ramp(t-self.t_land))
        return dict(p=np.array([5., 5., 1-h]), v=np.array([0., 0., -v]),
                    a=np.array([0., 0., -a]), psi=np.pi/2, psi_rate=0., armed=True)


class LandingIMU:
    """Synthetic gravity-compensated acceleration, averaged over one sensor period."""
    def __init__(self, seed=2):
        self.rng = np.random.default_rng(seed)
        self.previous = None

    def sample(self, velocity, dt):
        if self.previous is None:
            self.previous = velocity.copy()
        acceleration = (velocity-self.previous)/dt
        self.previous = velocity.copy()
        return acceleration + self.rng.normal(0., .015, 3) + np.array([.001,-.001,.0005])


class MissionController(Controller):
    """Simulate a latched contact switch on the landing gear."""
    def __init__(self, params, traj, sensors):
        super().__init__(params, **(dict(wn_xy=1.8, wn_att=18.) if isinstance(traj, CircleMission) else {}))
        self.flight_gains = tuple(a.copy() for a in (self.Kp, self.Kd, self.KR, self.Kw))
        self.land = getattr(traj, 't_land', np.inf)
        self.sensors = sensors

    def reset(self):
        super().reset()
        # Controller.__init__ also calls reset before these gains are saved.
        if hasattr(self, "flight_gains"):
            self.Kp, self.Kd, self.KR, self.Kw = (a.copy() for a in self.flight_gains)
        self.landed = False
        self.imu = LandingIMU()
        self.filtered = None
        self.precision = False

    def estimate(self, measured, accel, dt):
        """Fuse velocity increments with the independent noisy position and velocity."""
        if self.filtered is None:
            self.filtered = measured.copy()
        s = self.filtered
        s[:3] += dt*s[3:6]
        s[3:6] += dt*accel
        s[:3] += dt/.8 * (measured[:3]-s[:3])
        s[3:6] += dt/.65 * (measured[3:6]-s[3:6])
        # Near level flight, roll/pitch rates are approximately body p and q.
        s[6:8] += dt*measured[9:11]
        s[6:8] += dt/.08 * (measured[6:8]-s[6:8])
        result = measured.copy()
        result[:8] = s[:8]
        return result

    def compute(self, t, x, ref, dt=None):
        # Contact is a separate binary measurement from the noisy state.
        if t >= self.land and x[2] <= 0:
            self.landed = True
        if self.landed:
            ref.update(armed=False, p=np.array([5.,5.,0.]), v=np.zeros(3), a=np.zeros(3))
        measured = self.sensors(x) if self.sensors else x
        # Initialize the filter during the five-second hover before descent.
        if t >= self.land-5 and not self.landed:
            step = self.dt if dt is None else dt
            if self.sensors:
                measured = self.estimate(measured, self.imu.sample(x[3:6],step),step)
            # Switch gains early enough for the transient to settle before descent.
            if t >= self.land-2 and not self.precision:
                self.precision = True
                self.Kd = np.diag([9.,9.,25.])
                self.Kp = np.diag([20.,20.,20.])
                self.KR[:2] *= (25/12)**2
                self.Kw[:2] *= 25/12
        return super().compute(t, measured, ref, dt)


def run_case(goal, P, disturbed=False):
    traj = {2: CircleMission, 3: WaypointMission}[goal]()
    if disturbed:
        wind = Wind(mean=(1.5,.5,0.), turb_amp=.6, gust_amp=3.,
                    gust_t0=traj.gust_time, gust_len=3., gust_dir=(1.,1.,0.))
        plant = QuadDynamics(P, wind=wind, mass_scale=1.08, inertia_scale=1.10)
    else:
        plant = QuadDynamics(P)
    ctrl = MissionController(P, traj, Sensors() if disturbed else None)
    return simulate(traj, traj.t_final, plant, ctrl,
                    x0=initial_state_on_ground(P, xy=traj.xy),
                    log_hz=1000 if goal == 3 else 100)
