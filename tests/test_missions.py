import numpy as np
import pytest

from quadsim.missions import CircleMission, WaypointMission, MissionController
from quadsim.params import QuadParams


@pytest.mark.parametrize("traj,times", [
    (CircleMission(), [8, 10, 12, 17, 50]),
    (WaypointMission(), [3, 10, 19, 27, 36, 38, 100])
])
def test_derivatives(traj, times):
    h = 1e-5
    for t in times:
        a, b, c = traj(t-h), traj(t), traj(t+h)
        for key, deriv in [('p','v'), ('v','a'), ('psi','psi_rate')]:
            np.testing.assert_allclose((c[key]-a[key])/(2*h), b[deriv], atol=1e-5)


def test_circle():
    traj = CircleMission()
    assert traj.t_final-traj.t_start >= 60
    for t in np.linspace(traj.t_start,traj.t_final,300):
        r = traj(t)
        assert np.isclose(np.linalg.norm(r['p'][:2]), 2)
        assert np.isclose(np.linalg.norm(r['v']), .5)
        assert r['p'][2] == 1
        assert np.isclose(r['p'] @ r['v'], 0)


def test_waypoints():
    traj = WaypointMission()
    for t, point in [(8,[0,0,1]), (13,[5,0,1]), (24,[5,0,1]), (29,[5,5,1])]:
        np.testing.assert_allclose(traj(t)['p'], point)
        np.testing.assert_allclose(traj(t)['v'], 0)
    assert np.isclose(traj(24)['psi']-traj(17)['psi'], np.pi/2)
    for t in np.linspace(traj.t_land,traj.t_final,500):
        assert -.01 <= traj(t)['v'][2] <= 0


def test_contact_latch():
    traj = WaypointMission()
    ctrl = MissionController(QuadParams(),traj,None)
    x = np.zeros(17)
    x[:3] = [5.,5.,.001]
    t = traj.t_final - 4.0
    ctrl.compute(t,x,traj(t))
    assert not ctrl.landed
    for z in [-.00001, .0001]:
        x[2] = z
        np.testing.assert_allclose(ctrl.compute(t+.01,x,traj(t+.01)), 0)
    ctrl.reset()
    assert not ctrl.landed

def test_landing_gain_reset():
    traj = WaypointMission()
    ctrl = MissionController(QuadParams(), traj, None)
    initial = [g.copy() for g in (ctrl.Kp, ctrl.Kd, ctrl.KR, ctrl.Kw)]
    x = np.zeros(17)
    x[:3] = [5,5,1]
    x[8] = np.pi/2
    x[12:16] = ctrl.P.hover_speed()
    ctrl.compute(traj.t_land, x, traj(traj.t_land))
    assert ctrl.Kd[2,2] > initial[1][2,2]
    ctrl.reset()
    for g, orig in zip((ctrl.Kp, ctrl.Kd, ctrl.KR, ctrl.Kw), initial):
        np.testing.assert_allclose(g,orig)


def test_landing_filter_does_not_modify_plant():
    from quadsim.environment import Sensors
    traj = WaypointMission()
    ctrl = MissionController(QuadParams(),traj,Sensors())
    x = np.zeros(17)
    x[:3] = [5.,5.,1.]
    before = x.copy()
    for t in [32.,32.002,34.]:
        ctrl.compute(t, x, traj(t))
        np.testing.assert_array_equal(x, before)


def test_raw_descent_violation_is_detected():
    from quadsim.mission_analysis import evaluate
    traj = WaypointMission()
    t = np.arange(0, traj.t_final+.0001, .01)
    x = np.zeros((len(t),17))
    x[:,2] = 1.
    x[-2:,2] = 0.
    ones = np.ones(len(t))
    L = dict(x=x, t=t, P_batt=ones, V_batt=ones, I_batt=ones, soc=ones,
             u=np.zeros((len(t),4)))
    x[4001,5] = -.010001
    assert not evaluate(L,3)['checks']['peak_descent_mps']
    x[4001,5] = -.01
    assert evaluate(L,3)['checks']['peak_descent_mps']
