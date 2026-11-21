"""
Physics and sign-convention tests.  Run:  python -m pytest -q
These are the checks that make the equations of motion credible (ER1/ER2).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quadsim.analysis import closed_loop_eigs, momentum_theory_check  # noqa: E402
from quadsim.controller import Allocator, Controller                  # noqa: E402
from quadsim.dynamics import (NX, QuadDynamics, euler_rate_matrix,     # noqa: E402
                              rk4_step, rot_to_euler, rotation_matrix)
from quadsim.params import G, QuadParams                              # noqa: E402

P = QuadParams()


def hover_state(z=1.0):
    x = np.zeros(NX)
    x[2] = z
    x[12:16] = P.hover_speed()
    return x


def free_plant(**kw):
    return QuadDynamics(P, enable_ground=False, enable_drag=False, **kw)


# ---------------------------------------------------------------- parameters
def test_mass_within_ER4():
    assert 0.1 < P.mass < 10.0


def test_inertia_symmetric_positive_definite():
    assert np.allclose(P.J, P.J.T)
    assert np.all(np.linalg.eigvalsh(P.J) > 0)
    assert np.isclose(P.J[0, 0], P.J[1, 1])          # 4-fold symmetry -> Ixx = Iyy


def test_figure_of_merit_realistic():
    fm = momentum_theory_check(P)["FM"]
    assert 0.4 < fm < 0.8                            # actuator-disk theory bounds a real prop


def test_thrust_to_weight_controllable():
    Tmax, _ = P.max_thrust_per_rotor()
    assert 4 * Tmax / (P.mass * G) > 2.0


# ---------------------------------------------------------------- kinematics
def test_rotation_matrix_orthonormal_and_inverse():
    rng = np.random.default_rng(0)
    for _ in range(50):
        e = rng.uniform([-1.4, -1.4, -3.1], [1.4, 1.4, 3.1])
        R = rotation_matrix(*e)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0)
        assert np.allclose(rot_to_euler(R), e, atol=1e-10)


def test_euler_rates_match_finite_difference_of_R():
    """R_dot = R [w]x  must agree with the Euler-rate kinematics."""
    e = np.array([0.3, -0.2, 0.7]); w = np.array([0.4, -0.5, 0.9]); h = 1e-6
    e2 = e + h * (euler_rate_matrix(*e[:2]) @ w)
    Rdot = (rotation_matrix(*e2) - rotation_matrix(*e)) / h
    W = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    assert np.allclose(Rdot, rotation_matrix(*e) @ W, atol=1e-5)


# ---------------------------------------------------------------- dynamics
def test_hover_is_equilibrium():
    plant = free_plant()
    x = hover_state()
    u = P.prop_torque(x[12:16])                       # motor torque balances prop drag
    xd = plant.deriv(0.0, x, u)
    assert np.allclose(xd[:16], 0.0, atol=1e-9)


def test_free_fall():
    plant = free_plant()
    x = np.zeros(NX); x[2] = 10.0
    xd = plant.deriv(0.0, x, np.zeros(4))
    assert np.isclose(xd[5], -G)


def test_roll_sign_left_rotors_up():
    """More thrust on the left rotors (+y_B) must produce a positive roll acceleration."""
    plant = free_plant()
    x = hover_state()
    x[12:16] *= np.array([1.0, 1.02, 1.02, 1.0])     # rotors 2,3 are on the left
    xd = plant.deriv(0.0, x, P.prop_torque(x[12:16]))
    assert xd[9] > 0 and abs(xd[10]) < 1e-9


def test_pitch_sign_rear_rotors_nose_down():
    """More thrust on the rear rotors (-x_B) pitches the nose down: positive q in FLU."""
    plant = free_plant()
    x = hover_state()
    x[12:16] *= np.array([1.0, 1.0, 1.02, 1.02])     # rotors 3,4 are at the back
    xd = plant.deriv(0.0, x, P.prop_torque(x[12:16]))
    assert xd[10] > 0 and abs(xd[9]) < 1e-9


def test_yaw_reaction_sign():
    """Extra torque on the CCW rotors (s=+1) spins the frame clockwise: r_dot < 0."""
    plant = free_plant()
    x = hover_state()
    u = P.prop_torque(x[12:16]) + np.array([0.01, 0.0, 0.01, 0.0])
    xd = plant.deriv(0.0, x, u)
    assert xd[11] < 0
    # ... and those rotors accelerate
    assert xd[12] > 0 and xd[14] > 0


def test_angular_momentum_conserved_torque_free():
    """Rotors stopped, no gravity torque: |J w| and rotational KE are conserved
    by Euler's equations (checks the w x Jw term and the integrator)."""
    plant = free_plant()
    x = np.zeros(NX); x[2] = 100.0
    x[9:12] = [1.5, -0.7, 2.0]
    H0 = np.linalg.norm(P.J @ x[9:12]); E0 = 0.5 * x[9:12] @ P.J @ x[9:12]
    for i in range(2000):
        x = rk4_step(plant.deriv, i * 1e-3, x, np.zeros(4), 1e-3)
    w = x[9:12]
    assert np.isclose(np.linalg.norm(P.J @ w), H0, rtol=1e-6)
    assert np.isclose(0.5 * w @ P.J @ w, E0, rtol=1e-6)


def test_gyroscopic_coupling_present():
    """With a net rotor angular momentum, a roll rate must induce a pitch acceleration."""
    plant = free_plant()
    x = hover_state()
    x[12:16] *= np.array([1.1, 1.0, 1.1, 1.0])       # net CCW angular momentum
    x[9] = 1.0
    T = P.thrust(x[12:16])
    # cancel the thrust-differential torque so only gyroscopic terms remain
    xd = plant.deriv(0.0, x, P.prop_torque(x[12:16]))
    tau_T = np.cross(P.r_rotor, np.outer(T, [0, 0, 1])).sum(axis=0)
    gyro_q = xd[10] - (np.linalg.solve(P.J, tau_T))[1]
    assert abs(gyro_q) > 1e-3


# ---------------------------------------------------------------- control
def test_allocator_roundtrip():
    A = Allocator(P)
    f = np.array([2.0, 2.5, 2.2, 2.7])
    w = A.A @ f
    assert np.allclose(A.thrusts(w[0], w[1:], 0.0, 10.0), f)


def test_closed_loop_linearisation_stable():
    ev, res = closed_loop_eigs(P)
    assert res < 1e-8
    assert ev.real.max() < 0


def test_controller_hover_command_is_trim():
    c = Controller(P)
    ref = dict(p=np.array([0, 0, 1.0]), v=np.zeros(3), a=np.zeros(3), psi=0.0, armed=True)
    u = c.compute(0.0, hover_state(), ref)
    assert np.allclose(u, P.kQ * P.hover_speed() ** 2, rtol=1e-3)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
