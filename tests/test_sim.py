"""
Stage 3c tests: sim loop + energy (lesson 3.4)
anything that changes the model (damping, integrator) uses fresh_model
"""
import mujoco
import numpy as np
import pytest

from dynamics import energy, gravity
from sim import run, zero_torque

d = np.deg2rad


def energies(log):
    # E at every logged step
    return np.array([energy(q, qd) for q, qd in zip(log["q"], log["qd"])])


# ---------------- the log itself

def test_log_shape_and_timing(model):
    log = run(model, zero_torque, T=1.0, q0=(0, 0))
    assert log["t"].shape == (500,)                 # 1 s / 2 ms
    assert log["q"].shape == log["qd"].shape == log["tau"].shape == (500, 2)
    assert log["t"][0] == 0
    np.testing.assert_allclose(np.diff(log["t"]), 0.002)


def test_first_row_is_the_start_state(model):
    log = run(model, zero_torque, T=0.1, q0=(0.3, -0.2), qd0=(1.0, 0.5))
    np.testing.assert_allclose(log["q"][0], [0.3, -0.2])
    np.testing.assert_allclose(log["qd"][0], [1.0, 0.5])


def test_runs_do_not_leak_into_each_other(model):
    # same inputs twice -> exactly the same log
    a = run(model, zero_torque, T=0.5, q0=(0.2, 0.1))
    b = run(model, zero_torque, T=0.5, q0=(0.2, 0.1))
    np.testing.assert_array_equal(a["q"], b["q"])


def test_controller_gets_the_time(model):
    # controller(t, q, q^.) has to get the real sim time as t
    # (stage 4 excitation signals are functions of t, a wrong t = garbage data)
    seen = []
    def spy(t, q, qd):
        seen.append(t)
        return np.zeros(2)
    log = run(model, spy, T=0.1, q0=(0.4, 0.0))
    np.testing.assert_allclose(seen, log["t"])


def test_torque_is_clipped_to_motor_limits(model):
    # ask for 10 N.m, motors can only give 3 and 1
    log = run(model, lambda t, q, qd: np.array([10.0, -10.0]), T=0.02, q0=(0, 0))
    np.testing.assert_allclose(log["tau"], np.tile([3.0, -1.0], (10, 1)))


# ---------------- energy function

@pytest.mark.parametrize("seed", range(20))
def test_PE_gradient_is_gravity(seed):
    # dPE/dq = g(q), lesson 3.3 done the energy way
    q = np.random.default_rng(seed).uniform(-np.pi, np.pi, 2)
    eps = 1e-6
    grad = np.zeros(2)
    for i in range(2):
        dq = np.zeros(2)
        dq[i] = eps
        grad[i] = (energy(q + dq, (0, 0)) - energy(q - dq, (0, 0))) / (2 * eps)
    np.testing.assert_allclose(grad, gravity(q), atol=1e-6)


def test_hanging_down_is_the_lowest_energy():
    # straight down = q (90, 0), PE = -G (A + B) = -2.054 J
    assert energy(d(np.array([90, 0])), (0, 0)) == pytest.approx(-2.0536, abs=1e-4)
    assert energy((0, 0), (0, 0)) == 0.0


# ---------------- lesson 3.4: integrators and damping

def release(model, T=10.0):
    # let go from horizontal, motors off
    return run(model, zero_torque, T=T, q0=(0, 0))


def test_rk4_no_damping_keeps_energy(fresh_model):
    fresh_model.dof_damping[:] = 0
    fresh_model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    E = energies(release(fresh_model))
    assert np.abs(E - E[0]).max() < 1e-3


def test_euler_no_damping_drifts(fresh_model):
    # semi-implicit euler at dt 2 ms: ~0.64 J error on a 2.05 J swing (lesson 3.4)
    fresh_model.dof_damping[:] = 0
    E = energies(release(fresh_model))
    assert 0.4 < np.abs(E - E[0]).max() < 0.9


def test_damping_only_ever_removes_energy(model):
    E = energies(release(model))
    assert np.diff(E).max() < 1e-6                  # never goes up, any step
    assert E[0] - E[-1] == pytest.approx(2.05, abs=0.02)   # ~ all of mg*h gone


def test_damped_arm_ends_up_hanging_down(model):
    # b = 0.05 is light damping, at 10 s it's still swinging ~2 deg, so give it 20 s
    log = release(model, T=20.0)
    np.testing.assert_allclose(log["q"][-1], [d(90), 0], atol=0.01)
    np.testing.assert_allclose(log["qd"][-1], [0, 0], atol=0.01)


def test_power_in_equals_energy_change(fresh_model):
    # dE/dt = q^.T tau - b q^.^2, push it with a constant torque, no damping, rk4
    fresh_model.dof_damping[:] = 0
    fresh_model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    log = run(fresh_model, lambda t, q, qd: np.array([0.5, 0.2]), T=1.0, q0=(0, 0))
    E = energies(log)
    work = np.sum(np.einsum("ij,ij->i", log["qd"], log["tau"])[:-1] * np.diff(log["t"]))
    assert E[-1] - E[0] == pytest.approx(work, rel=0.02)


# ---------------- gravity comp through the sim loop

@pytest.mark.parametrize("q_deg", [(0, 0), (60, -90), (-30, 45)])
def test_gravity_comp_holds_through_run(model, q_deg):
    q0 = d(np.array(q_deg, dtype=float))
    log = run(model, lambda t, q, qd: gravity(q), T=1.0, q0=q0)
    np.testing.assert_allclose(log["q"][-1], q0, atol=1e-6)
    np.testing.assert_allclose(log["tau"][0], gravity(q0))     # logged = applied
