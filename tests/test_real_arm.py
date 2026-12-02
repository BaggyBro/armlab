"""
Stage 3e tests: the "real" arm
checks the fake hardware behaves like hardware (delay, noise, different physics)
WITHOUT printing the secret numbers, nothing here should show you reveal()
"""
import numpy as np
import pytest

import real_arm
from control import design_gains, i_eff, pd_gravity
from dynamics import gravity
from real_arm import RealArm
from sim import run, zero_torque

d = np.deg2rad


@pytest.fixture(scope="module")
def arm():
    return RealArm()


def hold_still(t, q, qd):
    return np.zeros(2)


def shake(log):
    # half peak-to-peak over the last 1 s, in deg (noise alone ~0.17)
    return np.ptp(np.rad2deg(log["q"][-500:]), axis=0) / 2


def wn_controller(wn):
    Kp, Kd = design_gains(wn, 1.0, i_eff((0, 0)))
    return pd_gravity((0, 0), Kp, Kd)


# ---------------- same interface as sim.run

def test_log_looks_like_sim_log(model, arm):
    a = run(model, zero_torque, T=1.0, q0=(0, 0))
    b = arm.run(zero_torque, T=1.0, q0=(0, 0), seed=0)
    assert a.keys() == b.keys()
    for k in a:
        assert a[k].shape == b[k].shape
    np.testing.assert_allclose(a["t"], b["t"])


def test_torque_log_is_clipped(arm):
    log = arm.run(lambda t, q, qd: np.array([10.0, -10.0]), T=0.1, q0=(0, 0), seed=0)
    assert np.all(np.abs(log["tau"]) <= [3, 1])


# ---------------- seeds: noise changes, the arm doesn't

def test_same_seed_same_log(arm):
    a = arm.run(zero_torque, T=0.5, q0=(0.2, 0.1), seed=3)
    b = arm.run(zero_torque, T=0.5, q0=(0.2, 0.1), seed=3)
    np.testing.assert_array_equal(a["q"], b["q"])


def test_different_seed_only_changes_noise(arm):
    a = arm.run(zero_torque, T=0.5, q0=(0.2, 0.1), seed=1)
    b = arm.run(zero_torque, T=0.5, q0=(0.2, 0.1), seed=2)
    diff = a["q"] - b["q"]
    assert np.abs(diff).max() > 0                  # noise is different
    assert np.abs(diff).max() < 10 * real_arm.NOISE_Q   # but it's the same arm underneath


def test_two_real_arms_are_the_same_arm():
    a = RealArm().run(zero_torque, T=0.5, q0=(0.2, 0.1), seed=5)
    b = RealArm().run(zero_torque, T=0.5, q0=(0.2, 0.1), seed=5)
    np.testing.assert_array_equal(a["q"], b["q"])


# ---------------- 20 ms delay

def test_controller_sees_the_arm_20ms_late(arm):
    # spy on what the controller gets, compare to what the sensors logged
    seen = []

    def spy(t, q, qd):
        seen.append(q.copy())
        return np.zeros(2)

    log = arm.run(spy, T=0.5, q0=(0.0, 0.0), seed=0)
    seen = np.array(seen)
    assert arm.delay_steps == 10                         # 20 ms / 2 ms
    np.testing.assert_array_equal(seen[10:], log["q"][:-10])   # step k sees reading k-10
    np.testing.assert_array_equal(seen[:10], np.tile(log["q"][0], (10, 1)))   # start: oldest reading


def test_controller_time_is_not_delayed(arm):
    # t is "now", only the sensor readings are old
    ts = []
    log = arm.run(lambda t, q, qd: ts.append(t) or np.zeros(2), T=0.1, q0=(0, 0), seed=0)
    np.testing.assert_allclose(ts, log["t"])


# ---------------- sensor noise

def test_noise_level_while_hanging_still(arm):
    # hanging straight down with motors off = arm doesn't move, so all you see is noise
    log = arm.run(hold_still, T=2.0, q0=(d(90), 0), seed=0)
    assert np.std(log["q"], axis=0) == pytest.approx([real_arm.NOISE_Q] * 2, rel=0.15)
    assert np.std(log["qd"], axis=0) == pytest.approx([real_arm.NOISE_QD] * 2, rel=0.15)
    np.testing.assert_allclose(log["q"].mean(0), [d(90), 0], atol=2e-4)


# ---------------- it is NOT the sim arm

def test_free_swing_drifts_away_from_sim(model, arm):
    # same start, motors off, after 2 s the two arms disagree a lot
    a = run(model, zero_torque, T=2.0, q0=(0, 0))
    b = arm.run(zero_torque, T=2.0, q0=(0, 0), seed=0)
    assert np.abs(np.rad2deg(a["q"] - b["q"])).max() > 5


def test_nominal_gravity_comp_does_not_hold_it(arm):
    # g(q) from dynamics.py is the CAD model, wrong for this arm -> it creeps off
    log = arm.run(lambda t, q, qd: gravity(q), T=2.0, q0=(0, 0), seed=0)
    assert np.abs(np.rad2deg(log["q"][-200:].mean(0))).max() > 0.5


def test_wn15_settles_but_with_an_offset(arm):
    # D5 design on the real arm: calm, but joint 2 sits off target (wrong g + friction)
    log = arm.run(wn_controller(15), T=4.0, q0=d(np.array([30.0, 20.0])), seed=0)
    assert np.all(shake(log) < 0.3)                       # only noise left
    assert abs(np.rad2deg(log["q"][-500:, 1].mean())) > 1  # but not on target


def test_sim_arm_has_no_offset_at_wn15(model):
    # same controller on the sim arm (its own model) -> right on target
    log = run(model, wn_controller(15), T=4.0, q0=d(np.array([30.0, 20.0])))
    np.testing.assert_allclose(log["q"][-1], 0, atol=1e-4)


# ---------------- lesson 3.5 section 4: delay limits the gains

def test_high_gain_shakes_on_real_arm(arm):
    log = arm.run(wn_controller(45), T=4.0, q0=d(np.array([30.0, 20.0])), seed=0)
    assert shake(log).max() > 3


def test_same_gain_without_delay_is_calm():
    # take the delay out of the same arm -> calm, so it's the delay, not the gains alone
    arm = RealArm()
    arm.delay_steps = 0
    log = arm.run(wn_controller(45), T=4.0, q0=d(np.array([30.0, 20.0])), seed=0)
    assert np.all(shake(log) < 0.3)


def test_more_gain_more_shake(arm):
    s = [shake(arm.run(wn_controller(wn), T=4.0, q0=d(np.array([30.0, 20.0])), seed=0)).max()
         for wn in (15, 30, 45)]
    assert s[0] < s[1] < s[2]


# ---------------- leave the nominal model alone

def test_real_arm_does_not_touch_the_sim_model(model):
    RealArm()
    np.testing.assert_allclose(model.dof_damping, 0.05)
    np.testing.assert_allclose(model.dof_frictionloss, 0)
    np.testing.assert_allclose(model.dof_armature, 0)


def test_reveal_is_a_copy():
    # messing with the answer key can't change the arm
    p = real_arm.reveal()
    p["damping"][:] = 999
    assert np.all(real_arm.reveal()["damping"] < 1)
