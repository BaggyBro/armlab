"""
Stage 3d tests: PD + gravity comp (lesson 3.5 / D5)
all the numbers here are the D5 answers
"""
import numpy as np
import pytest

from control import design_gains, i_eff, no_gravity, pd_gravity
from dynamics import gravity, mass_matrix
from sim import run

d = np.deg2rad

rng = np.random.default_rng(2)
RANDOM_Q = rng.uniform(-np.pi, np.pi, size=(30, 2))

# D5 design: wn 15, zeta 1, I_eff at q = 0
KP, KD = design_gains(15, 1.0, i_eff((0, 0)))


# ---------------- I_eff and the coupling trap

def test_i_eff_at_q_zero():
    # M^-1 diag = (45.2, 458.7) -> I_eff = (0.0221, 0.00218), vs M_ii (0.078, 0.0077)
    np.testing.assert_allclose(i_eff((0, 0)), [0.02213, 0.002182], atol=1e-5)


@pytest.mark.parametrize("q", RANDOM_Q)
def test_i_eff_never_bigger_than_M_ii(q):
    # letting the other joint move can only make a joint feel lighter
    assert np.all(i_eff(q) <= np.diag(mass_matrix(q)) + 1e-15)


def test_i_eff_equals_M_ii_minus_coupling():
    # 2x2 case by hand: I_eff_1 = M11 - M12^2 / M22
    M = mass_matrix((0, 0.7))
    assert i_eff((0, 0.7))[0] == pytest.approx(M[0, 0] - M[0, 1]**2 / M[1, 1])


# ---------------- gain design

def test_D5_gains():
    np.testing.assert_allclose(KP, [4.97, 0.491], atol=0.01)
    np.testing.assert_allclose(KD, [0.664, 0.0655], atol=0.001)


def test_design_gives_back_wn_and_zeta():
    # wn = sqrt(Kp / I), zeta = Kd / (2 sqrt(Kp I))
    I = np.array([0.02, 0.002])
    Kp, Kd = design_gains(12, 0.7, I)
    np.testing.assert_allclose(np.sqrt(Kp / I), 12)
    np.testing.assert_allclose(Kd / (2 * np.sqrt(Kp * I)), 0.7)


def test_controller_at_target_is_just_gravity():
    # at q_des and not moving, only the g(q) part is left
    q_des = d(np.array([60.0, -90.0]))
    tau = pd_gravity(q_des, KP, KD)(0.0, q_des, np.zeros(2))
    np.testing.assert_allclose(tau, gravity(q_des))


# ---------------- with gravity comp: goes to the target

def test_step_reaches_target(model):
    q_des = np.array([0.3, -0.3])
    log = run(model, pd_gravity(q_des, KP, KD), T=3.0, q0=(0, 0))
    np.testing.assert_allclose(log["q"][-1], q_des, atol=1e-4)


def test_step_overshoot_is_small(model):
    # zeta = 1 means no overshoot for ONE joint on its own
    # here the joints push on each other (I_eff is only an approximation), so j1 overshoots ~7%
    # computed torque fixes this later
    q_des = np.array([0.3, -0.3])
    log = run(model, pd_gravity(q_des, KP, KD), T=3.0, q0=(0, 0))
    over1 = (log["q"][:, 0] - 0.3).max()
    over2 = (-0.3 - log["q"][:, 1]).max()
    assert over1 < 0.1 * 0.3
    assert over2 < 0.1 * 0.3


def test_step_never_hits_motor_limits(model):
    # if it saturated, the linear wn/zeta story wouldn't apply
    log = run(model, pd_gravity((0.3, -0.3), KP, KD), T=3.0, q0=(0, 0))
    assert np.all(np.abs(log["tau"]) < [3, 1])


# ---------------- PD only: sag = g / Kp

def test_pd_only_sags_D5(model):
    # Kp (20, 5) holding straight out, no g comp -> (5.84, 4.80) deg below target
    log = run(model, pd_gravity((0, 0), (20, 5), (1, 0.1), g_fn=no_gravity), T=10.0, q0=(0, 0))
    np.testing.assert_allclose(np.rad2deg(log["q"][-1]), [5.84, 4.80], atol=0.01)


def test_sag_is_exactly_g_over_Kp_at_rest(model):
    # at rest the PD torque IS the holding torque: Kp (q_des - q) = g(q)
    # (g at where it actually ended up, not at the target)
    Kp = np.array([20.0, 5.0])
    log = run(model, pd_gravity((0, 0), Kp, (1, 0.1), g_fn=no_gravity), T=10.0, q0=(0, 0))
    q_end = log["q"][-1]
    np.testing.assert_allclose(Kp * (0 - q_end), gravity(q_end), atol=1e-6)


def test_stiffer_means_less_sag_but_never_zero(model):
    sags = []
    for k in (1, 4, 16):
        log = run(model, pd_gravity((0, 0), (20 * k, 5 * k), (1, 0.1), g_fn=no_gravity),
                  T=10.0, q0=(0, 0))
        sags.append(log["q"][-1, 0])
    assert sags[0] > sags[1] > sags[2] > 0


# ---------------- wrong g model -> offset = dg / Kp

def test_gravity_model_10_percent_low(model):
    low_g = lambda q: 0.9 * gravity(q)
    log = run(model, pd_gravity((0, 0), KP, KD, g_fn=low_g), T=5.0, q0=(0, 0))
    np.testing.assert_allclose(log["q"][-1], [0.041, 0.086], atol=0.001)


def test_no_gravity_comp_at_D5_gains(model):
    # same soft gains, no g at all -> huge sag, this is why we need sysID
    log = run(model, pd_gravity((0, 0), KP, KD, g_fn=no_gravity), T=5.0, q0=(0, 0))
    np.testing.assert_allclose(log["q"][-1], [0.359, 0.540], atol=0.001)


# ---------------- the coupling trap at wn = 80

def big_motors(model):
    # take the torque limits off so we see the real dynamics
    model.actuator_ctrlrange[:] = [[-1e6, 1e6], [-1e6, 1e6]]
    return model


def test_wn80_with_M_ii_blows_up(fresh_model):
    m = big_motors(fresh_model)
    Kp, Kd = design_gains(80, 1.0, np.diag(mass_matrix((0, 0))))
    log = run(m, pd_gravity((0, 0), Kp, Kd), T=1.0, q0=(0.05, -0.05))
    assert np.abs(log["q"]).max() > 0.5            # started 0.05 rad off, grew 10x+


def test_wn80_with_I_eff_is_fine(fresh_model):
    m = big_motors(fresh_model)
    Kp, Kd = design_gains(80, 1.0, i_eff((0, 0)))
    log = run(m, pd_gravity((0, 0), Kp, Kd), T=1.0, q0=(0.05, -0.05))
    assert np.abs(log["q"]).max() <= 0.05 + 1e-9
    np.testing.assert_allclose(log["q"][-1], 0, atol=1e-6)


def test_wn80_M_ii_with_real_motor_limits_buzzes(model):
    # torque limits stop the blow up, but it never settles, it chatters
    # on a real arm you'd HEAR this before you saw it
    Kp, Kd = design_gains(80, 1.0, np.diag(mass_matrix((0, 0))))
    log = run(model, pd_gravity((0, 0), Kp, Kd), T=2.0, q0=(0.05, -0.05))
    late = log["q"][-250:]                         # last 0.5 s
    assert np.abs(late).max() > 1e-4               # still moving
    assert np.mean(np.abs(log["tau"]) >= [3, 1]) > 0.1   # motors pinned at the limit a lot
