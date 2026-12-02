"""
Stage 3 tests: dynamics.py vs mujoco
M from mj_fullM, C q^. + g from qfrc_bias, q^.. from qacc
damping is NOT inside qfrc_bias, mujoco keeps it in qfrc_passive
"""
import mujoco
import numpy as np
import pytest

from dynamics import NOMINAL, ArmParams, bias, coriolis, forward_dynamics, gravity, mass_matrix

d = np.deg2rad

# seeded so the "random" states are the same every run
rng = np.random.default_rng(1)
RANDOM_Q = rng.uniform(-np.pi, np.pi, size=(50, 2))
RANDOM_STATE = [(rng.uniform(-np.pi, np.pi, 2), rng.uniform(-5, 5, 2), rng.uniform(-1, 1, 2))
                for _ in range(50)]          # (q, q^., tau)


def set_state(model, data, q, qd=(0, 0), tau=(0, 0)):
    # put the arm in a state and let mujoco compute everything (no time step)
    data.qpos[:] = q
    data.qvel[:] = qd
    data.ctrl[:] = tau
    mujoco.mj_forward(model, data)


def mujoco_M(model, data):
    # full 2x2 mass matrix, mujoco 4 order is (m, d, dst)
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, M)
    return M


def inertia_about_y(model, body):
    # mujoco stores inertia in principal axes, rotate back and take the y-y part
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, model.body(body).iquat)
    R = R.reshape(3, 3)
    return (R @ np.diag(model.body(body).inertia) @ R.T)[1, 1]


# ---------------- params: if the xml changes, ArmParams has to change too

def test_params_match_the_xml(model):
    p = NOMINAL
    assert model.body("link1").mass[0] == pytest.approx(p.m1, rel=1e-7)
    assert model.body("link2").mass[0] == pytest.approx(p.m2, rel=1e-7)
    assert model.body("link1").ipos[0] == pytest.approx(p.c1)
    assert model.body("link2").ipos[0] == pytest.approx(p.c2)
    assert model.body("link2").pos[0] == pytest.approx(p.L1)
    assert inertia_about_y(model, "link1") == pytest.approx(p.I1, rel=1e-7)
    assert inertia_about_y(model, "link2") == pytest.approx(p.I2, rel=1e-7)
    assert -model.opt.gravity[2] == pytest.approx(p.G)


def test_armature_is_zero(model):
    # armature adds straight onto M's diagonal, our M doesn't have it yet
    np.testing.assert_allclose(model.dof_armature, 0)


# ---------------- M(q): lesson 3.2 / D2

@pytest.mark.parametrize("q2_deg, expected", [
    (0,   [[0.07799, 0.02073], [0.02073, 0.00769]]),     # straight out, biggest M11
    (90,  [[0.05192, 0.00769], [0.00769, 0.00769]]),
    (180, [[0.02584, -0.00535], [-0.00535, 0.00769]]),   # folded back, M12 goes negative
])
def test_M_lesson_values(q2_deg, expected):
    np.testing.assert_allclose(mass_matrix((0.0, d(q2_deg))), expected, atol=1e-5)


@pytest.mark.parametrize("q", RANDOM_Q)
def test_M_symmetric_and_positive_definite(q):
    M = mass_matrix(q)
    np.testing.assert_allclose(M, M.T)
    assert np.all(np.linalg.eigvalsh(M) > 0)     # KE = 1/2 q^.T M q^. > 0 for any motion


@pytest.mark.parametrize("q1", [-2.0, 0.0, 1.3])
def test_M_does_not_care_about_q1(q1):
    # swinging the whole arm around doesn't change its shape
    np.testing.assert_allclose(mass_matrix((q1, 0.7)), mass_matrix((0.0, 0.7)))


@pytest.mark.parametrize("q", RANDOM_Q)
def test_M_matches_mujoco(model, data, q):
    set_state(model, data, q)
    np.testing.assert_allclose(mass_matrix(q), mujoco_M(model, data), atol=1e-6)


# ---------------- g(q): lesson 3.3 / D3

@pytest.mark.parametrize("q_deg, expected", [
    ((0, 0),    [-2.0536, -0.4263]),     # worst case, arm straight out
    ((60, -90), [-1.1828, -0.3692]),     # D3
    ((0, 90),   [-1.6272, 0.0]),         # link 2 hangs straight down, no torque on j2
    ((90, 0),   [0.0, 0.0]),             # whole arm hanging down
])
def test_gravity_D3_poses(q_deg, expected):
    np.testing.assert_allclose(gravity(d(np.array(q_deg))), expected, atol=1e-4)


@pytest.mark.parametrize("q", RANDOM_Q)
def test_gravity_matches_mujoco(model, data, q):
    set_state(model, data, q)                # q^. = 0 so qfrc_bias is just g
    np.testing.assert_allclose(gravity(q), data.qfrc_bias, atol=1e-6)


def test_gravity_scales_with_payload():
    # heavier link 2 -> more torque, this is what sysID will be fitting later
    heavy = ArmParams(m2=NOMINAL.m2 + 0.1)
    assert abs(gravity((0, 0), heavy)[0]) > abs(gravity((0, 0))[0])


# ---------------- C q^.: lesson 3.2

@pytest.mark.parametrize("q", RANDOM_Q[:10])
def test_coriolis_zero_when_still(q):
    np.testing.assert_allclose(coriolis(q, (0, 0)), 0)


@pytest.mark.parametrize("q2", [0.0, np.pi])
def test_coriolis_zero_when_straight_or_folded(q2):
    # h = m2 L1 c2 sin q2 = 0 there
    np.testing.assert_allclose(coriolis((0.4, q2), (3.0, -2.0)), 0, atol=1e-12)


def test_coriolis_only_joint1_spinning():
    # only j1 moving -> no coriolis on j1, centrifugal flings link 2 outward (+ on j2)
    c = coriolis((0.0, 0.8), (2.0, 0.0))
    assert c[0] == pytest.approx(0.0)
    assert c[1] > 0


@pytest.mark.parametrize("q, qd, tau", RANDOM_STATE)
def test_bias_matches_mujoco(model, data, q, qd, tau):
    set_state(model, data, q, qd)
    np.testing.assert_allclose(bias(q, qd), data.qfrc_bias, atol=1e-6)


# ---------------- q^.. = M^-1 (tau - C q^. - g - b q^.)

@pytest.mark.parametrize("q, qd, tau", RANDOM_STATE)
def test_forward_dynamics_matches_mujoco(model, data, q, qd, tau):
    set_state(model, data, q, qd, tau)
    qdd = forward_dynamics(q, qd, tau, damping=model.dof_damping)
    np.testing.assert_allclose(qdd, data.qacc, atol=1e-4)    # solve with M blows up rounding a bit


def test_release_from_horizontal():
    # let go at q = 0: link 1 drops, should match a "bigger" lesson 3.1 number
    qdd = forward_dynamics((0, 0), (0, 0), (0, 0))
    assert qdd[0] > 0                         # +q is down, so it falls
    np.testing.assert_allclose(mass_matrix((0, 0)) @ qdd, -gravity((0, 0)), atol=1e-12)


# ---------------- gravity comp in the actual sim

@pytest.mark.parametrize("q_deg", [(0, 0), (60, -90), (-30, 45), (0, 90)])
def test_gravity_comp_holds_the_arm(model, data, q_deg):
    # tau = g(q) through the motors -> arm should just sit there for 1 s
    q0 = d(np.array(q_deg, dtype=float))
    set_state(model, data, q0)
    for _ in range(500):                      # 500 x 2 ms = 1 s
        data.ctrl[:] = gravity(data.qpos)
        mujoco.mj_step(model, data)
    np.testing.assert_allclose(data.qpos, q0, atol=1e-6)


def test_no_comp_it_falls(model, data):
    # same thing with zero torque, sanity check that the test above means something
    set_state(model, data, (0, 0))
    for _ in range(100):
        mujoco.mj_step(model, data)
    assert data.qpos[0] > 0.1
