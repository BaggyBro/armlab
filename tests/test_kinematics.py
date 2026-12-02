"""
Stage 2 tests: K1-K6 checked in code and against mujoco

paper frame: arm in x-y plane, base at origin, angles counter-clockwise
mujoco frame: arm in x-z plane, base at z = 0.5, hinges about +y
so +angle turns the arm DOWN (K6), mapping is  x_mj = x,  z_mj = 0.5 - y
"""
import mujoco
import numpy as np
import pytest

from kinematics import fk, ik, jacobian

L1, L2 = 0.30, 0.25
BASE_Z = 0.5
d = np.deg2rad

# seeded so the "random" poses are the same every run
rng = np.random.default_rng(0)
RANDOM_Q = rng.uniform(-np.pi, np.pi, size=(50, 2))


def hand(q):
    # hand (x, y) = last column of T
    return fk(q, L1, L2)[:2, 2]


def mujoco_hand_and_jac(model, data, q):
    # set q in mujoco, run FK only (no time step), get hand pos + 3x2 jacobian
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    site_id = model.site("hand").id
    jacp = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, None, site_id)
    return data.site_xpos[site_id].copy(), jacp


# ---------------- K1: FK

@pytest.mark.parametrize("q_deg, expected", [
    ((30, 60),  (0.2598, 0.40)),     # K1
    ((90, 90),  (-0.25, 0.30)),      # widget screenshot 2
    ((0, 0),    (0.55, 0.0)),        # straight out, outer edge of the ring
    ((0, 180),  (0.05, 0.0)),        # folded back, edge of the inner hole
])
def test_fk_known_poses(q_deg, expected):
    assert hand(d(np.array(q_deg))) == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("q", RANDOM_Q)
def test_fk_rotation_block_is_rotation_by_q1_plus_q2(q):
    # hand orientation = rotation by q1 + q2, bottom row stays 0 0 1
    T = fk(q, L1, L2)
    a = q[0] + q[1]
    expected = np.array([[np.cos(a), -np.sin(a)],
                         [np.sin(a),  np.cos(a)]])
    np.testing.assert_allclose(T[:2, :2], expected, atol=1e-12)
    np.testing.assert_allclose(T[2], [0, 0, 1])


@pytest.mark.parametrize("q", RANDOM_Q)
def test_fk_stays_inside_the_ring(q):
    # hand can never be closer than |L1 - L2| or further than L1 + L2
    r = np.linalg.norm(hand(q))
    assert abs(L1 - L2) - 1e-12 <= r <= L1 + L2 + 1e-12


# ---------------- K2/K3: jacobian

@pytest.mark.parametrize("q", RANDOM_Q)
def test_jacobian_matches_finite_differences(q):
    # nudge each joint by a tiny eps, see how far the hand moves
    eps = 1e-6
    J_num = np.zeros((2, 2))
    for i in range(2):
        dq = np.zeros(2)
        dq[i] = eps
        J_num[:, i] = (hand(q + dq) - hand(q - dq)) / (2 * eps)
    np.testing.assert_allclose(jacobian(q, L1, L2), J_num, atol=1e-8)


@pytest.mark.parametrize("q", RANDOM_Q)
def test_det_j_is_L1_L2_sin_q2(q):
    # parallelogram area
    assert np.linalg.det(jacobian(q, L1, L2)) == pytest.approx(
        L1 * L2 * np.sin(q[1]), abs=1e-12)


@pytest.mark.parametrize("q1", [0.0, 0.7, -2.0])
@pytest.mark.parametrize("q2", [0.0, np.pi])
def test_singular_when_straight_or_folded(q1, q2):
    J = jacobian((q1, q2), L1, L2)
    assert abs(np.linalg.det(J)) < 1e-12
    # both columns parallel, both perpendicular to the base->hand line
    radial = hand((q1, q2)) / np.linalg.norm(hand((q1, q2)))
    np.testing.assert_allclose(radial @ J, [0, 0], atol=1e-12)


def test_jacobian_columns_widget_pose():
    # screenshot 2: q = (90, 90) -> J = [[-0.30, 0], [-0.25, -0.25]]
    np.testing.assert_allclose(jacobian(d(np.array([90, 90])), L1, L2),
                               [[-0.30, 0.0], [-0.25, -0.25]], atol=1e-12)


# ---------------- K4: IK

def test_ik_k4_both_elbows():
    target = hand(d(np.array([30, 60])))        # = (0.2598..., 0.40)
    np.testing.assert_allclose(np.rad2deg(ik(*target, L1, L2, elbow=+1)), [30, 60], atol=1e-9)
    # other elbow: q1 = atan2(y, x) + beta = 30 + 2*beta, beta = atan2(L2 sin60, L1 + L2 cos60)
    beta = np.rad2deg(np.arctan2(L2 * np.sin(d(60)), L1 + L2 * np.cos(d(60))))   # ~27 deg
    np.testing.assert_allclose(np.rad2deg(ik(*target, L1, L2, elbow=-1)),
                               [30 + 2 * beta, -60], atol=1e-9)                # ~(84, -60)


@pytest.mark.parametrize("elbow", [1, -1])
@pytest.mark.parametrize("seed", range(30))
def test_ik_round_trip(seed, elbow):
    # random reachable point -> ik -> fk should land back on it, elbow sign respected
    g = np.random.default_rng(seed)
    r = g.uniform(abs(L1 - L2) + 1e-3, L1 + L2 - 1e-3)
    a = g.uniform(-np.pi, np.pi)
    p = np.array([r * np.cos(a), r * np.sin(a)])

    q = ik(*p, L1, L2, elbow=elbow)
    assert q is not None
    np.testing.assert_allclose(hand(q), p, atol=1e-10)
    assert np.sign(q[1]) == elbow


@pytest.mark.parametrize("p", [(0.6, 0.0), (0.0, -0.56), (0.4, 0.4),   # outside the ring
                               (0.0, 0.0), (0.02, 0.03)])              # inside the hole
def test_ik_unreachable_returns_none(p):
    assert ik(*p, L1, L2) is None


def test_ik_on_the_edge_does_not_crash():
    # right at full stretch rounding can give c2 = 1.0000000002, arccos would nan
    q = ik(*hand((0.3, 0.0)), L1, L2)
    assert q is not None
    assert q[1] == pytest.approx(0.0, abs=1e-6)


def test_ik_rejects_bad_elbow():
    with pytest.raises(ValueError):
        ik(0.3, 0.2, L1, L2, elbow=0)


# ---------------- K5: statics

def test_statics_tau_equals_JT_F():
    # 5 N pushing down on the hand, q = (0, 90): tau = J^T F
    q = d(np.array([0, 90]))
    tau = jacobian(q, L1, L2).T @ np.array([0.0, -5.0])
    np.testing.assert_allclose(tau, [-1.5, 0.0], atol=1e-12)


# ---------------- K6: against mujoco

def test_model_matches_paper_constants(model):
    # if someone edits the xml, the paper maths has to change too
    assert model.nq == 2
    assert model.body("link1").pos == pytest.approx([0, 0, BASE_Z])
    assert model.body("link2").pos == pytest.approx([L1, 0, 0])
    assert model.site("hand").pos == pytest.approx([L2, 0, 0])
    for j in ("j1", "j2"):
        assert model.joint(j).axis == pytest.approx([0, 1, 0])


@pytest.mark.parametrize("q", RANDOM_Q)
def test_fk_matches_mujoco(model, data, q):
    p_mj, _ = mujoco_hand_and_jac(model, data, q)
    x, y = hand(q)
    np.testing.assert_allclose(p_mj, [x, 0.0, BASE_Z - y], atol=1e-12)


@pytest.mark.parametrize("q", RANDOM_Q)
def test_jacobian_matches_mujoco(model, data, q):
    _, jacp = mujoco_hand_and_jac(model, data, q)
    J = jacobian(q, L1, L2)
    np.testing.assert_allclose(jacp[0], J[0], atol=1e-12)    # x rows agree
    np.testing.assert_allclose(jacp[1], [0, 0], atol=1e-12)  # never leaves the plane
    np.testing.assert_allclose(jacp[2], -J[1], atol=1e-12)   # z = 0.5 - y so sign flips


def test_positive_q1_points_down_in_mujoco(model, data):
    # the K6 trap: +90 deg about +y hangs the arm straight down
    p_mj, _ = mujoco_hand_and_jac(model, data, d(np.array([90, 0])))
    np.testing.assert_allclose(p_mj, [0, 0, BASE_Z - (L1 + L2)], atol=1e-12)
