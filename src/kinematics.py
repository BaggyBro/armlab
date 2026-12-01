import numpy as np


def fk(q: tuple[float, float] | np.ndarray,
       L1: float,
       L2: float) -> np.ndarray:
    """Forward kinematics of the planar 2-link arm (paper frame, radians).

    Returns the 3x3 homogeneous transform T_0,hand:
    top-left 2x2 = hand orientation (rotation by q1 + q2),
    last column  = hand position (x, y).
    """
    q1, q2 = float(q[0]), float(q[1])

    x = L1*np.cos(q1) + L2*np.cos(q1+q2)
    y = L1*np.sin(q1) + L2*np.sin(q1+q2)

    c, s = np.cos(q1+q2), np.sin(q1+q2)
    return np.array([
        [c, -s, x],
        [s,  c, y],
        [0,  0, 1]], dtype=float)


def jacobian(q: tuple[float, float] | np.ndarray,
             L1: float,
             L2: float) -> np.ndarray:
    """2x2 Jacobian: column i = hand velocity per unit speed of joint i."""
    q1, q2 = float(q[0]), float(q[1])
    s1, c1 = np.sin(q1), np.cos(q1)
    s12, c12 = np.sin(q1+q2), np.cos(q1+q2)

    return np.array([
        [-L1*s1 - L2*s12, -L2*s12],
        [ L1*c1 + L2*c12,  L2*c12]], dtype=float)


def ik(x: float,
       y: float,
       L1: float,
       L2: float,
       elbow: int = 1) -> tuple[float, float] | None:
    """Analytic IK. elbow=+1 gives q2 >= 0, elbow=-1 gives q2 <= 0.

    Returns None if (x, y) is outside the reachable ring.
    """
    if elbow not in (1, -1):
        raise ValueError("elbow must be +1 or -1")

    r_sq = x**2 + y**2
    c2 = (r_sq - L1**2 - L2**2) / (2 * L1 * L2)

    if abs(c2) > 1.0 + 1e-9:          # honest "no solution"
        return None
    c2 = float(np.clip(c2, -1.0, 1.0))  # absorb rounding right at the ring's edge

    q2 = elbow * float(np.arccos(c2))
    s2 = np.sin(q2)

    q1 = float(np.arctan2(y, x) - np.arctan2(L2*s2, L1 + L2*c2))

    return (q1, q2)
