import numpy as np 
from dynamics import NOMINAL

def fit_normal(A, b):
    # A^T A theta = A^T b
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)

    return np.linalg.solve(A.T @ A, A.T @ b)

def fit(A, b):
    theta, *_ = np.linalg.lstsq(np.asarray(A, dtype=float), np.asarray(b, dtype=float), rcond=None)
    return theta

def residuals(A, b, theta):
    # measured - predicted
    return np.asarray(b) - np.asarray(A) @ theta

def noise_std(A, b, theta):
    # guess sigma from left over 
    r = residuals(A, b, theta)
    N, p = np.shape(A)
    return np.sqrt(r@r / (N-p))

def param_std(A, sigma):
    # how much each theta wobbles: sigma * sqrt(diag((A^T A)^-1))
    A = np.asarray(A, dtype=float)
    return sigma * np.sqrt(np.diag(np.linalg.inv(A.T @ A)))


def holding_regressor(q):
    # tau = theta1 cos q + theta2, one row per angle
    q = np.asarray(q, dtype=float)
    return np.column_stack([np.cos(q), np.ones_like(q)])

G = 9.81
PARAM_NAMES = ["p1+a1", "p2", "p3", "p4", "p5", "a2", "b1", "b2", "f1", "f2"]

def arm_regressor(q, qd, qdd):
    # tau = Y theta, split per joint: tau1 = Y1 @ theta, tau2 = Y2 @ theta
    # one row per sample, one column per param 

    q, qd, qdd = (np.atleast_2d(np.asarray(x, dtype=float)) for x in (q, qd, qdd))
    q1, q2 = q.T
    v1, v2 = qd.T
    a1, a2 = qdd.T

    c2, s2, c12 = np.cos(q2), np.sin(q2), np.cos(q1+q2)
    N = len(q1)
    Y1 = np.zeros((N, 10))
    Y2 = np.zeros((N, 10))

    Y1[:, 0] = a1                                       # p1+a1, only joint 1 feels it
    Y1[:, 1] = Y2[:, 1] = a1 + a2                       # p2, link 2 spinning
    Y1[:, 2] = c2*(2*a1 + a2) - s2*(2*v1*v2 + v2**2)    # p3, coupling + coriolis
    Y2[:, 2] = c2*a1 + s2*v1**2
    Y1[:, 3] = -G*np.cos(q1)                            # p4, gravity on joint 1
    Y1[:, 4] = Y2[:, 4] = -G*c12                        # p5, gravity of link 2
    Y2[:, 5] = a2                                       # a2, motor 2 rotor
    Y1[:, 6] = v1                                       # b1 viscous
    Y2[:, 7] = v2                                       # b2
    Y1[:, 8] = np.sign(v1)                              # f1 coulomb
    Y2[:, 9] = np.sign(v2)                              # f2
    return Y1, Y2

def nominal_theta(p=NOMINAL, damping=0.05):
    # theta if the real arm were exactly the xml
    return np.array([p.I1 + p.m1*p.c1**2 + p.m2*p.L1**2,
                     p.I2 + p.m2*p.c2**2,
                     p.m2*p.L1*p.c2,
                     p.m1*p.c1 + p.m2*p.L1,
                     p.m2*p.c2,
                     0.0, damping, damping, 0.0, 0.0])

def fit_with_gain(Y1, Y2, u1, u2, p5):
    # motors give ki*ui, so ki ui = Yi theta
    # p5 = m2 c2 is known (weighed link 2), move its column to the right side
    # Yrest thetarest - ki ui = -Yp5*p5
    # unknowns x = [9 theta, k1, k2]

    rest = [i for i in range(10) if i != 4]
    N = len(u1)
    A = np.zeros((2*N, 11))
    b = np.zeros(2*N)

    A[:N, :9] = Y1[:, rest]         # joint 1 rows
    A[:N, 9] = -u1
    b[:N] = -Y1[:, 4] * p5

    A[N:, :9] = Y2[:, rest]         # joint 2 rows
    A[N:, 10] = -u2
    b[N:] = -Y2[:, 4] * p5

    x = fit(A, b)
    std = param_std(A, noise_std(A, b, x))
    theta = np.insert(x[:9], 4, p5)             # put p5 back in its slot
    theta_std = np.insert(std[:9], 4, 0.0)      # p5 was measured, not fitted
    return theta, x[9:], theta_std, std[9:]


if __name__ == "__main__":
    # weigh link 1 from fake torque readings, good angles vs bad angles
    true = np.array([-0.604, 0.020])     # -mgc, sensor offset
    sigma = 0.005                        # N.m torque noise
    rng = np.random.default_rng(0)

    for name, angles in (("good", [0, 60, 90, 120, 180]), ("bad", [-20, -10, 0, 10, 20])):
        A = holding_regressor(np.deg2rad(angles))
        b = A @ true + rng.normal(0, sigma, len(angles))
        theta = fit(A, b)

        print(f"--- {name} angles {angles}")
        print("cond(A)          ", round(np.linalg.cond(A), 1))
        print("theta            ", theta.round(4), " true", true)
        print("A^T r (should be 0)", (A.T @ residuals(A, b, theta)).round(12))

        # redo the experiment 5000 times, does the spread match param_std?
        B = A @ true[:, None] + rng.normal(0, sigma, (len(angles), 5000))
        thetas = fit(A, B)               # lstsq does all 5000 columns at once
        print("predicted std    ", param_std(A, sigma).round(4))
        print("actual std (5000)", thetas.std(axis=1).round(4))
