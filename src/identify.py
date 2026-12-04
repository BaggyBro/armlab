"""
Identify the hidden arm, test on a run it never saw, THEN reveal the answer
"""
import matplotlib.pyplot as plt
import numpy as np

from control import design_gains, i_eff, pd_gravity
from dynamics import NOMINAL as P, gravity
from excite import clean, collect
from real_arm import RealArm, reveal, weigh_link2
from sysid import G, PARAM_NAMES, arm_regressor, fit, fit_with_gain, nominal_theta


def predict(theta, k, q, qd, qdd):
    # torque command the model expects: u = Y theta / k
    Y1, Y2 = arm_regressor(q, qd, qdd)
    return np.column_stack([Y1 @ theta, Y2 @ theta]) / k


def gravity_from(theta, k):
    # identified gravity comp, same shape as dynamics.gravity but in command units
    def g_fn(q):
        c12 = np.cos(q[0] + q[1])
        return -G * np.array([theta[3]*np.cos(q[0]) + theta[4]*c12, theta[4]*c12]) / k
    return g_fn


def hold_offset(arm, g_fn, wn=15.0):
    # hold q = 0 from 3 starts, steady |error| in deg after settling
    Kp, Kd = design_gains(wn, 1.0, i_eff(np.zeros(2)))
    errs = []
    for start in ([0.5, 0.3], [-0.3, -0.4], [0.2, -0.5]):
        log = arm.run(pd_gravity(np.zeros(2), Kp, Kd, g_fn), T=3.0, q0=start, seed=0)
        errs.append(np.abs(np.rad2deg(log["q"][-500:].mean(axis=0))))
    return np.mean(errs, axis=0)


def true_theta(s):
    # answer key in theta form: mass_scale scales mass AND inertia, armature adds to p1
    ms = s["mass_scale"]
    m1, m2, I1, I2 = P.m1*ms[0], P.m2*ms[1], P.I1*ms[0], P.I2*ms[1]
    return np.array([I1 + m1*P.c1**2 + m2*P.L1**2 + s["armature"][0],
                     I2 + m2*P.c2**2, m2*P.L1*P.c2, m1*P.c1 + m2*P.L1, m2*P.c2,
                     s["armature"][1], *s["damping"], *s["frictionloss"]])


if __name__ == "__main__":
    arm = RealArm()

    # 1. train run -> fit
    q, qd, qdd, tau = clean(collect(arm, seed=1, T=30.0))
    Y1, Y2 = arm_regressor(q, qd, qdd)
    naive = fit(np.vstack([Y1, Y2]), np.concatenate([tau[:, 0], tau[:, 1]]))   # trap: k = 1
    m2 = weigh_link2(seed=0)
    theta, k, th_std, k_std = fit_with_gain(Y1, Y2, tau[:, 0], tau[:, 1], m2*P.c2)

    # 2. unseen run -> who predicts torque better?
    qt, qdt, qddt, taut = clean(collect(arm, seed=7, T=15.0))
    pred_nom = predict(nominal_theta(), np.ones(2), qt, qdt, qddt)
    pred_id = predict(theta, k, qt, qdt, qddt)
    rms_nom = np.sqrt(np.mean((pred_nom - taut)**2, axis=0))
    rms_id = np.sqrt(np.mean((pred_id - taut)**2, axis=0))

    # 3. closed loop: does the identified gravity comp hold q = 0 better?
    off_nom = hold_offset(arm, gravity)
    off_id = hold_offset(arm, gravity_from(theta, k))

    # 4. only now open the answer key
    s = reveal()
    th_true = true_theta(s)
    err = 100 * (theta - th_true) / np.abs(th_true)
    err_naive = 100 * (naive - th_true) / np.abs(th_true)

    print(f"kept {len(q)} train samples, link 2 weighed {m2*1000:.1f} g\n")
    print(f"{'param':7s}{'identified':>11s}{'+-std':>9s}{'true':>10s}{'err %':>8s}{'k=1 err %':>11s}")
    for i, name in enumerate(PARAM_NAMES):
        print(f"{name:7s}{theta[i]:11.5f}{th_std[i]:9.5f}{th_true[i]:10.5f}{err[i]:+8.1f}{err_naive[i]:+11.1f}")
    print(f"motor gain {k.round(4)} +- {k_std.round(4)}, true {s['motor_gain'].round(4)}")
    print(f"\nheld-out torque RMS (N.m): xml model {rms_nom.round(4)}, identified {rms_id.round(4)}"
          f" -> {(rms_nom/rms_id).round(1)}x better")
    print(f"hold q=0 at wn 15, |offset| deg: xml gravity {off_nom.round(2)}, identified {off_id.round(2)}")

    # 5. plot window: joint 2 torque on the unseen run
    t = np.arange(len(taut)) * 0.002
    w = t < 4.0
    plt.figure(figsize=(8, 4))
    plt.plot(t[w], taut[w, 1], "k", lw=2, label="measured (unseen run)")
    plt.plot(t[w], pred_nom[w, 1], label=f"xml model, RMS {rms_nom[1]:.3f}")
    plt.plot(t[w], pred_id[w, 1], "--", label=f"identified, RMS {rms_id[1]:.3f}")
    plt.xlabel("time in kept samples (s)")
    plt.ylabel("joint 2 command (N.m)")
    plt.title("Predicting torque on a run the fit never saw")
    plt.legend()
    plt.tight_layout()
    plt.show()
