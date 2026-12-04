"""
Make the arm move in a rich way, then clean the logs for sysid 

excite: track a multisine (4 sines per joint) so every column of Y gets exercised, not just one pose or one speed

clean: noisy q -> zero phase low-pass -> differentiate twice -> q. ,q.. ,
drop the samples where a joint is nearly still (coulumb sign is unreliable there)

"""

import numpy as np 
from scipy.signal import butter, filtfilt 
from control import design_gains, i_eff
from dynamics import gravity 

FREQS = np.array([0.2, 0.45, 0.8, 1.3])      # Hz, joint 2 uses these x1.1 so they don't line up
CENTER = np.array([0.3, 0.4])                # rad, middle of the motion


def multisine(seed, center=CENTER):
    # random amplitudes + phases, returns ref(t) -> (q_ref, qd_ref)
    r = np.random.default_rng(seed)
    w = 2*np.pi*np.vstack([FREQS, 1.1*FREQS])            # rad/s, row per joint
    A = np.vstack([r.uniform(0.15, 0.35, 4), r.uniform(0.20, 0.45, 4)])
    ph = r.uniform(0, 2*np.pi, (2, 4))
    center = np.asarray(center, dtype=float)

    def ref(t):
        q = center + np.sum(A*np.sin(w*t + ph), axis=1)
        qd = np.sum(A*w*np.cos(w*t + ph), axis=1)
        return q, qd

    return ref


def tracker(ref, wn=12.0, g_fn=gravity):
    # PD on the moving reference + (nominal) gravity comp
    # wn 12 stays calm with the 20 ms delay (stage 3 limit was ~30)
    Kp, Kd = design_gains(wn, 1.0, i_eff(CENTER))

    def controller(t, q, qd):
        q_r, qd_r = ref(t)
        return g_fn(q) + Kp*(q_r - q) + Kd*(qd_r - qd)

    return controller


def collect(arm, seed, T):
    # one excitation run on whatever arm (sim or real), same log format as sim.run
    ref = multisine(seed)
    q0, _ = ref(0.0)
    return arm.run(tracker(ref), T=T, q0=q0, seed=seed)


def lowpass(x, dt, fc):
    # 4th order butterworth run forwards AND backwards -> no phase lag (offline only)
    b, a = butter(4, fc / (0.5/dt))
    return filtfilt(b, a, x, axis=0)


def clean(log, fc=8.0, vmin=0.05, trim=200):
    # returns q, q^., q^.., tau ready for the regressor
    # SAME filter on tau as on q, so both see the same lag/shape
    dt = log["t"][1] - log["t"][0]
    q = lowpass(log["q"], dt, fc)
    qd = np.gradient(q, dt, axis=0)
    qdd = np.gradient(qd, dt, axis=0)
    tau = lowpass(log["tau"], dt, fc)

    keep = np.all(np.abs(qd) > vmin, axis=1)
    keep[:trim] = keep[-trim:] = False          # filter edges are junk
    return q[keep], qd[keep], qdd[keep], tau[keep]
