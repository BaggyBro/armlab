"""
PD + gravity compesation 
tau = g(q) + Kp(q_des - q) - Kd q^.

near the target, each joint acts like Ieff e^.. + Kde^. + Kp e = 0
"""

import numpy as np 
from dynamics import gravity, mass_matrix

def i_eff(q):
    # inertia a joint feels when the other joint is free to move = 1 / diag(M^-1)
    # smaller than M_ii (other than joint locked), thats the coupling trap 

    return 1 / np.diag(np.linalg.inv(mass_matrix(q)))

def design_gains(wn, zeta, I):
    # pick how fast wn and how damped zeta, read off the gains 
    # Kp = I wn^2, Kd = 2 zeta I wn 
    I = np.asarray(I, dtype=float)
    return I*wn**2, 2*zeta*I*wn

def no_gravity(q):
    # for PD only runs
    return np.zeros(2)

def pd_gravity(q_des, Kp, Kd, g_fn=gravity):
    # returns a controller(t, q, q^.) that run() can use directly 
    q_des = np.asarray(q_des, dtype=float)
    Kp = np.asarray(Kp, dtype=float)
    Kd = np.asarray(Kd, dtype=float)

    def controller(t, q, qd):
        return g_fn(q) + Kp * (q_des - q) - Kd * qd

    return controller 

if __name__ == "__main__":
    from pathlib import Path 
    import mujoco
    from sim import replay, run 

    xml = Path(__file__).resolve().parents[1] / "models" / "two_link.xml"
    model = mujoco.MjModel.from_xml_path(str(xml))

    q_des = np.array([0, 0]) # hardest pose, straight out 
    Kp, Kd = design_gains(15, 1, i_eff(q_des))
    print("Kp", Kp.round(4), "Kd", Kd.round(4))

    start = np.deg2rad([60, 30])
    # 3 s, it needs ~0.5 s to settle, 0.3 s cuts it off mid-swing
    log_g = run(model, pd_gravity(q_des, Kp, Kd), T=3.0, q0=start)
    print("with g comp, ended at (deg): ", np.rad2deg(log_g["q"][-1]).round(3))

    log_pd = run(model, pd_gravity(q_des, Kp, Kd, g_fn=no_gravity), T=3.0, q0=start)
    print("PD only, ended at (deg): ", np.rad2deg(log_pd["q"][-1]).round(3))

    # both in one window: first g comp, then PD only (close the window to quit)
    replay(model, [log_g, log_pd])



