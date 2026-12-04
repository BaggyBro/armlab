"""
Stage 3e: the "real" arm (pretend hardware)

same arm as two_link.xml but NOT the same physics, like a real robot vs its CAD model:
  - link masses / inertias a bit off
  - different joint damping, plus coulomb friction (frictionloss) and armature (motor rotor inertia)
  - motor torque constant a bit off (you ask for 1 N.m, you get 0.9x or 1.1x)
  - 20 ms latency: the controller always sees the arm as it was 20 ms ago
  - sensor noise on q and q^.

"""
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

XML = Path(__file__).resolve().parents[1] / "models" / "two_link.xml"

SECRET_SEED = 7_294_031
LATENCY = 0.020          # s, sensor -> controller -> motor
NOISE_Q = 0.001          # rad, ~0.06 deg, like a decent encoder
NOISE_QD = 0.02          # rad/s, velocity from differencing is noisier


def _secret_params():
    # draw the hidden physics, same seed -> same arm every time
    r = np.random.default_rng(SECRET_SEED)
    return {
        "mass_scale":   r.uniform(0.92, 1.08, 2),       # per link
        "damping":      r.uniform(0.02, 0.12, 2),       # N.m.s/rad
        "frictionloss": r.uniform(0.005, 0.03, 2),      # N.m, coulomb
        "armature":     r.uniform(0.0001, 0.0006, 2),   # kg.m^2, reflected rotor inertia
        "motor_gain":   r.uniform(0.93, 1.07, 2),       # actual torque / commanded torque
    }

def weigh_link2(seed=None):
    # take link 2 off and put it on a kitchen scale (1 g noise)
    # stage 4 needs ONE directly measured number to pin the motor-gain scale
    m2 = mujoco.MjModel.from_xml_path(str(XML)).body("link2").mass[0]
    true = m2 * _secret_params()["mass_scale"][1]
    return float(true + np.random.default_rng(seed).normal(0, 0.001))

def reveal():
    # the answer key, ONLY after stage 4
    return {k: v.copy() for k, v in _secret_params().items()}


def _build_model():
    # nominal xml + secret changes applied on top
    p = _secret_params()
    m = mujoco.MjModel.from_xml_path(str(XML))
    for i, body in enumerate(("link1", "link2")):
        b = m.body(body).id
        m.body_mass[b] *= p["mass_scale"][i]
        m.body_inertia[b] *= p["mass_scale"][i]     # same shape, just denser
    m.dof_damping[:] = p["damping"]
    m.dof_frictionloss[:] = p["frictionloss"]
    m.dof_armature[:] = p["armature"]
    m.actuator_gear[:, 0] = p["motor_gain"]
    return m


class RealArm:
    # same run() as sim.run, but you only ever see what the sensors say

    def __init__(self):
        self._model = _build_model()
        self.dt = self._model.opt.timestep
        self.delay_steps = int(round(LATENCY / self.dt))     # 10 steps
        self.ctrlrange = self._model.actuator_ctrlrange.copy()

    def run(self, controller, T, q0, qd0=(0, 0), seed=None):
        # seed only controls the sensor noise, the arm itself is always the same
        m = self._model
        data = mujoco.MjData(m)
        data.qpos[:] = q0
        data.qvel[:] = qd0
        mujoco.mj_forward(m, data)

        rng = np.random.default_rng(seed)
        N = int(round(T / self.dt))
        lo, hi = self.ctrlrange[:, 0], self.ctrlrange[:, 1]

        log = {
            "t":   np.zeros(N),
            "q":   np.zeros((N, 2)),     # measured (noisy), NOT the true angle
            "qd":  np.zeros((N, 2)),
            "tau": np.zeros((N, 2)),     # commanded (clipped), NOT what the motor really gave
        }

        # readings waiting to reach the controller, pre-filled with the start reading
        pipe = deque()

        for k in range(N):
            t = data.time
            q_meas = data.qpos + rng.normal(0, NOISE_Q, 2)
            qd_meas = data.qvel + rng.normal(0, NOISE_QD, 2)
            pipe.append((q_meas, qd_meas))

            # controller gets the reading from 20 ms ago (or the oldest one at the start)
            if len(pipe) > self.delay_steps:
                q_old, qd_old = pipe.popleft()
            else:
                q_old, qd_old = pipe[0]

            tau = np.clip(controller(t, q_old, qd_old), lo, hi)

            log["t"][k] = t
            log["q"][k] = q_meas
            log["qd"][k] = qd_meas
            log["tau"][k] = tau

            data.ctrl[:] = tau          # motor_gain (gear) scales it inside mujoco
            mujoco.mj_step(m, data)

        return log


if __name__ == "__main__":
    # 15 settles (but look at joint 2's offset), 30 starts to shake, 45 shakes hard
    # the sim arm (no delay) is calm at all three, the 20 ms delay is what does it
    from control import design_gains, i_eff, pd_gravity
    from sim import replay

    arm = RealArm()
    nominal = mujoco.MjModel.from_xml_path(str(XML))     # only used to draw it

    q_des = np.zeros(2)
    start = np.deg2rad([30.0, 20.0])
    logs = []
    for wn in (15, 30, 45):
        Kp, Kd = design_gains(wn, 1.0, i_eff(q_des))
        log = arm.run(pd_gravity(q_des, Kp, Kd), T=4.0, q0=start, seed=0)
        last = np.rad2deg(log["q"][-500:])                 # last 1 s
        # noise alone gives about +-0.17 deg, anything much bigger is real shaking
        print(f"wn {wn}:  mean error (deg) {last.mean(0).round(2)}   "
              f"still swinging +- (deg) {(np.ptp(last, axis=0) / 2).round(2)}")
        logs.append(log)

    # all three in one window: wn 15, then 30, then 45
    replay(nominal, logs)
