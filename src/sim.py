"""
sim loop: run any controller on the mujoco arm and log what happened 
controller(t, q, q^. ) -> tau, log has t, q,  q^., tau (tau = what was actually applied)
replay() shows a log in the mujoco viewer
"""

import time 
import mujoco
import numpy as np 

def run(model, controller, T, q0, qd0=(0,0)):
    # fresh data every run so nothing leaks between runs 
    data = mujoco.MjData(model)
    data.qpos[:] = q0
    data.qvel[:] = qd0
    mujoco.mj_forward(model, data)

    dt = model.opt.timestep
    N = int(round(T/ dt))
    lo, hi = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]

    log = {
            "t" : np.zeros(N),
            "q" : np.zeros((N, model.nq)),
            "qd" : np.zeros((N, model.nv)),
            "tau" : np.zeros((N, model.nu))
            }

    for k in range(N):
        t = data.time
        q = data.qpos.copy()
        qd = data.qvel.copy()

        tau = np.clip(controller(t, q, qd), lo, hi)

        log["t"][k] = t
        log["q"][k] = q
        log["qd"][k] = qd
        log["tau"][k] = tau

        data.ctrl[:] = tau
        mujoco.mj_step(model, data)

    return log 

def zero_torque(t, q, qd):
    # motors off, arm falls/swings

    return np.zeros(2)

def replay(model, logs, speed=1.0, pause=1.0):
    # play logged runs back in ONE mujoco viewer window, one after the other
    # logs = one log or a list of logs
    # only ever open one viewer per python process, a second one segfaulted on fedora
    # window stays open on the last frame until you close it
    import mujoco.viewer

    if isinstance(logs, dict):
        logs = [logs]

    data = mujoco.MjData(model)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        for log in logs:
            start = time.time()
            for k in range(0, len(log["t"]), 8): # every 8th step ~ 60 fps
                if not viewer.is_running():
                    return
                data.qpos[:] = log["q"][k]

                mujoco.mj_forward(model, data) # just pose, no physics
                viewer.sync()

                lag = log["t"][k] / speed - (time.time() - start)
                if lag > 0:
                    time.sleep(lag)

            time.sleep(pause)   # hold the end pose a sec before the next run

        # keep the window up until it's closed
        while viewer.is_running():
            time.sleep(0.05)

if __name__ == "__main__":
    from pathlib import Path 

    xml = Path(__file__).resolve().parents[1] / "models" / "two_link.xml"
    model = mujoco.MjModel.from_xml_path(str(xml))
    log = run(model, zero_torque, T=10.0, q0=(0,0))
    replay(model, log)

