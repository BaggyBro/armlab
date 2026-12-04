# armlab

A 2-link arm, built up from the maths. I derived the kinematics and dynamics by hand, checked every piece against MuJoCo, and then used them to identify a "real" arm whose physics I didn't know.

The "real" arm is not hardware. It's a simulated copy of the same arm with hidden changes: heavier/lighter links, different damping, Coulomb friction, rotor inertia, motor gains that are a few % off, 20 ms of sensor latency and encoder noise. The true values sit behind `reveal()` and only get opened after the fit is done.

## What's in here

| stage | what | files |
|---|---|---|
| 1 | rotations, homogeneous transforms | `geometry.py` |
| 2 | forward/inverse kinematics, Jacobian (checked against MuJoCo) | `kinematics.py` |
| 3 | dynamics M(q)q̈ + C(q,q̇)q̇ + g(q), sim loop, PD + gravity compensation | `dynamics.py`, `sim.py`, `control.py` |
| 3 | the hidden "real" arm | `real_arm.py` |
| 4 | system identification | `sysid.py`, `excite.py`, `identify.py` |

## Stage 4: identifying the hidden arm

**Model.** Torque is linear in the physical parameters, even though it's nonlinear in q:

    k · u = Y(q, q̇, q̈) · θ

θ has 10 parameters: 5 inertia/gravity combinations, rotor inertia of joint 2, viscous and Coulomb friction on each joint. Rotor inertia of joint 1 can't be separated from link 1's inertia (same column), so they're fitted as one.

**Motor gain problem.** If you double θ and the motor gains k together, the data looks exactly the same. So least squares alone can't find the scale. I weigh link 2 (1 g noise) which fixes m2·c2, and then solve for the other 9 parameters plus both motor gains.

**Data.** The arm tracks a multisine (4 sines per joint) for 30 s. q is low-passed at 8 Hz with a zero-phase filter, differentiated twice for q̇ and q̈, and τ goes through the same filter. Samples where a joint is nearly still get dropped, since the friction sign is meaningless there.

**Testing.** A second 15 s run with different sines, never used in the fit.

## Results

One hidden arm, one train/test split.

| | XML model | identified |
|---|---|---|
| torque error on the unseen run, joint 1 / 2 (RMS, N·m) | 0.039 / 0.037 | 0.014 / 0.007 |
| joint 2 holding error at q = 0, ωn 15 | 3.8° | 1.5° |

- Inertia and gravity parameters: within 1% of the true values. Motor gains: within 0.8%.
- Without weighing a link (assume k = 1), the same parameters come out 5 to 6% off.
- Link 2 weighed 373 g. The XML says 348 g.

What didn't work as well:

- Rotor inertia of joint 2 is 27% off and Coulomb friction up to 24% off. Rotor inertia is about 5% of joint 2's inertia, so it barely shows up in the torque. For friction, the sign(q̇) model doesn't match MuJoCo's stiction-like friction near zero speed.
- The ±std that least squares prints is 10 to 15× smaller than the real error. It assumes every sample is independent, and after filtering they aren't.
- The 1.5° left over is stiction. A better model won't remove it, integral action would.

## Run it

    python3 -m pytest -q
    python3 src/identify.py

Needs numpy, scipy, matplotlib, mujoco.

## Next

- latency estimation and multi-rate sensors
- an episode data pipeline (schema, validation, splits)
- repeat the identification over several seeds instead of one
- swap the simulated twin for a real arm
