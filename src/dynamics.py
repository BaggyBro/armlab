"""
Rigid Body Dynamics of 2-link arm, written by hand
M(q) q^.. + C(q, q^.) q^. + g(q) = tau

only numpy here, mujoco is just used in the tests to check it
mujoco convention: +q turns the arm DOWN, so holding torque comes out negative
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ArmParams:
    # Physical Params (read off two_link.xml, keep all the digits)
    # I1, I2 are about each link's COM, capsule values not rod formula
    L1: float = 0.30
    m1: float = 0.41050144
    c1: float = 0.15
    I1: float = 0.0036998746

    m2: float = 0.34766959
    c2: float = 0.125
    I2: float = 0.0022594544
    G: float = 9.81


NOMINAL = ArmParams()

def mass_matrix(q, p=NOMINAL):
    # M(q) in 2x2 form, only depends on q2 (elbow angle)
    M11 = p.I1 + p.I2 + p.m1*p.c1**2 + p.m2*(p.L1**2 + p.c2**2 + 2*p.L1*p.c2*np.cos(q[1]))
    M12 = M21 = p.I2 + p.m2 * (p.c2**2 + p.L1*p.c2*np.cos(q[1]))
    M22 = p.I2 + p.m2*p.c2**2

    return np.array([[M11, M12],
                     [M21, M22]])

def coriolis(q, qd, p=NOMINAL):
    # Coriolis + Centrifugal, gives the vector C(q, q^.) q^. not the matrix
    h = p.m2*p.L1*p.c2*np.sin(q[1])
    return np.array([-h* (2*qd[0]*qd[1] + qd[1]**2),
                     h*qd[0]**2])

def gravity(q, p=NOMINAL):
    # g(q) term
    return -p.G * np.array([(p.m1*p.c1 + p.m2*p.L1) * np.cos(q[0]) + p.m2*p.c2*np.cos(q[0] + q[1]),
                            p.m2*p.c2*np.cos(q[0] + q[1])])

def bias(q, qd, p=NOMINAL):
    # C(q, q^)q^. + g(q), same thing as mujoco's qfrc_bias
    return coriolis(q, qd, p) + gravity(q, p)

def forward_dynamics(q, qd, tau, p=NOMINAL, damping=(0, 0)):
    # q^.. = M^-1 (tau-Cq^. - g - bq^.)
    rhs = np.asarray(tau) - bias(q,qd, p) - np.asarray(damping) * np.asarray(qd)
    return np.linalg.solve(mass_matrix(q, p), rhs)

def energy(q, qd, p=NOMINAL):
    # total energy E = KE + PE
    # KE = 1/2 q^.T M q^.
    # PE = -G (Asinq1+Bsin(q1+q2)), minus because +q is down, so COMs drop
    qd = np.asarray(qd)
    KE = 0.5 * qd @ mass_matrix(q, p) @ qd
    PE = -p.G * ((p.m1*p.c1 + p.m2*p.L1) * np.sin(q[0]) + p.m2*p.c2*np.sin(q[0] +q[1]))
    return KE + PE

    
