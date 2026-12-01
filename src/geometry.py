import numpy as np 

def rot_x(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0],
                      [0, c, -s],
                      [0, s, c]])
def rot_y(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s],
                      [0 ,1, 0],
                      [-s, 0, c]])
def rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0],
                      [s, c, 0],
                      [0 ,0, 1]])

def make_T(R, p):
    T = np.eye(4)          
    T[:3, :3] = R          
    T[:3, 3] = p           
    return T


def inv_T(T):
    R = T[:3, :3]
    p = T[:3, 3]
    return make_T(R.T, -R.T @ p)     


def transform_point(T, p):
    return (T @ np.append(p, 1.0))[:3]      


def transform_direction(T, d):
    return (T @ np.append(d, 0.0))[:3]      



def quat_wxyz_to_xyzw(q):
    q = np.asarray(q, dtype=float)
    return q[[1, 2, 3, 0]]       


def quat_xyzw_to_wxyz(q):
    q = np.asarray(q, dtype=float)
    return q[[3, 0, 1, 2]]       



def quat_to_R(q):
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)   
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)],
    ])



def same_rotation(q1, q2, tol=1e-6):
    q1 = np.asarray(q1, dtype=float) / np.linalg.norm(q1)
    q2 = np.asarray(q2, dtype=float) / np.linalg.norm(q2)
    return abs(np.dot(q1, q2)) > 1 - tol      


def is_rotation(R, tol=1e-6):
    R = np.asarray(R, dtype=float)
    orthonormal = np.allclose(R.T @ R, np.eye(3), atol=tol)   
    proper = abs(np.linalg.det(R) - 1.0) < tol                
    return orthonormal and proper

