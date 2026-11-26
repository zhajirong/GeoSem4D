"""Coordinate conversion used by the online detector and identity supervision."""
import numpy as np
from pyquaternion import Quaternion


def lidar_to_world(info):
    matrices = []
    for prefix in ('lidar2ego', 'ego2global'):
        transform = np.eye(4)
        transform[:3, :3] = Quaternion(info[prefix + '_rotation']).rotation_matrix
        transform[:3, 3] = info[prefix + '_translation']
        matrices.append(transform)
    return matrices[1] @ matrices[0]
