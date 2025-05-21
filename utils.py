from typing import List, Tuple

import numpy as np
from numpy.typing import NDArray


def get_euclidean_distance(a: NDArray[float], b: NDArray[float]) -> NDArray[float]:
    return np.sqrt(np.sum((a - b)**2, axis=-1))


def get_angle(a, b, c):
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.arccos(cosine_angle)


def get_point_on_circle(center: NDArray[float],
                        radius: float,
                        angle: float,
                        reference_point: NDArray[float]) -> NDArray[float]:
    reference_angle = np.sign(reference_point[0] - center[0]) * get_angle(reference_point - center, np.array([0, 0]), np.array([0, -1]))
    theta = angle + reference_angle
    return np.array([center[0] + radius * np.cos(theta), center[1] + radius * np.sin(theta)])


def flatten_ll(ll: List[List]) -> List:
    return [i for l in ll for i in l]


def flatten_tll(tll: Tuple[List[List]]) -> List:
    return flatten_ll([flatten_ll(ll) for ll in tll])