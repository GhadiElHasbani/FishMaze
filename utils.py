from typing import List, Tuple, Dict

import numpy as np
import shapely
from matplotlib import pyplot as plt
from numpy.typing import NDArray


def get_euclidean_distance(a: NDArray[float], b: NDArray[float]) -> NDArray[float]:
    return np.sqrt(np.sum((a - b)**2, axis=-1))


def get_angle(a, b, c):
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.arccos(cosine_angle)


def get_angular_speed(x: NDArray[float],
                      y: NDArray[float],
                      dt: float = 1.):

    vx = np.diff(x) / dt
    vy = np.diff(y) / dt

    # Direction of movement
    angle = np.arctan2(vy, vx)

    # Unwrap angles so they don't jump at +/- pi
    angle = np.unwrap(angle)

    # Change in direction per unit time
    angular_velocity = np.diff(angle) / dt

    return np.abs(angular_velocity) #rad/unit time


def summarize_every_n(values, n: int, func=np.mean, args: Dict = None):
    if args is None:
        args = {}
    return np.array([
        func(values[i:i+n], **args)
        for i in range(0, len(values), n)
    ])


def summarize_overlapping_trials(
    values,
    trial_size,
    window_size,
    overlap,
    func,
    args=None,
    return_trial_ids=False,
    return_n_observations=False
):
    """
    Apply `func` to overlapping windows within each trial.

    Optionally returns:
        - trial IDs
        - number of original (non-padded) observations
          contributing to each window
    """

    if not 0 <= overlap < 1:
        raise ValueError(
            "overlap must be >= 0 and < 1"
        )

    if trial_size < 1 or window_size < 1:
        raise ValueError(
            "trial_size and window_size must be >= 1"
        )

    if window_size > trial_size:
        raise ValueError(
            "window_size cannot be larger than trial_size"
        )

    step = int(window_size * (1 - overlap))

    if step < 1:
        raise ValueError(
            "window_size and overlap result in a step size < 1"
        )

    values = np.asarray(values)

    if values.ndim == 0:
        raise ValueError(
            "values must contain at least one dimension"
        )

    # ------------------------------------------------------------
    # Store original number of observations
    # BEFORE padding
    # ------------------------------------------------------------

    original_n_observations = values.shape[0]

    remainder = original_n_observations % trial_size

    # Number of observations in the final incomplete trial
    if remainder == 0:
        final_trial_n_observations = trial_size
    else:
        final_trial_n_observations = remainder

    # ------------------------------------------------------------
    # Pad incomplete final trial
    # ------------------------------------------------------------

    if remainder != 0:

        missing = trial_size - remainder

        pad_width = (
            [(0, missing)]
            + [(0, 0)] * (values.ndim - 1)
        )

        values = np.pad(
            values,
            pad_width,
            mode="edge"
        )

    # ------------------------------------------------------------
    # Split into trials and create windows
    # ------------------------------------------------------------

    summaries = []
    trial_ids = []
    n_observations = []

    n_trials = values.shape[0] // trial_size

    for trial_idx in range(n_trials):

        trial_start = trial_idx * trial_size
        trial_end = trial_start + trial_size

        trial_values = values[
            trial_start:trial_end
        ]

        # Number of REAL observations in this trial
        # (not including padding)
        if trial_idx == n_trials - 1:
            trial_original_length = (
                final_trial_n_observations
            )
        else:
            trial_original_length = trial_size

        for start in range(
            0,
            trial_size - window_size + 1,
            step
        ):

            window = trial_values[
                start:start + window_size
            ]

            if args is None:
                summary = func(window)
            else:
                summary = func(window, **args)

            summaries.append(summary)

            # Trial numbering starts at 1
            trial_ids.append(
                trial_idx + 1
            )

            # ------------------------------------------------
            # Number of ORIGINAL observations in this window
            # ------------------------------------------------
            valid_start = start

            valid_end = min(
                start + window_size,
                trial_original_length
            )

            n_valid = max(
                0,
                valid_end - valid_start
            )

            n_observations.append(
                n_valid
            )

    # ------------------------------------------------------------
    # Return requested outputs
    # ------------------------------------------------------------

    outputs = [summaries]

    if return_trial_ids:
        outputs.append(trial_ids)

    if return_n_observations:
        outputs.append(n_observations)

    if len(outputs) == 1:
        return outputs[0]

    return tuple(outputs)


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


def uniform_distribution(n_sample: int,
                         min_lim: float,
                         max_lim: float) -> NDArray:
    return np.random.uniform(min_lim, max_lim, n_sample)


def normal_distribution(n_sample: int,
                        mean: float,
                        std: float,
                        bounds: Tuple[float, float] = None) -> NDArray:
    sample = np.random.normal(mean, std, n_sample)

    if bounds is not None:
        while not np.all(bounds[0] < sample < bounds[1]):
            sample = np.random.normal(mean, std, n_sample)

    return sample


def binomial_distribution(n_sample: int,
                          n: int,
                          p: float,
                          bounds: Tuple[float, float] = None) -> NDArray:
    sample = np.random.binomial(n=n, p=p, size=n_sample)

    if bounds is not None:
        while not np.all(bounds[0] < sample) and np.all(sample < bounds[1]):
            sample = np.random.binomial(n=n, p=p, size=n_sample)

    return sample


import numpy as np
import matplotlib.pyplot as plt

from shapely.geometry import Polygon, box
from shapely.ops import unary_union


def create_occupancy_map(
    trajectory: NDArray[float],
    boundary: shapely.Polygon,
    closed_obstacles: List[shapely.Polygon] = None,
    resolution: float = 5.,
) -> float:
    """
    Create an occupancy map from an agent trajectory.

    A grid cell is considered valid if:
        1. The entire cell is inside the boundary polygon, AND
        2. The entire cell is NOT covered by a closed obstacle.

    Parameters
    ----------
    trajectory : np.ndarray, shape (N, 2)
        Agent trajectory as [[x1, y1], [x2, y2], ...].

    boundary : shapely Polygon
        Polygon defining the region in which the occupancy map exists.

    closed_obstacles : list of shapely Polygon, optional
        Obstacles whose interiors should be excluded.

    resolution : float
        Width/height of each occupancy grid cell.

    Returns
    -------
    occupancy : np.ndarray, shape (ny, nx)
        Number of trajectory samples in each valid cell.
        Invalid cells contain np.nan.

    valid : np.ndarray, shape (ny, nx)
        Boolean mask indicating valid occupancy cells.

    x_centers : np.ndarray
        X coordinate of each column center.

    y_centers : np.ndarray
        Y coordinate of each row center.

    extent : tuple
        (minx, maxx, miny, maxy)
    """

    # ------------------------------------------------------------
    # 1. Validate inputs
    # ------------------------------------------------------------

    trajectory = np.asarray(trajectory, dtype=float)

    if trajectory.ndim != 2 or trajectory.shape[1] != 2:
        raise ValueError(
            "trajectory must have shape (N, 2)"
        )

    trajectory = trajectory[
        np.all(np.isfinite(trajectory), axis=1)
    ]

    if not isinstance(boundary, Polygon):
        raise TypeError(
            "boundary must be a Shapely Polygon"
        )

    if not boundary.is_valid:
        boundary = boundary.buffer(0)

    # ------------------------------------------------------------
    # 2. Combine all obstacles
    # ------------------------------------------------------------

    if closed_obstacles:
        cleaned_obstacles = []

        for obstacle in closed_obstacles:

            if obstacle.is_empty:
                continue

            if not obstacle.is_valid:
                obstacle = obstacle.buffer(0)

            cleaned_obstacles.append(obstacle)

        if cleaned_obstacles:
            obstacles = unary_union(cleaned_obstacles)
        else:
            obstacles = None

    else:
        obstacles = None

    # ------------------------------------------------------------
    # 3. Define grid
    # ------------------------------------------------------------

    minx, miny, maxx, maxy = boundary.bounds

    nx = int(np.ceil((maxx - minx) / resolution))
    ny = int(np.ceil((maxy - miny) / resolution))

    # Cell centers
    x_centers = (
        minx + (np.arange(nx) + 0.5) * resolution
    )

    y_centers = (
        miny + (np.arange(ny) + 0.5) * resolution
    )

    # ------------------------------------------------------------
    # 4. Determine valid cells
    # ------------------------------------------------------------

    valid = np.zeros((ny, nx), dtype=bool)

    for iy in range(ny):
        for ix in range(nx):

            x0 = minx + ix * resolution
            y0 = miny + iy * resolution

            cell = box(
                x0,
                y0,
                x0 + resolution,
                y0 + resolution,
            )

            # ------------------------------------------------
            # Cell must be COMPLETELY inside boundary
            # ------------------------------------------------

            if not boundary.covers(cell):
                continue

            # ------------------------------------------------
            # Cell is invalid only if it is COMPLETELY
            # covered by an obstacle
            # ------------------------------------------------

            if obstacles is not None and obstacles.covers(cell):
                continue

            valid[iy, ix] = True

    # ------------------------------------------------------------
    # 5. Create occupancy array
    # ------------------------------------------------------------

    occupancy = np.zeros(
        (ny, nx),
        dtype=float
    )

    # ------------------------------------------------------------
    # 6. Convert trajectory coordinates to grid indices
    # ------------------------------------------------------------

    x = trajectory[:, 0]
    y = trajectory[:, 1]

    ix = np.floor(
        (x - minx) / resolution
    ).astype(int)

    iy = np.floor(
        (y - miny) / resolution
    ).astype(int)

    # Keep only trajectory points inside the grid
    inside_grid = (
        (ix >= 0)
        & (ix < nx)
        & (iy >= 0)
        & (iy < ny)
    )

    ix = ix[inside_grid]
    iy = iy[inside_grid]

    # ------------------------------------------------------------
    # 7. Count trajectory samples
    # ------------------------------------------------------------

    np.add.at(
        occupancy,
        (iy, ix),
        1
    )

    # ------------------------------------------------------------
    # 8. Remove invalid cells
    # ------------------------------------------------------------

    occupancy[~valid] = np.nan

    # ------------------------------------------------------------
    # 9. Normalize occupancy counts
    # ------------------------------------------------------------

    total_occupancy = np.nansum(occupancy)

    if total_occupancy > 0:
        occupancy_probability = occupancy / total_occupancy
    else:
        occupancy_probability = np.full_like(
            occupancy,
            np.nan
        )

    # ------------------------------------------------------------
    # 10. Compute spatial entropy
    # ------------------------------------------------------------

    # Only consider valid cells with non-zero probability
    probabilities = occupancy_probability[
        np.isfinite(occupancy_probability)
        & (occupancy_probability > 0)
        ]

    if len(probabilities) > 0:
        spatial_entropy = -np.sum(
            probabilities * np.log(probabilities)
        )
    else:
        spatial_entropy = np.nan

    # ------------------------------------------------------------
    # 11. Normalized spatial entropy
    # ------------------------------------------------------------

    n_valid_cells = np.sum(valid)

    if n_valid_cells > 1 and np.isfinite(spatial_entropy):
        normalized_spatial_entropy = (
                spatial_entropy / np.log(n_valid_cells)
        )
    else:
        normalized_spatial_entropy = np.nan

    # ------------------------------------------------------------
    # 12. Return
    # ------------------------------------------------------------

    extent = (
        minx,
        maxx,
        miny,
        maxy,
    )

    return normalized_spatial_entropy

