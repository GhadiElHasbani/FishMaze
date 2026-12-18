import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import joblib

plt.rcParams["animation.ffmpeg_path"] = os.path.join(
    os.path.dirname(sys.executable),
    "ffmpeg"
)
# ============================================================
# FEATURES USED FOR UMAP
# ============================================================

FEATURE_COLUMNS = [
    "angular_speed_mean",
    "angular_speed_std",
    "time_spent_near_walls",
    "n_visits_near_walls",
    "n_exits_away_from_walls",
    "normalized_spatial_entropy",
    "time_spent_near_arc_0",
    "time_spent_near_arc_1",
    "n_visits_near_arc_0",
    "n_visits_near_arc_1",
    "n_exits_away_from_arc_0",
    "n_exits_away_from_arc_1",
]


# ============================================================
# MAIN FUNCTION
# ============================================================

def make_behavior_animation(
    test_data_path,
    scaler_path="behavioral_umap_scaler.pkl",
    umap_model_path="behavioral_umap_model.pkl",
    watershed_labels_path="watershed_labels.npy",
    watershed_x_edges_path="watershed_x_edges.npy",
    watershed_y_edges_path="watershed_y_edges.npy",
    training_umap_path=None,
    output_video=None,
    trial_size=8192,
    window_size=100,
    window_overlap=0.0,
    trajectory_trail_length=500,
    fps=10,
    bitrate=5000,
    dpi=150,
    duration=None,
):
    """
    Create an animation showing:

        LEFT:
            Agent trajectory, one observation at a time.

        RIGHT:
            Agent position in the trained UMAP space, with the
            current watershed cluster outlined.

    Parameters
    ----------
    test_data_path : str
        Directory containing:
            metrics_windowed.csv
            trajectory.csv

    scaler_path : str
        Path to saved StandardScaler.

    umap_model_path : str
        Path to saved UMAP model.

    watershed_labels_path : str
        Path to watershed_labels.npy.

    watershed_x_edges_path : str
        Path to watershed_x_edges.npy.

    watershed_y_edges_path : str
        Path to watershed_y_edges.npy.

    training_umap_path : str or None
        Optional path to a CSV containing training UMAP coordinates.
        The CSV must contain columns UMAP1 and UMAP2.

    output_video : str or None
        Output MP4 path. If None, saves inside test_data_path.

    trial_size : int
        Number of trajectory observations in one trial.

    window_size : int
        Number of observations summarized by one metric window.

    window_overlap : float
        Fractional overlap between metric windows.

    trajectory_trail_length : int
        Number of trajectory observations visible behind the
        current position.

    fps : int
        Frames per second of output video.

    bitrate : int
        FFmpeg bitrate.

    dpi : int
        Output video DPI.
    """

    # ========================================================
    # PATHS
    # ========================================================

    metrics_path = os.path.join(
        test_data_path,
        "metrics_windowed.csv"
    )

    trajectory_path = os.path.join(
        test_data_path,
        "trajectory.csv"
    )

    if output_video is None:
        output_video = os.path.join(
            test_data_path,
            "test_agent_behavioral_trajectory.mp4"
        )

    # ========================================================
    # CHECK FILES
    # ========================================================

    required_files = [
        metrics_path,
        trajectory_path,
        scaler_path,
        umap_model_path,
        watershed_labels_path,
        watershed_x_edges_path,
        watershed_y_edges_path,
    ]

    for path in required_files:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Could not find:\n{path}"
            )

    # ========================================================
    # LOAD DATA
    # ========================================================

    print("\nLoading test-agent data...")

    test_metrics = pd.read_csv(
        metrics_path
    )

    trajectory = pd.read_csv(
        trajectory_path
    )

    print(
        f"Metrics:    {test_metrics.shape}"
    )

    print(
        f"Trajectory: {trajectory.shape}"
    )

    # ========================================================
    # CHECK TRAJECTORY
    # ========================================================

    if not {"X", "Y"}.issubset(
        trajectory.columns
    ):
        raise ValueError(
            "trajectory.csv must contain X and Y columns."
        )

    # ========================================================
    # LOAD UMAP MODEL
    # ========================================================

    print("\nLoading scaler and UMAP...")

    scaler = joblib.load(
        scaler_path
    )

    umap_model = joblib.load(
        umap_model_path
    )

    # ========================================================
    # CHECK FEATURES
    # ========================================================

    missing_features = [
        feature
        for feature in FEATURE_COLUMNS
        if feature not in test_metrics.columns
    ]

    if missing_features:
        raise ValueError(
            "Missing UMAP features:\n"
            + "\n".join(missing_features)
        )

    # ========================================================
    # PROJECT TEST DATA INTO TRAINED UMAP
    # ========================================================

    X_test = test_metrics[
        FEATURE_COLUMNS
    ].copy()

    if X_test.isna().any().any():
        raise ValueError(
            "Test metrics contain NaN values."
        )

    if np.isinf(
        X_test.to_numpy()
    ).any():
        raise ValueError(
            "Test metrics contain infinite values."
        )

    X_test_scaled = scaler.transform(
        X_test
    )

    test_embedding = umap_model.transform(
        X_test_scaled
    )

    test_metrics["UMAP1"] = (
        test_embedding[:, 0]
    )

    test_metrics["UMAP2"] = (
        test_embedding[:, 1]
    )

    # ========================================================
    # LOAD WATERSHED
    # ========================================================

    print("\nLoading watershed...")

    watershed_labels = np.load(
        watershed_labels_path
    )

    x_edges = np.load(
        watershed_x_edges_path
    )

    y_edges = np.load(
        watershed_y_edges_path
    )

    print(
        "Number of watershed states:",
        len(np.unique(watershed_labels))
    )

    # ========================================================
    # ASSIGN WATERSHED STATE TO EACH METRIC WINDOW
    # ========================================================

    test_x = test_metrics[
        "UMAP1"
    ].to_numpy()

    test_y = test_metrics[
        "UMAP2"
    ].to_numpy()

    n_grid_x = len(x_edges) - 1
    n_grid_y = len(y_edges) - 1

    x_idx = (
        np.searchsorted(
            x_edges,
            test_x,
            side="right"
        ) - 1
    )

    y_idx = (
        np.searchsorted(
            y_edges,
            test_y,
            side="right"
        ) - 1
    )

    x_idx = np.clip(
        x_idx,
        0,
        n_grid_x - 1
    )

    y_idx = np.clip(
        y_idx,
        0,
        n_grid_y - 1
    )

    test_metrics[
        "behavior_state"
    ] = watershed_labels[
        x_idx,
        y_idx
    ]

    # ========================================================
    # WINDOW STEP
    # ========================================================

    window_step = int(
        window_size *
        (1 - window_overlap)
    )

    if window_step < 1:
        raise ValueError(
            "window_size and window_overlap "
            "produce a step smaller than 1."
        )

    print(
        f"\nWindow size: {window_size}"
    )

    print(
        f"Window overlap: {window_overlap}"
    )

    print(
        f"Window step: {window_step}"
    )

    # ========================================================
    # TRAJECTORY ARRAYS
    # ========================================================

    traj_x = trajectory[
        "X"
    ].to_numpy()

    traj_y = trajectory[
        "Y"
    ].to_numpy()

    n_trajectory = len(
        trajectory
    )

    n_windows = len(
        test_metrics
    )

    print(
        f"\nTrajectory observations: {n_trajectory}"
    )

    print(
        f"Behavioral windows: {n_windows}"
    )

    # ========================================================
    # MAP EACH TRAJECTORY OBSERVATION TO:
    #
    #   trial
    #   metric window
    #
    # This allows us to animate one observation at a time.
    # ========================================================

    trajectory_trial = np.full(
        n_trajectory,
        -1,
        dtype=int
    )

    trajectory_window = np.full(
        n_trajectory,
        -1,
        dtype=int
    )

    # Keep track of where each trial's metric windows start.
    #
    # This avoids repeatedly searching the dataframe during
    # animation.

    trial_window_positions = {}

    for frame_idx, row in test_metrics.iterrows():

        trial = int(
            row["trial"]
        )

        if trial not in trial_window_positions:
            trial_window_positions[
                trial
            ] = 0

        window_in_trial = (
            trial_window_positions[
                trial
            ]
        )

        trial_window_positions[
            trial
        ] += 1

        trial_start = (
            (trial - 1)
            * trial_size
        )

        start = (
            trial_start
            + window_in_trial
            * window_step
        )

        # If n_observations exists, use it.
        # Otherwise use window_size.

        if "n_observations" in row.index:
            n_obs = int(
                row["n_observations"]
            )
        else:
            n_obs = window_size

        end = min(
            start + n_obs,
            n_trajectory
        )

        if start < n_trajectory:
            trajectory_trial[
                start:end
            ] = trial

            trajectory_window[
                start:end
            ] = frame_idx

    # ========================================================
    # LOAD TRAINING UMAP IF PROVIDED
    # ========================================================

    training_umap_x = []
    training_umap_y = []

    if training_umap_path is not None:

        if not os.path.exists(
            training_umap_path
        ):
            raise FileNotFoundError(
                f"Training UMAP file not found:\n"
                f"{training_umap_path}"
            )

        training_data = pd.read_csv(
            training_umap_path
        )

        training_umap_x = (
            training_data["UMAP1"]
            .to_numpy()
        )

        training_umap_y = (
            training_data["UMAP2"]
            .to_numpy()
        )

    # ========================================================
    # PREPARE FIGURE
    # ========================================================

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, 7)
    )

    ax_traj = axes[0]
    ax_umap = axes[1]

    # ========================================================
    # TRAJECTORY LIMITS
    # ========================================================

    padding_x = (
        traj_x.max() -
        traj_x.min()
    ) * 0.05

    padding_y = (
        traj_y.max() -
        traj_y.min()
    ) * 0.05

    if padding_x == 0:
        padding_x = 1

    if padding_y == 0:
        padding_y = 1

    ax_traj.set_xlim(
        traj_x.min() - padding_x,
        traj_x.max() + padding_x
    )

    ax_traj.set_ylim(
        traj_y.min() - padding_y,
        traj_y.max() + padding_y
    )

    ax_traj.set_aspect(
        "equal"
    )

    ax_traj.set_xlabel(
        "X"
    )

    ax_traj.set_ylabel(
        "Y"
    )

    ax_traj.set_title(
        "Agent trajectory"
    )

    # ========================================================
    # UMAP LIMITS
    # ========================================================

    all_umap_x = np.concatenate(
        [
            np.asarray(
                training_umap_x
            ),
            test_x
        ]
    )

    all_umap_y = np.concatenate(
        [
            np.asarray(
                training_umap_y
            ),
            test_y
        ]
    )

    umap_padding_x = (
        all_umap_x.max() -
        all_umap_x.min()
    ) * 0.05

    umap_padding_y = (
        all_umap_y.max() -
        all_umap_y.min()
    ) * 0.05

    if umap_padding_x == 0:
        umap_padding_x = 1

    if umap_padding_y == 0:
        umap_padding_y = 1

    ax_umap.set_xlim(
        all_umap_x.min() -
        umap_padding_x,
        all_umap_x.max() +
        umap_padding_x
    )

    ax_umap.set_ylim(
        all_umap_y.min() -
        umap_padding_y,
        all_umap_y.max() +
        umap_padding_y
    )

    ax_umap.set_xlabel(
        "UMAP1"
    )

    ax_umap.set_ylabel(
        "UMAP2"
    )

    ax_umap.set_title(
        "Behavioral phenotype space"
    )

    # ========================================================
    # WATERSHED BACKGROUND
    # ========================================================

    ax_umap.imshow(
        watershed_labels.T,
        origin="lower",
        extent=[
            x_edges[0],
            x_edges[-1],
            y_edges[0],
            y_edges[-1]
        ],
        aspect="auto",
        cmap="tab20",
        alpha=0.4,
        interpolation="nearest"
    )

    # ========================================================
    # TRAINING UMAP POINTS
    # ========================================================

    if len(training_umap_x) > 0:

        ax_umap.scatter(
            training_umap_x,
            training_umap_y,
            s=2,
            color="lightgray",
            alpha=0.08,
            linewidth=0,
            rasterized=True
        )

    # ========================================================
    # STATIC COMPLETE TRAJECTORY
    #
    # IMPORTANT:
    # Never connect different trials.
    # ========================================================

    n_trials = int(
        np.ceil(
            n_trajectory /
            trial_size
        )
    )

    for trial_idx in range(
        n_trials
    ):

        start = (
            trial_idx *
            trial_size
        )

        end = min(
            start + trial_size,
            n_trajectory
        )

        ax_traj.plot(
            traj_x[start:end],
            traj_y[start:end],
            color="lightgray",
            linewidth=1,
            alpha=0.7,
            zorder=1
        )

    # ========================================================
    # ANIMATION ARTISTS
    # ========================================================

    trajectory_line, = ax_traj.plot(
        [],
        [],
        color="#0072B2",
        linewidth=2.5,
        zorder=3
    )

    current_position, = ax_traj.plot(
        [],
        [],
        marker="o",
        markersize=9,
        color="#D55E00",
        markeredgecolor="white",
        markeredgewidth=1.5,
        zorder=4
    )

    current_umap, = ax_umap.plot(
        [],
        [],
        marker="o",
        markersize=12,
        color="#D55E00",
        markeredgecolor="white",
        markeredgewidth=2,
        zorder=8
    )

    window_text = ax_traj.text(
        0.03,
        0.97,
        "",
        transform=ax_traj.transAxes,
        verticalalignment="top",
        fontsize=12,
        bbox=dict(
            boxstyle="round",
            facecolor="white",
            alpha=0.85
        )
    )

    state_text = ax_umap.text(
        0.03,
        0.97,
        "",
        transform=ax_umap.transAxes,
        verticalalignment="top",
        fontsize=12,
        bbox=dict(
            boxstyle="round",
            facecolor="white",
            alpha=0.85
        )
    )

    # ========================================================
    # CLUSTER OUTLINE
    # ========================================================

    cluster_outline = []

    def clear_cluster_outline():

        nonlocal cluster_outline

        for collection in cluster_outline:
            try:
                collection.remove()
            except ValueError:
                pass

        cluster_outline = []

    # ========================================================
    # ANIMATION UPDATE
    # ========================================================

    def update(frame):

        nonlocal cluster_outline

        # ----------------------------------------------------
        # CURRENT TRAJECTORY POSITION
        # ----------------------------------------------------

        current_x = traj_x[
            frame
        ]

        current_y = traj_y[
            frame
        ]

        current_trial = (
            trajectory_trial[frame]
        )

        current_window = (
            trajectory_window[frame]
        )

        current_position.set_data(
            [current_x],
            [current_y]
        )

        # ----------------------------------------------------
        # TRAJECTORY TRAIL
        #
        # Only show observations from the current trial.
        # ----------------------------------------------------

        trail_start = max(
            0,
            frame -
            trajectory_trail_length
        )

        if current_trial >= 0:

            valid = np.where(
                trajectory_trial[
                    trail_start:
                    frame + 1
                ]
                == current_trial
            )[0]

            if len(valid) > 0:

                first_valid = (
                    trail_start +
                    valid[0]
                )

                trail_x = traj_x[
                    first_valid:
                    frame + 1
                ]

                trail_y = traj_y[
                    first_valid:
                    frame + 1
                ]

            else:

                trail_x = []
                trail_y = []

        else:

            trail_x = []
            trail_y = []

        trajectory_line.set_data(
            trail_x,
            trail_y
        )

        # ----------------------------------------------------
        # NO ASSOCIATED BEHAVIORAL WINDOW
        # ----------------------------------------------------

        if current_window < 0:

            current_umap.set_data(
                [],
                []
            )

            clear_cluster_outline()

            window_text.set_text(
                f"Trial: {current_trial}\n"
                f"Observation: {frame + 1:,}"
            )

            state_text.set_text(
                "No behavioral window"
            )

            return (
                trajectory_line,
                current_position,
                current_umap,
                window_text,
                state_text,
                *cluster_outline
            )

        # ----------------------------------------------------
        # CURRENT METRIC WINDOW
        # ----------------------------------------------------

        current_metric = (
            test_metrics.iloc[
                current_window
            ]
        )

        umap_x = (
            current_metric["UMAP1"]
        )

        umap_y = (
            current_metric["UMAP2"]
        )

        current_umap.set_data(
            [umap_x],
            [umap_y]
        )

        # ----------------------------------------------------
        # CURRENT WATERSHED CLUSTER
        # ----------------------------------------------------

        ix = (
            np.searchsorted(
                x_edges,
                umap_x,
                side="right"
            ) - 1
        )

        iy = (
            np.searchsorted(
                y_edges,
                umap_y,
                side="right"
            ) - 1
        )

        clear_cluster_outline()

        cluster_id = -1

        if (
            0 <= ix < watershed_labels.shape[0]
            and
            0 <= iy < watershed_labels.shape[1]
        ):

            cluster_id = watershed_labels[
                ix,
                iy
            ]

            if cluster_id > 0:

                cluster_mask = (
                    watershed_labels ==
                    cluster_id
                )

                x_centers = (
                    x_edges[:-1]
                    + np.diff(x_edges) / 2
                )

                y_centers = (
                    y_edges[:-1]
                    + np.diff(y_edges) / 2
                )

                contour = ax_umap.contour(
                    x_centers,
                    y_centers,
                    cluster_mask.T.astype(float),
                    levels=[0.5],
                    colors="#D55E00",
                    linewidths=3,
                    zorder=10
                )

                cluster_outline = list(
                    contour.collections
                )

        # ----------------------------------------------------
        # WINDOW NUMBER WITHIN TRIAL
        # ----------------------------------------------------

        trial_indices = (
            test_metrics.index[
                test_metrics["trial"] ==
                current_trial
            ].to_numpy()
        )

        position = np.where(
            trial_indices ==
            current_window
        )[0]

        if len(position) > 0:
            window_in_trial = (
                position[0] + 1
            )
        else:
            window_in_trial = -1

        # ----------------------------------------------------
        # TEXT
        # ----------------------------------------------------

        window_text.set_text(
            f"Trial: {current_trial}\n"
            f"Observation: {frame + 1:,}\n"
            f"Window: {window_in_trial}"
        )

        state_text.set_text(
            f"Window: {current_window + 1}/"
            f"{len(test_metrics)}\n"
            f"Cluster: {int(cluster_id)}\n"
            f"UMAP: "
            f"({umap_x:.2f}, {umap_y:.2f})"
        )

        return (
            trajectory_line,
            current_position,
            current_umap,
            window_text,
            state_text,
            *cluster_outline
        )

    # ========================================================
    # CREATE ANIMATION
    #
    # ONE FRAME = ONE TRAJECTORY OBSERVATION
    # ========================================================

    if duration is not None:
        max_frames = min(
            n_trajectory,
            int(duration * fps)
        )
    else:
        max_frames = n_trajectory

    print(
        f"\nCreating animation with "
        f"{max_frames:,} frames "
        f"at {fps} FPS..."
    )

    print(
        f"Video duration: "
        f"{max_frames / fps:.1f} seconds"
    )

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=max_frames,
        interval=1000 / fps,
        blit=False,
        repeat=False
    )

    # ========================================================
    # SAVE
    # ========================================================

    output_directory = os.path.dirname(
        os.path.abspath(
            output_video
        )
    )

    os.makedirs(
        output_directory,
        exist_ok=True
    )

    writer = animation.FFMpegWriter(
        fps=fps,
        bitrate=bitrate
    )

    print(
        f"\nSaving video to:\n"
        f"{output_video}"
    )

    anim.save(
        output_video,
        writer=writer,
        dpi=dpi
    )

    plt.close(fig)

    print(
        "\nAnimation saved successfully."
    )

    return output_video


# ============================================================
# COMMAND-LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Create an animation of an agent trajectory "
            "and its position in behavioral UMAP space."
        )
    )

    parser.add_argument(
        "test_data_path",
        help=(
            "Directory containing "
            "metrics_windowed.csv and trajectory.csv"
        )
    )

    parser.add_argument(
        "--scaler",
        default="behavioral_umap_scaler.pkl"
    )

    parser.add_argument(
        "--umap",
        default="behavioral_umap_model.pkl"
    )

    parser.add_argument(
        "--watershed-labels",
        default="watershed_labels.npy"
    )

    parser.add_argument(
        "--watershed-x-edges",
        default="watershed_x_edges.npy"
    )

    parser.add_argument(
        "--watershed-y-edges",
        default="watershed_y_edges.npy"
    )

    parser.add_argument(
        "--training-umap",
        default=None
    )

    parser.add_argument(
        "--output",
        default=None
    )

    parser.add_argument(
        "--trial-size",
        type=int,
        default=8192
    )

    parser.add_argument(
        "--window-size",
        type=int,
        default=100
    )

    parser.add_argument(
        "--window-overlap",
        type=float,
        default=0.0
    )

    parser.add_argument(
        "--trail-length",
        type=int,
        default=500
    )

    parser.add_argument(
        "--fps",
        type=int,
        default=10
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Maximum video duration in seconds."
    )

    args = parser.parse_args()

    make_behavior_animation(
        test_data_path=args.test_data_path,
        scaler_path=args.scaler,
        umap_model_path=args.umap,
        watershed_labels_path=args.watershed_labels,
        watershed_x_edges_path=args.watershed_x_edges,
        watershed_y_edges_path=args.watershed_y_edges,
        training_umap_path=args.training_umap,
        output_video=args.output,
        trial_size=args.trial_size,
        window_size=args.window_size,
        window_overlap=args.window_overlap,
        trajectory_trail_length=args.trail_length,
        fps=args.fps,
        duration=args.duration,

    )
