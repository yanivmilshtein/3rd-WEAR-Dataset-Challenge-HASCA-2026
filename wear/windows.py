"""Temporal alignment and sensor expansion from notebook 03."""

import numpy as np
import pandas as pd

IMU_HZ = 50
VIDEO_HZ = 30

WINDOW_SEC = 1.0
IMU_WINDOW = 50
VIDEO_WINDOW = 15

SENSOR_LOCATIONS = ["right_arm", "right_leg", "left_leg", "left_arm"]

SENSOR_COLUMNS = {
    sensor: [f"{sensor}_acc_x", f"{sensor}_acc_y", f"{sensor}_acc_z"]
    for sensor in SENSOR_LOCATIONS
}

VIDEO_FULL_WINDOW = 30

VIDEO_CONTEXT_PAST = 8
VIDEO_CONTEXT_FUTURE = 7

VIDEO_SAFE_START = VIDEO_CONTEXT_PAST
VIDEO_SAFE_END = VIDEO_FULL_WINDOW - VIDEO_CONTEXT_FUTURE

safe_video_positions = np.arange(VIDEO_SAFE_START, VIDEO_SAFE_END)


def extract_video_window(video_arr, imu_start):
    """
    Extract the 15 leakage-safe VideoMAE vectors corresponding
    to a 1-second IMU window.

    Parameters
    ----------
    video_arr : np.ndarray
        Continuous VideoMAE features with shape (time, 768).

    imu_start : int
        Start index of the 50-sample IMU window.

    Returns
    -------
    np.ndarray
        Array with shape (768, 15), matching the test representation.
    """

    start_time = imu_start / IMU_HZ

    video_window_start = int(round(start_time * VIDEO_HZ))

    indices = video_window_start + safe_video_positions

    if indices[-1] >= len(video_arr):
        return None

    # continuous train format: (time, 768)
    window = video_arr[indices]          # (15, 768)

    # match actual loaded test format
    return window.T                     # (768, 15)


def build_full_training_dataset(imu_files, video_dir, window_size=50):
    imu_samples = []
    video_samples = []
    metadata_rows = []

    video_idx = 0

    for imu_path in imu_files:
        session_name = imu_path.stem

        imu_df = pd.read_csv(imu_path)
        video_arr = np.load(video_dir / f"{session_name}.npy")

        labels = imu_df["label"].fillna("null")

        n_full_windows = len(imu_df) // window_size

        for window_id in range(n_full_windows):
            imu_start = window_id * window_size
            imu_end = imu_start + window_size

            center_idx = imu_start + window_size // 2

            video_window = extract_video_window(video_arr, imu_start=imu_start)

            if video_window is None:
                continue

            target = labels.iloc[center_idx]
            sbj_id = int(imu_df["sbj_id"].iloc[center_idx])

            # store video only once for this temporal window
            video_samples.append(video_window)

            for sensor_location, cols in SENSOR_COLUMNS.items():
                imu_window = (
                    imu_df.iloc[imu_start:imu_end][cols]
                    .to_numpy(dtype=np.float32)
                )

                imu_samples.append(imu_window)

                metadata_rows.append({
                    "session": session_name,
                    "window_id": window_id,
                    "imu_start": imu_start,
                    "sbj_id": sbj_id,
                    "sensor_location": sensor_location,
                    "label": target,
                    "video_idx": video_idx,
                })

            video_idx += 1

    train_imu = np.stack(imu_samples)
    train_video = np.stack(video_samples)
    train_meta = pd.DataFrame(metadata_rows)

    return train_imu, train_video, train_meta
