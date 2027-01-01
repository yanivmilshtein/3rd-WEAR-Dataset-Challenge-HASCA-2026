"""Window features and training-only augmentation from notebook 06."""

import numpy as np

# 47-D ENGINEERED IMU FEATURE EXTRACTOR


def extract_imu_features(X, eps=1e-8):
    """
    Extract 47 engineered features from IMU windows.

    Parameters
    ----------
    X : array-like, shape (N, 50, 3)
        IMU windows containing x/y/z acceleration.

    Returns
    -------
    output : np.ndarray, shape (N, 47)
        Engineered feature matrix.
    """

    X = np.asarray(X, dtype=np.float32)

    assert X.ndim == 3
    assert X.shape[1:] == (50, 3)

    features = []

    # 1. XYZ statistics
    # 5 statistics x 3 axes = 15

    mean_xyz = X.mean(axis=1)

    std_xyz = X.std(axis=1)

    range_xyz = (
        X.max(axis=1)
        -
        X.min(axis=1)
    )

    rms_xyz = np.sqrt(
        np.mean(X ** 2, axis=1)
    )

    q25_xyz = np.percentile(X, 25, axis=1)

    q75_xyz = np.percentile(X, 75, axis=1)

    iqr_xyz = (q75_xyz - q25_xyz)

    features.extend([mean_xyz, std_xyz, range_xyz, rms_xyz, iqr_xyz])

    # 2. Magnitude statistics
    # 7 features

    magnitude = np.sqrt(
        np.sum(X ** 2, axis=2)
    )

    magnitude_mean = magnitude.mean(axis=1, keepdims=True)

    magnitude_std = magnitude.std(axis=1, keepdims=True)

    magnitude_min = magnitude.min(axis=1, keepdims=True)

    magnitude_max = magnitude.max(axis=1, keepdims=True)

    magnitude_rms = np.sqrt(
        np.mean(magnitude ** 2, axis=1, keepdims=True)
    )

    magnitude_q25 = np.percentile(magnitude, 25, axis=1)[:, None]

    magnitude_q75 = np.percentile(magnitude, 75, axis=1)[:, None]

    features.extend([
        magnitude_mean,
        magnitude_std,
        magnitude_min,
        magnitude_max,
        magnitude_rms,
        magnitude_q25,
        magnitude_q75,
    ])

    # 3. Energy
    # XYZ = 3
    # magnitude = 1
    # total = 4

    energy_xyz = np.mean(X ** 2, axis=1)

    magnitude_energy = np.mean(magnitude ** 2, axis=1, keepdims=True)

    features.extend([energy_xyz, magnitude_energy])

    # 4. Jerk
    # abs mean / std / RMS x 3 axes = 9

    jerk = np.diff(X, axis=1)

    jerk_abs = np.abs(jerk)

    jerk_mean = jerk_abs.mean(axis=1)

    jerk_std = jerk_abs.std(axis=1)

    jerk_rms = np.sqrt(
        np.mean(jerk_abs ** 2, axis=1)
    )

    features.extend([jerk_mean, jerk_std, jerk_rms])

    # 5. Axis correlations
    # XY / XZ / YZ = 3

    def batch_corr(a, b):

        a_centered = (
            a
            -
            a.mean(axis=1, keepdims=True)
        )

        b_centered = (
            b
            -
            b.mean(axis=1, keepdims=True)
        )

        numerator = np.sum(a_centered * b_centered, axis=1)

        denominator = np.sqrt(
            np.sum(a_centered ** 2, axis=1)
            *
            np.sum(b_centered ** 2, axis=1)
        )

        corr = (
            numerator
            /
            (denominator + eps)
        )

        return corr[:, None]

    corr_xy = batch_corr(
        X[:, :, 0],
        X[:, :, 1],
    )

    corr_xz = batch_corr(
        X[:, :, 0],
        X[:, :, 2],
    )

    corr_yz = batch_corr(
        X[:, :, 1],
        X[:, :, 2],
    )

    correlations = np.concatenate(
        [corr_xy, corr_xz, corr_yz],
        axis=1,
    )

    features.append(correlations)

    # 6. Frequency-domain features
    # dominant frequency / energy / entropy
    # x 3 axes = 9

    centered = (
        X
        -
        X.mean(axis=1, keepdims=True)
    )

    fft = np.fft.rfft(centered, axis=1)

    power = (
        np.abs(fft) ** 2
    )

    # Remove DC bin
    power_non_dc = power[:, 1:, :]

    freqs = np.fft.rfftfreq(
        X.shape[1],
        d=1.0 / 50.0,
    )[1:]

    dominant_idx = np.argmax(power_non_dc, axis=1)

    dominant_freq = freqs[dominant_idx]

    spectral_energy = (
        power_non_dc.sum(axis=1)
    )

    power_norm = (
        power_non_dc
        /
        (
            power_non_dc.sum(axis=1, keepdims=True)
            + eps
        )
    )

    spectral_entropy = -np.sum(
        power_norm
        *
        np.log(power_norm + eps),
        axis=1,
    )

    features.extend([
        dominant_freq.astype(np.float32),
        spectral_energy.astype(np.float32),
        spectral_entropy.astype(np.float32),
    ])

    # Concatenate

    output = np.concatenate(features, axis=1).astype(np.float32)

    return output

# MEMORY-SAFE FEATURE EXTRACTION


def extract_features_batched(X, batch_size=20_000):
    n_samples = len(X)

    output = np.empty(
        (n_samples, 47),
        dtype=np.float32,
    )

    for start in range(0, n_samples, batch_size):
        stop = min(start + batch_size, n_samples)

        output[start:stop] = (
            extract_imu_features(
                X[start:stop]
            )
        )

        print(f"{stop:,} / {n_samples:,}", end="\r")

    print(f"{n_samples:,} / {n_samples:,} complete")

    return output

# E15 RAW-IMU AUGMENTATION


def augment_imu_batch(imu_batch, rng):
    """
    E15 training-only augmentation.

    Only the raw IMU branch is changed.
    Input and output shape: (B, 50, 3)
    """

    x = np.asarray(imu_batch, dtype=np.float32).copy()

    batch_size = len(x)

    # 1. Amplitude scaling
    # 50% probability per window

    scale_mask = (
        rng.random(batch_size)
        <
        0.5
    )

    if np.any(scale_mask):

        scales = rng.uniform(
            0.90,
            1.10,
            size=np.sum(scale_mask),
        ).astype(np.float32)

        x[scale_mask] *= (
            scales[:, None, None]
        )

    # 2. Gaussian sensor noise
    # 50% probability per window
    #
    # sigma =
    # 0.02 * per-window per-channel std

    noise_mask = (
        rng.random(batch_size)
        <
        0.5
    )

    if np.any(noise_mask):

        selected = x[noise_mask]

        channel_std = selected.std(axis=1, keepdims=True)

        noise_std = (0.02 * channel_std)

        noise = rng.normal(loc=0.0, scale=1.0, size=selected.shape).astype(np.float32)

        selected = (selected + noise * noise_std)

        x[noise_mask] = selected

    # 3. Temporal shift
    # 50% probability per window
    # shift ∈ {-2, -1, 0, 1, 2}
    #
    # Edge replication — NOT np.roll()

    shift_mask = (
        rng.random(batch_size)
        <
        0.5
    )

    selected_rows = np.flatnonzero(shift_mask)

    if len(selected_rows):

        shifts = rng.integers(
            -2,
            3,
            size=len(selected_rows),
        )

        for row, shift in zip(selected_rows, shifts):

            if shift > 0:

                # Move signal toward later timesteps.
                # Replicate first value at the beginning.
                original = x[row].copy()

                x[row, shift:, :] = original[:-shift, :]

                x[row, :shift, :] = original[0:1, :]

            elif shift < 0:

                # Move signal toward earlier timesteps.
                # Replicate last value at the end.
                k = -shift

                original = x[row].copy()

                x[row, :-k, :] = original[k:, :]

                x[row, -k:, :] = original[-1:, :]

    return x
