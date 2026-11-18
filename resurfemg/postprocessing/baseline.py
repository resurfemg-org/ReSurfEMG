"""Copyright 2024 University of Twente Licensed under the Apache License,
version 2.0. See LICENSE for details.

This file contains functions to calculate moving baselines from a filtered
EMG envelope.
"""  # noqa: D205

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from resurfemg.helper_functions.math_operations import derivative


def moving_baseline(
    signal_env: ArrayLike,
    window_s: int,
    step_s: int,
    set_percentile: float = 33.0,
    omit_nan: bool = False,
) -> NDArray[np.float64]:
    """Calculate the moving baseline from a signal envelope.

    This function calculates a moving baseline from a envelope data in
    accordance with Graßhoff et al. (2021).

    Parameters
    ----------
    signal_env : ArrayLike
        Envelope of the signal
    window_s : int
        Length in samples of the moving window used to calculate the baseline.
    step_s : int
        Number of samples by which to step the moving window.
        This determines the resolution of the baseline calculation.
    set_percentile : float, optional, default=33.0
        percentile value to use for baseline calculation (Default value = 33)
    omit_nan : bool, optional, default=False
        Whether to omit NaN values when calculating the percentile.
        (Default value = False)

    Returns
    -------
    rolling_baseline : NDArray[np.float64]
        The moving baseline for the signal envelope

    """
    signal_env = np.asarray(signal_env)
    rolling_baseline = np.zeros((len(signal_env),))

    for idx in range(0, len(signal_env), step_s):
        start_i = max([0, idx - int(window_s / 2)])
        end_i = min([len(signal_env), idx + int(window_s / 2)])
        if omit_nan:
            baseline_value_y = np.nanpercentile(
                signal_env[start_i:end_i], set_percentile
            )
        else:
            baseline_value_y = np.percentile(
                signal_env[start_i:end_i], set_percentile
            )

        for i in range(idx, min([idx + step_s, len(signal_env)])):
            rolling_baseline[i] = baseline_value_y
    return rolling_baseline


def slopesum_baseline(
    signal_env: ArrayLike,
    window_s: int,
    step_s: int,
    fs: int,
    set_percentile: float = 33.0,
    augm_percentile: float = 25.0,
    ma_window: int | None = None,
    perc_window: int | None = None,
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], pd.Series
]:
    """Calculate the augmented moving baseline from a signal envelope.

    This function calculates the augmented version of the moving baseline over
    a signal envelope, using a slope sum.

    Parameters
    ----------
    signal_env : ArrayLike
        Envelope of the signal
    window_s : int
        Length in samples of the moving window used to calculate the baseline.
    step_s : int
        Number of samples by which to step the moving window.
        This determines the resolution of the baseline calculation.
    fs : int
        EMG sampling rate
    set_percentile : float, optional, default=33.0
        percentile value to use for baseline calculation (Default value = 33)
    augm_percentile : float, optional, default=25.0
        percentile value to use for augmented baseline calculation
        (Default value = 25)
    ma_window : int
        moving average window in samples for average dy/dt. Defaults to fs/2.
    perc_window : int
        number of consecutive samples with the same baseline value.
        Defaults to fs.

    Returns
    -------
    _slopesum_baseline : NDArray[np.float64]
        The slopesum baseline for the signal envelope
    y_baseline_mean : NDArray[np.float64]
        The mean of the baseline
    y_baseline_std : NDArray[np.float64]
        The standard deviation of the baseline
    y_baseline_series : pd.Series
        The baseline as a pandas Series

    """
    if ma_window is None:
        ma_window = fs // 2

    if perc_window is None:
        perc_window = fs

    signal_env = np.asarray(signal_env)

    # 1. call the Graßhoff version function for moving baseline
    rolling_baseline = moving_baseline(
        signal_env, window_s, step_s, set_percentile
    )

    # 2. Calculate the augmented moving baseline for the signal_env data
    # 2.a. Rolling standard deviation and mean over provided window length
    y_baseline_series = pd.Series(rolling_baseline)
    y_baseline_std = np.asarray(
        y_baseline_series.rolling(window_s, min_periods=1, center=True)
        .std()
        .values
    ).astype(np.float64)
    y_baseline_mean = np.asarray(
        y_baseline_series.rolling(window_s, min_periods=1, center=True)
        .mean()
        .values
    ).astype(np.float64)

    # 2.b. Augmented signal: signal_env + abs([dsignal_env/dt]_smoothed)
    dy_dt = derivative(signal_env - rolling_baseline, fs, ma_window)
    y_aug = signal_env[:-1] + np.abs(dy_dt)

    # 2.c. Run the moving median filter over the augmented signal to obtain
    #       the baseline
    _slopesum_baseline = np.zeros((len(signal_env),))
    i = 0
    for idx in range(0, len(signal_env), perc_window):
        start_i = max([0, idx - int(window_s)])
        end_i = min([len(signal_env) - 1, idx + int(window_s)])

        baseline_value_y = np.nanpercentile(
            y_aug[start_i:end_i], augm_percentile
        )
        for i in range(
            idx, min([idx + int(perc_window), len(signal_env) - 1])
        ):
            _slopesum_baseline[i] = 1.2 * baseline_value_y

    _slopesum_baseline[i + 1] = _slopesum_baseline[i]
    return (
        _slopesum_baseline.astype(np.float64),
        y_baseline_mean.astype(np.float64),
        y_baseline_std.astype(np.float64),
        y_baseline_series,
    )
