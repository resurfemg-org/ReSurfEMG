"""Compute moving baselines of EMG envelopes.

Copyright 2024 University of Twente. Licensed under the Apache License,
version 2.0. See LICENSE for details.

A percentile-based moving baseline (Graßhoff et al., 2021) and an
augmented slope-sum baseline that also accounts for the slope of the
envelope.
"""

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
    """Compute a moving percentile baseline of a signal envelope.

    The envelope is split into blocks of ``step_s`` samples. Each block
    gets the ``set_percentile`` percentile of a ``window_s``-sample
    window centred on the block's first sample. Follows Graßhoff et al.
    (2021).

    Parameters
    ----------
    signal_env : ArrayLike
        1-D signal envelope, e.g. an RMS envelope of the EMG.
    window_s : int
        Window length in samples.
    step_s : int
        Block length in samples, i.e. how often the baseline value is
        updated.
    set_percentile : float, optional
        Percentile (0-100) used as the baseline. Default is 33.
    omit_nan : bool, optional
        If True, ignore NaN values in the window. Default is False, in
        which case a window containing NaN gives a NaN baseline.

    Returns
    -------
    NDArray[np.float64]
        Piecewise-constant baseline, same length as ``signal_env``.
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
    """Compute the slope-sum baseline of a signal envelope.

    The baseline is computed in three steps:

    1. The moving baseline is computed using :func:`moving_baseline`.
    2. The augmented signal is built as the envelope plus the absolute
       derivative of (envelope - moving baseline), smoothed over
       ``ma_window`` samples.
    3. In blocks of ``perc_window`` samples, take the
       ``augm_percentile`` percentile of the augmented signal over a
       window extending ``window_s`` samples on each side of the
       block's first sample, ignoring NaN, and multiply it by 1.2.

    Parameters
    ----------
    signal_env : ArrayLike
        1-D signal envelope, e.g. an RMS envelope of the EMG.
    window_s : int
        Window length in samples for the moving baseline and its rolling
        statistics; the slope-sum window spans ``window_s`` on each side.
    step_s : int
        Block length in samples for the moving baseline.
    fs : int
        Sampling rate in Hz.
    set_percentile : float, optional
        Percentile (0-100) for the moving baseline. Default is 33.
    augm_percentile : float, optional
        Percentile (0-100) for the slope-sum baseline. Default is 25.
    ma_window : int | None, optional
        Smoothing window for the derivative, in samples. Default is
        None, which uses ``fs // 2`` (0.5 s).
    perc_window : int | None, optional
        Block length in samples for the slope-sum baseline. Default is
        None, which uses ``fs`` (1 s).

    Returns
    -------
    slopesum_baseline : NDArray[np.float64]
        Piecewise-constant slope-sum baseline, same length as ``signal_env``.
    y_baseline_mean : NDArray[np.float64]
        Rolling mean of the moving baseline over ``window_s`` samples.
    y_baseline_std : NDArray[np.float64]
        Rolling standard deviation of the moving baseline over
        ``window_s`` samples.
    y_baseline_series : pd.Series
        The moving baseline from step 1.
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
