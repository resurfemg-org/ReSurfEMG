"""Extract amplitude envelopes from EMG signals.

Copyright 2022 Netherlands eScience Center and University of Twente.
Licensed under the Apache License, version 2.0. See LICENSE for details.

Rolling root-mean-square (RMS) and average rectified value (ARV)
envelopes, and per-sample confidence intervals for both.
"""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import stats


def full_rolling_rms(
    emg_clean: ArrayLike, window_length: int
) -> NDArray[np.float64]:
    """Compute the rolling root-mean-square (RMS) envelope of an EMG signal.

    Uses a centred window. Near the edges the window is truncated, so
    the output has the same length as the input.

    Parameters
    ----------
    emg_clean : ArrayLike
        1-D EMG signal, filtered and with ECG removed.
    window_length : int
        Window length in samples.

    Returns
    -------
    NDArray[np.float64]
        RMS envelope, same length as ``emg_clean``.
    """
    emg_clean_sqr = pd.Series(np.power(emg_clean, 2))
    return np.sqrt(
        emg_clean_sqr.rolling(window=window_length, min_periods=1, center=True)
        .mean()
        .to_numpy(dtype=np.float64)
    )


def naive_rolling_rms(
    emg_clean: ArrayLike, window_length: int
) -> NDArray[np.float64]:
    """Compute the RMS envelope of an EMG with a naive cumulative-sum method.

    This function computes a root mean squared envelope over an
    array `emg_clean`.

    The envelope is calculated using a naive approach, which is faster than the
    full rolling window approach, but may be less accurate as the output is not
    centered and has no edge handling.

    The output is ``window_length`` samples shorter than the input, and output
    sample ``k`` covers input samples ``k`` to ``k + window_length - 1``.

    Parameters
    ----------
    emg_clean : ArrayLike
        1-D EMG signal, filtered and with ECG removed.
    window_length : int
        Window length in samples.

    Returns
    -------
    NDArray[np.float64]
        RMS envelope with ``len(emg_clean) - window_length`` samples.
    """
    x_c = np.cumsum(abs(np.asarray(emg_clean)) ** 2)
    return np.sqrt(
        (x_c[window_length:] - x_c[:-window_length]) / window_length
    )


def full_rolling_arv(
    emg_clean: ArrayLike, window_length: int
) -> NDArray[np.float64]:
    """Compute the rolling average rectified value (ARV) envelope of an EMG.

    Uses a centred window. Near the edges the window is truncated, so
    the output has the same length as the input.

    Parameters
    ----------
    emg_clean : ArrayLike
        1-D EMG signal, filtered and with ECG removed.
    window_length : int
        Window length in samples.

    Returns
    -------
    NDArray[np.float64]
        ARV envelope, same length as ``emg_clean``.
    """
    emg_clean_abs = pd.Series(np.abs(emg_clean))
    return (
        emg_clean_abs.rolling(window=window_length, min_periods=1, center=True)
        .mean()
        .to_numpy(dtype=np.float64)
    )


def rolling_rms_ci(
    emg_clean: ArrayLike, window_length: int, alpha: float = 0.05
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute a confidence interval for the rolling RMS envelope.

    For each centred window, a Student's t confidence interval is
    computed for the mean of the squared signal and then square-rooted.
    Windows are truncated near the edges, as in :func:`full_rolling_rms`.

    Parameters
    ----------
    emg_clean : ArrayLike
        1-D EMG signal, filtered and with ECG removed.
    window_length : int
        Window length in samples.
    alpha : float, optional
        Significance level; the interval covers ``1 - alpha``. Default
        is 0.05 (95 % interval).

    Returns
    -------
    lower_ci : NDArray[np.float64]
        Lower bound, same length as ``emg_clean``.
    upper_ci : NDArray[np.float64]
        Upper bound, same length as ``emg_clean``.
    """
    emg_clean_sqr = pd.Series(np.power(emg_clean, 2))
    emg_ms = (
        emg_clean_sqr.rolling(window=window_length, min_periods=1, center=True)
        .mean()
        .to_numpy(dtype=np.float64)
    )
    emg_sem = (
        emg_clean_sqr.rolling(window=window_length, min_periods=1, center=True)
        .sem()
        .to_numpy(dtype=np.float64)
    )
    # Calculate the confidence interval
    confidence_level = 1 - alpha
    df = window_length - 1
    ci = stats.t.interval(confidence_level, df, emg_ms, emg_sem)

    lower_ci = np.sqrt(ci[0])
    upper_ci = np.sqrt(ci[1])

    return lower_ci, upper_ci


def rolling_arv_ci(
    emg_clean: ArrayLike, window_length: int, alpha: float = 0.05
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute a confidence interval for the rolling ARV envelope.

    For each centred window, a Student's t confidence interval is
    computed for the mean of the rectified signal. Windows are
    truncated near the edges, as in :func:`full_rolling_arv`.

    Parameters
    ----------
    emg_clean : ArrayLike
        1-D EMG signal, filtered and with ECG removed.
    window_length : int
        Window length in samples.
    alpha : float, optional
        Significance level; the interval covers ``1 - alpha``. Default
        is 0.05 (95 % interval).

    Returns
    -------
    lower_ci : NDArray[np.float64]
        Lower bound, same length as ``emg_clean``.
    upper_ci : NDArray[np.float64]
        Upper bound, same length as ``emg_clean``.
    """
    emg_clean = np.asarray(emg_clean, dtype=np.float64)
    emg_clean_abs = pd.Series(np.abs(emg_clean))
    emg_arv = (
        emg_clean_abs.rolling(window=window_length, min_periods=1, center=True)
        .mean()
        .to_numpy(dtype=np.float64)
    )
    emg_sem = (
        pd.Series(emg_clean)
        .rolling(window=window_length, min_periods=1, center=True)
        .sem()
        .to_numpy(dtype=np.float64)
    )

    # Calculate the confidence interval
    confidence_level = 1 - alpha
    df = window_length - 1
    lower_ci, upper_ci = stats.t.interval(
        confidence_level, df, emg_arv, emg_sem
    )
    lower_ci = np.asarray(lower_ci, dtype=np.float64)
    upper_ci = np.asarray(upper_ci, dtype=np.float64)

    return lower_ci, upper_ci
