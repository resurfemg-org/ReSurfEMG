"""Copyright 2022 Netherlands eScience Center and University of Twente
Licensed under the Apache License, version 2.0. See LICENSE for details.

This file contains functions extract the envelopes from EMG arrays.
"""  # noqa: D205

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import stats


def full_rolling_rms(
    emg_clean: ArrayLike, window_length: int
) -> NDArray[np.float64]:
    """Compute the root mean squared envelope of an EMG signal.

    This function computes a root mean squared envelope over an
    array cleaned (filtered and ECG eliminated) EMG. The envelope is calculated
    using a full rolling window approach.

    Parameters
    ----------
    emg_clean : ArrayLike
        Filtered and cleaned EMG signal, with ECG removed.
    window_length : int
        Rolling window length for the RMS calculation, in samples.

    Returns
    -------
    emg_rms : NDArray[np.float64]
        The root-mean-squared envelope of the EMG signal.

    """
    emg_clean_sqr = pd.Series(np.power(emg_clean, 2))
    return np.sqrt(
        emg_clean_sqr.rolling(
            window=window_length, min_periods=1, center=True
        ).mean()
    )


def naive_rolling_rms(
    emg_clean: ArrayLike, window_length: int
) -> NDArray[np.float64]:
    """Compute the RMS envelope of an EMG signal using a naive approach.

    This function computes a root mean squared envelope over an
    array `emg_clean`.

    The envelope is calculated using a naive approach, which is faster than the
    full rolling window approach, but may be less accurate.

    Parameters
    ----------
    emg_clean : ArrayLike
        Filtered and cleaned EMG signal, with ECG removed.
    window_length : int
        Window length for the RMS calculation, in samples.

    Returns
    -------
    emg_rms : NDArray[np.float64]
        The root-mean-squared envelope of the EMG signal.

    """
    x_c = np.cumsum(abs(np.asarray(emg_clean)) ** 2)
    return np.sqrt(
        (x_c[window_length:] - x_c[:-window_length]) / window_length
    )


def full_rolling_arv(
    emg_clean: ArrayLike, window_length: int
) -> NDArray[np.float64]:
    """Compute the average rectified value envelope of an EMG signal.

    This function computes an average rectified value envelope over an
    array `emg_clean`.

    The envelope is calculated using a full rolling window approach.

    Parameters
    ----------
    emg_clean : ArrayLike
        The EMG signal, filtered and cleaned, with ECG removed.
    window_length : int
        Rolling window length for the ARV calculation, in samples.

    Returns
    -------
    emg_arv: NDArray[np.float64]
        The average rectified value envelope of the EMG signal.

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
    """Compute the confidence interval for the RMS envelope of an EMG signal.

    This function estimates the confidence interval for each window of the RMS.

    Parameters
    ----------
    emg_clean : ArrayLike
        The EMG signal, filtered and cleaned, with ECG removed.
    window_length : int
        Window length for the RMS calculation, in samples.
    alpha : float, default=0.05
        Significance level for the confidence interval.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        The lower and upper bounds of the confidence interval.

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
    """Compute the confidence interval for the ARV envelope of an EMG signal.

    This function estimates the confidence interval for each window.

    Parameters
    ----------
    emg_clean : ArrayLike
        The EMG signal, filtered and cleaned, with ECG removed.
    window_length : int
        Window length for the RMS calculation, in samples.
    alpha : float, default=0.05
        Significance level for the confidence interval.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        The lower and upper bounds of the confidence interval.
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
