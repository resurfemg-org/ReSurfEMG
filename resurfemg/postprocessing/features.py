"""Copyright 2022 Netherlands eScience Center and University of Twente
Licensed under the Apache License, version 2.0. See LICENSE for details.

This file contains functions to extract features from preprocessed EMG arrays.
"""  # noqa: D205

import warnings

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import trapezoid

from resurfemg.helper_functions.math_operations import running_smoother


def time_to_peak(
    emg_env: ArrayLike,
    start_idxs: ArrayLike,
    end_idxs: ArrayLike,
) -> tuple[NDArray[np.int_], NDArray[np.float64]]:
    """Calculate the absolute and relative time to peak.

    Parameters
    ----------
    emg_env : ArrayLike
        a single lead EMG envelope
    start_idxs : ArrayLike[int]
        list of individual peak start indices
    end_idxs : ArrayLike[int]
        list of individual peak end indices

    Returns
    -------
    abs_times : NDArray[np.int_]
        absolute time-to-peak
    percent_times : NDArray[np.float64]
        relative time-to-peak, in percentage of the peak duration
    """
    start_idxs = np.asarray(start_idxs, dtype=int)
    end_idxs = np.asarray(end_idxs, dtype=int)
    emg_env = np.asarray(emg_env)
    abs_times = np.zeros(start_idxs.shape, dtype=int)
    percent_times = np.zeros(start_idxs.shape)
    for idx, (start_idx, end_idx) in enumerate(
        zip(start_idxs, end_idxs, strict=True)
    ):
        breath_arc = emg_env[start_idx:end_idx]
        smoothed_breath = running_smoother(breath_arc)
        abs_times[idx] = smoothed_breath.argmax()
        percent_times[idx] = abs_times[idx] / len(breath_arc)

    return abs_times, percent_times


def pseudo_slope(
    emg_env: ArrayLike,
    start_idxs: ArrayLike,
    end_idxs: ArrayLike,
    smoothing: bool = True,
) -> NDArray[np.float64]:
    """Get the pseudo-slope of the take-off angle of the EMG signal.

    This is a function to get the shape/slope of the take-off angle of the
    EMG signal. The slope is returned in units/samples (in abs values), not
    true slope. The true slope will depend on sampling rate and pre-
    processing. Therefore, only within sample comparison is recommended.

    Parameters
    ----------
    emg_env : ArrayLike
        a single lead EMG envelope
    start_idxs : ArrayLike[int]
        list of individual peak start indices
    end_idxs : ArrayLike[int]
        list of individual peak end indices
    smoothing : bool, optiona, default=True
        Whether to apply smoothing to the EMG envelope before calculating the
        pseudo-slope. (Default value = True)

    Returns
    -------
    pseudoslope : NDArray[np.float64]
        initial slope of the peak

    """
    emg_env = np.asarray(emg_env)
    start_idxs = np.asarray(start_idxs)
    end_idxs = np.asarray(end_idxs)
    pseudoslopes = np.zeros(start_idxs.shape, dtype=np.float64)
    for idx, (start_idx, end_idx) in enumerate(
        zip(start_idxs, end_idxs, strict=True)
    ):
        breath_arc = emg_env[start_idx:end_idx]
        pos_arc = abs(breath_arc)
        if smoothing:
            smoothed_breath = running_smoother(pos_arc)
            abs_time = smoothed_breath.argmax()
        else:
            abs_time = pos_arc.argmax()
        abs_height = pos_arc[abs_time]
        pseudoslopes[idx] = abs_height / abs_time
    return pseudoslopes


def amplitude(
    signal: ArrayLike,
    peak_idxs: ArrayLike,
    baseline: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Calculate the peak height of signal relative to baseline.

    Calculate the peak height of signal and the baseline for the windows
    at the peak_idxs relative to the baseline. If no baseline is provided, the
    peak height relative to zero is determined.

    Parameters
    ----------
    signal : ArrayLike
        signal to determine the peak heights in
    peak_idxs : ArrayLike[int]
        list of individual peak start indices
    baseline : ArrayLike, optional
        running baseline of the signal. Defaults to 0.

    Returns
    -------
    amplitudes : NDArray[np.float64]
        list of peak amplitudes

    """
    signal = np.asarray(signal)
    baseline = (
        np.asarray(baseline)
        if baseline is not None
        else np.zeros(signal.shape)
    )
    peak_idxs = np.asarray(peak_idxs, dtype=int)
    return np.array(signal[peak_idxs] - baseline[peak_idxs])


def time_product(
    signal: ArrayLike,
    fs: int,
    start_idxs: ArrayLike,
    end_idxs: ArrayLike,
    baseline: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Compute time products of the signal relative to the baseline.

    Calculate the time product between the signal and the baseline for the
    windows defined by the start_idx and end_idx sample pairs.

    Parameters
    ----------
    signal : ArrayLike
        signal to calculate the time product over
    fs : int
        sampling frequency
    start_idxs : ArrayLike[int]
        list of individual peak start indices
    end_idxs : ArrayLike[int]
        list of individual peak end indices
    baseline : ArrayLike, optional
        running Baseline of the signal. Defaults to 0.

    Returns
    -------
    time_products : NDArray[np.float64]
        the calculated time products

    """
    signal = np.asarray(signal)
    baseline = (
        np.asarray(baseline)
        if baseline is not None
        else np.zeros(signal.shape)
    )
    start_idxs = np.asarray(start_idxs, dtype=int)
    end_idxs = np.asarray(end_idxs, dtype=int)
    time_products = np.zeros(np.asarray(start_idxs).shape)
    for idx, (start_idx, end_idx) in enumerate(
        zip(start_idxs, end_idxs, strict=True)
    ):
        y_delta = (
            signal[start_idx : end_idx + 1] - baseline[start_idx : end_idx + 1]
        )
        if not np.all(np.sign(y_delta[1:]) >= 0) and not np.all(
            np.sign(y_delta[1:]) <= 0
        ):
            warnings.warn(
                "Warning: Curve for peak idx"
                + str(idx)
                + " not entirely above or below baseline. The "
                + "calculated integrals will cancel out."
            )

        time_products[idx] = np.abs(trapezoid(y_delta, dx=1 / fs))

    return time_products


def area_under_baseline(
    signal: ArrayLike,
    fs: int,
    peak_idxs: ArrayLike,
    start_idxs: ArrayLike,
    end_idxs: ArrayLike,
    aub_window_s: int,
    baseline: ArrayLike,
    ref_signal: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Calculate the area of the provided signal under the baseline (AUB).

    Calculate the time product between the baseline and the nadir of the
    reference signal in the aub_window_s for the windows defined by the
    start_idx and end_idx sample pairs.

    Parameters
    ----------
    signal : ArrayLike
        signal to calculate the time product over
    fs : int
        sampling frequency
    peak_idxs : ArrayLike
        list of individual peak indices
    start_idxs : ArrayLike
        list of individual peak start indices
    end_idxs : ArrayLike
        list of individual peak end indices
    aub_window_s : int
        number of samples before and after peak_idxs to look
        for the nadir
    baseline : ArrayLike, optional
        running baseline of the signal. Defaults to 0.
    ref_signal : ArrayLike, optional
        signal in which the nadir is searched (Default value = None)

    Returns
    -------
    aubs : NDArray[np.float64]
        the calculated areas under the baseline
    y_refs : NDArray[np.float64]
        the reference values used for the AUB calculation

    """
    signal = np.asarray(signal)
    baseline = (
        np.asarray(baseline)
        if baseline is not None
        else np.zeros(signal.shape)
    )
    peak_idxs = np.asarray(peak_idxs, dtype=int)
    start_idxs = np.asarray(start_idxs, dtype=int)
    end_idxs = np.asarray(end_idxs, dtype=int)
    ref_signal = np.asarray(ref_signal) if ref_signal is not None else signal

    aubs = np.zeros(np.asarray(peak_idxs).shape)
    y_refs = np.zeros(np.asarray(peak_idxs).shape)
    for idx, (start_idx, peak_idx, end_idx) in enumerate(
        zip(start_idxs, peak_idxs, end_idxs, strict=True)
    ):
        y_delta_curve = (
            signal[start_idx : end_idx + 1] - baseline[start_idx : end_idx + 1]
        )
        ref_start_idx = int(max([0, peak_idx - aub_window_s]))
        ref_end_idx = int(min([len(signal) - 1, peak_idx + aub_window_s]))
        if not np.all(np.sign(y_delta_curve[1:]) >= 0) and not np.all(
            np.sign(y_delta_curve[1:]) <= 0
        ):
            warnings.warn(
                "Warning: Curve for peak idx"
                + str(idx)
                + " not entirely above or below baseline. The "
                + "calculated integrals will cancel out."
            )

        if np.median(np.sign(y_delta_curve[1:]) >= 0):
            # Positively deflected signal: Baseline below peak
            y_ref = min(ref_signal[ref_start_idx:ref_end_idx])
            y_delta = baseline[start_idx : end_idx + 1] - y_ref
        else:
            # Negatively deflected signal: Baseline above peak
            y_ref = max(ref_signal[ref_start_idx:ref_end_idx])
            y_delta = y_ref - baseline[start_idx : end_idx + 1]

        aubs[idx] = np.abs(trapezoid(y_delta, dx=1 / fs))
        y_refs[idx] = y_ref

    return aubs, y_refs


def respiratory_rate(
    breath_idxs: ArrayLike,
    fs: int,
    outlier_percentile: float = 33.0,
    outlier_factor: float = 3.0,
) -> tuple[float, NDArray[np.float64]]:
    """Estimate respiratory rate based from breath indices.

    Breath-by-breath respiratory rate larger than the outlier_percentile *
    outlier_factor are excluded.

    Parameters
    ----------
    breath_idxs : numpy.ndarray[int]
        breath indices
    fs : int
        sampling frequency
    outlier_percentile : float
        Respiratory rate outlier percentile (Default value = 33)
    outlier_percentile : float
        Respiratory rate outlier factor (Default value = 33)
    outlier_factor :
         (Default value = 3)

    Returns
    -------
    rr_median : float
         median respiratory rate

    rr_b2b : NDArray[np.float64]
        breath-by-breath respiratory rates

    """
    breath_idxs = np.asarray(breath_idxs, dtype=int)
    breath_interval = np.array(breath_idxs[1:]) - np.array(breath_idxs[:-1])
    rr_b2b = 60 * fs / breath_interval
    outlier_threshold = outlier_factor * np.percentile(
        rr_b2b, outlier_percentile
    )
    rr_b2b[rr_b2b > outlier_threshold] = np.nan
    rr_median = float(np.nanmedian(rr_b2b))

    return rr_median, rr_b2b


def percentile_snr(
    env: ArrayLike, window_length: int = 20480
) -> NDArray[np.float64]:
    """Estimate the SNR of the EMG envelope.

    This function estimates the signal-to-noise ratio (SNR) of the EMG envelope
    using the 25th and 75th percentiles of the envelope within a moving window.
    Implementation based on Graßhof, Crit. Care 2021: Surface EMG-based
    quantification of inspiratory effort: a quantitative comparison with Pes

    Parameters
    ----------
    env : ArrayLike
        The EMG envelope signal.
    window_length : int, optional, default=20480
        The length of the moving window in samples. (Default value = 20480)

    Returns
    -------
    snr : NDArray[np.float64]
        The estimated SNR of the EMG envelope.

    """
    env_series = pd.Series(np.asarray(env))
    q1 = env_series.rolling(
        window=window_length, min_periods=1, center=True
    ).quantile(0.25)
    q3 = env_series.rolling(
        window=window_length, min_periods=1, center=True
    ).quantile(0.75)
    if np.any(q1 == 0):
        msg = (
            "Warning: The 25th percentile of the EMG envelope is zero in "
            "some windows. These samples are excluded from the SNR"
            "calculation, and might lead to an underestimation of the SNR."
            "Use uncorrected EMG envelope, i.e., without baseline "
            "substraction to get representative SNR values."
        )
        warnings.warn(msg)
    return np.median(q3 / q1)
