"""Extract breath features from preprocessed EMG and ventilator signals.

Copyright 2022 Netherlands eScience Center and University of Twente.
Licensed under the Apache License, version 2.0. See LICENSE for details.

Per-breath timing, slope, amplitude, time product and area under the
baseline, plus respiratory rate and envelope signal-to-noise ratio.
"""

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
    """Compute the time to peak of each breath.

    The peak is the maximum of the smoothed envelope between each
    start and end index.

    Parameters
    ----------
    emg_env : ArrayLike
        1-D EMG envelope.
    start_idxs : ArrayLike
        Start index of each breath.
    end_idxs : ArrayLike
        End index (exclusive) of each breath, same length as
        ``start_idxs``.

    Returns
    -------
    abs_times : NDArray[np.int_]
        Samples from start to peak.
    percent_times : NDArray[np.float64]
        Time to peak as a fraction (0-1) of the breath duration,
        despite the name.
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
        abs_times[idx] = int(np.argmax(smoothed_breath))
        percent_times[idx] = abs_times[idx] / len(breath_arc)

    return abs_times, percent_times


def pseudo_slope(
    emg_env: ArrayLike,
    start_idxs: ArrayLike,
    end_idxs: ArrayLike,
    smoothing: bool = True,
) -> NDArray[np.float64]:
    """Compute the pseudo-slope of the rise of each breath.

    The pseudo-slope is the absolute envelope value at the peak divided
    by the number of samples from start to peak. It is in envelope
    units per sample and is measured from zero, not from the onset
    value, so it depends on the sampling rate and preprocessing.
    Therefore, only within sample comparison is recommended.

    Parameters
    ----------
    emg_env : ArrayLike
        1-D EMG envelope.
    start_idxs : ArrayLike
        Start index of each breath.
    end_idxs : ArrayLike
        End index (exclusive) of each breath.
    smoothing : bool, optional
        If True, locate the peak on a smoothed envelope; the height is
        always taken from the unsmoothed envelope. Default is True.

    Returns
    -------
    NDArray[np.float64]
        Pseudo-slope per breath.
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
            abs_time = int(np.argmax(smoothed_breath))
        else:
            abs_time = int(np.argmax(pos_arc))
        abs_height = pos_arc[abs_time]
        pseudoslopes[idx] = abs_height / abs_time
    return pseudoslopes


def amplitude(
    signal: ArrayLike,
    peak_idxs: ArrayLike,
    baseline: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Compute peak amplitudes relative to a baseline.

    Calculate the peak height of signal and the baseline for the windows
    at the peak_idxs relative to the baseline. If no baseline is provided, the
    peak height relative to zero is determined.

    Parameters
    ----------
    signal : ArrayLike
        1-D signal, e.g. an EMG envelope or airway pressure.
    peak_idxs : ArrayLike
        Sample indices of the peaks.
    baseline : ArrayLike | None, optional
        Baseline of ``signal``, same length. Default is None, a zero
        baseline.

    Returns
    -------
    NDArray[np.float64]
        ``signal - baseline`` at each peak.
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
    """Compute the time product of each breath relative to a baseline.

    The time product is the absolute integral (trapezoidal rule) of
    ``signal - baseline`` from each start to each end index, inclusive,
    e.g. the pressure-time product. If the curve crosses the baseline,
    the positive and negative parts cancel out and a warning is issued.

    Parameters
    ----------
    signal : ArrayLike
        1-D signal.
    fs : int
        Sampling rate in Hz.
    start_idxs : ArrayLike
        Start index of each breath.
    end_idxs : ArrayLike
        End index (inclusive) of each breath.
    baseline : ArrayLike | None, optional
        Baseline of ``signal``, same length. Default is None, a zero
        baseline.

    Returns
    -------
    NDArray[np.float64]
        Time product per breath, in signal units times seconds.

    Warns
    -----
    UserWarning
        If a curve is not entirely on one side of the baseline.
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
    baseline: ArrayLike | None = None,
    ref_signal: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute the area under the baseline (AUB) of each breath.

    The AUB is the area between the baseline and a reference level,
    integrated from each start to each end index (inclusive). The
    deflection direction is taken from the sign of most of
    ``signal - baseline`` in the breath. For a positive deflection the
    reference is the minimum of ``ref_signal`` within ``aub_window_s``
    samples of the peak; for a negative deflection, the maximum.

    Parameters
    ----------
    signal : ArrayLike
        1-D signal.
    fs : int
        Sampling rate in Hz.
    peak_idxs : ArrayLike
        Sample index of the peak of each breath.
    start_idxs : ArrayLike
        Start index of each breath.
    end_idxs : ArrayLike
        End index (inclusive) of each breath.
    aub_window_s : int
        Samples before and after each peak to search for the reference
        level, despite the name.
    baseline : ArrayLike | None
        Baseline of ``signal``, same length. None is treated as a zero
        baseline.
    ref_signal : ArrayLike | None, optional
        Signal in which to search for the reference level. Default is
        None, which uses ``signal``.

    Returns
    -------
    aubs : NDArray[np.float64]
        AUB per breath, in signal units times seconds.
    y_refs : NDArray[np.float64]
        Reference level per breath.

    Warns
    -----
    UserWarning
        If a curve is not entirely on one side of the baseline.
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


def percentile_snr(env: ArrayLike, window_length: int = 20480) -> float:
    """Estimate the signal-to-noise ratio (SNR) of an EMG envelope.

    In a centred moving window, the SNR is the ratio of the 75th to
    the 25th percentile of the envelope; the result is the median of
    this ratio over all windows. Based on Graßhoff (Crit. Care, 2021),
    "Surface EMG-based quantification of inspiratory effort: a
    quantitative comparison with Pes".

    Use an envelope without baseline subtraction: windows where the
    25th percentile is zero give invalid ratios.

    Parameters
    ----------
    env : ArrayLike
        1-D EMG envelope, without baseline subtraction.
    window_length : int, optional
        Window length in samples. Default is 20480 (10 s at 2048 Hz).

    Returns
    -------
    float
        Median SNR over all windows.

    Warns
    -----
    UserWarning
        If the 25th percentile is zero in some windows.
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
