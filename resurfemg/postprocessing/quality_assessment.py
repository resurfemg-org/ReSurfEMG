"""Copyright 2022 Netherlands eScience Center and University of Twente
Licensed under the Apache License, version 2.0. See LICENSE for details.

This file contains functions to determine peak and signal quality from
preprocessed EMG arrays.
"""  # noqa: D205

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import trapezoid
from scipy.optimize import curve_fit

import resurfemg.helper_functions.math_operations as mo
import resurfemg.postprocessing.features as feat


def snr_pseudo(
    src_signal: ArrayLike,
    peaks: ArrayLike,
    baseline: ArrayLike,
    fs: int,
) -> NDArray[np.float64]:
    """Compute the approximate SNR of the signal relative to baseline.

    Approximate the signal-to-noise ratio (SNR) of the signal based
    on the peak height relative to the baseline.

    Parameters
    ----------
    src_signal : ArrayLike
        Signal to evaluate
    peaks : ArrayLike
        list of individual peak indices
    baseline : ArrayLike
        Baseline signal to evaluate SNR to.
    fs : int
        sampling rate
    src_signal : ArrayLike


    Returns
    -------
    snr_peaks: NDArray[np.float64]
        the SNR per peak

    """
    peaks = np.asarray(peaks)
    src_signal = np.asarray(src_signal)
    baseline = np.asarray(baseline)
    peak_heights = np.zeros((len(peaks),))
    noise_heights = np.zeros((len(peaks),))

    for peak_nr, idx in enumerate(peaks):
        peak_heights[peak_nr] = src_signal[idx]
        start_idx = max([0, idx - fs])
        end_i = min([len(src_signal), idx + fs])
        noise_heights[peak_nr] = np.median(baseline[start_idx:end_i])

    return np.divide(peak_heights, noise_heights)


def pocc_quality(
    p_vent_signal: ArrayLike,
    pocc_peaks: ArrayLike,
    pocc_ends: ArrayLike,
    ptp_occs: ArrayLike,
    dp_up_10_threshold: float = 0.0,
    dp_up_90_threshold: float = 2.0,
    dp_up_90_norm_threshold: float = 0.8,
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Evaluate the quality of occlusion pressure peaks (Poccs).

    Evaluation of occlusion pressure (Pocc) quality, in accordance with Warnaar
    et al. (2024). Poccs are labelled invalid if too many negative deflections
    happen in the upslope (first decile < 0), or if the upslope is to steep
    (high absolute or relative 9th decile), indicating occlusion release before
    the patient's inspiriratory effort has ended.

    Parameters
    ----------
    p_vent_signal : ArrayLike
        Airway pressure signal
    pocc_peaks : ArrayLike
        list of individual peak indices
    pocc_ends : ArrayLike
        list of individual peak end indices
    ptp_occs : ArrayLike
        list of pressure-time product values per peak
    dp_up_10_threshold : float, optional, default=0.0
        Minimum first decile of upslope after the (negative) occlusion pressure
        peak
    dp_up_90_threshold : float, optional, default=2.0
        Maximum 9th decile of upslope after the (negative) occlusion pressure
        peak
    dp_up_90_norm_threshold : float, optional, default=0.8
        Maximum 9th decile of upslope after the (negative) occlusion pressure
        peak

    Returns
    -------
    valid_poccs: NDArray[np.bool_]
        boolean list of valid Pocc peaks
    criteria_matrix: NDArray[np.float64]
        matrix of the three criteria used to evaluate Pocc quality

    """
    pocc_peaks = np.asarray(pocc_peaks, dtype=int)
    pocc_ends = np.asarray(pocc_ends, dtype=int)
    ptp_occs = np.asarray(ptp_occs)
    p_vent_signal = np.asarray(p_vent_signal)

    dp_up_10 = np.zeros((len(pocc_peaks),))
    dp_up_90 = np.zeros((len(pocc_peaks),))
    dp_up_90_norm = np.zeros((len(pocc_peaks),))
    for idx, pocc_peak in enumerate(pocc_peaks):
        end_i = pocc_ends[idx]
        dp = (
            p_vent_signal[pocc_peak + 1 : end_i]
            - p_vent_signal[pocc_peak : end_i - 1]
        )
        dp_up_10[idx] = np.percentile(dp, 10)
        dp_up_90[idx] = np.percentile(dp, 90)
        dp_up_90_norm[idx] = dp_up_90[idx] / np.sqrt(ptp_occs[idx])

    criteria_matrix = np.array([dp_up_10, dp_up_90, dp_up_90_norm])
    criteria_bool_matrix = np.array(
        [
            dp_up_10 <= dp_up_10_threshold,
            dp_up_90 > dp_up_90_threshold,
            dp_up_90_norm > dp_up_90_norm_threshold,
        ]
    )
    valid_poccs = ~np.any(criteria_bool_matrix, axis=0)
    return valid_poccs, criteria_matrix


def interpeak_dist(
    ecg_peak_idxs: ArrayLike,
    emg_peak_idxs: ArrayLike,
    threshold: float = 1.1,
) -> bool:
    """Evaluate the interpeak distance between ECG and EMG peaks.

    Calculate the median interpeak distances for ECG and EMG and check if their
    ratio is above the given threshold, i.e. if cardiac frequency is higher
    than respiratory frequency (True).

    Parameters
    ----------
    ecg_peak_idxs : ArrayLike
        Indices of ECG peaks
    emg_peak_idxs : ArrayLike
        Indices of EMG peaks
    threshold : float, optional, default=1.1
        The threshold value to compare against. Default is 1.1

    Returns
    -------
    valid_interpeak: bool
        Boolean value if the interpeak distance is valid

    """
    ecg_peak_idxs = np.asarray(ecg_peak_idxs, dtype=int)
    emg_peak_idxs = np.asarray(emg_peak_idxs, dtype=int)
    # Calculate median interpeak distance for ECG
    t_delta_ecg_med = np.median(
        np.array(ecg_peak_idxs[1:]) - np.array(ecg_peak_idxs[:-1])
    )
    # # Calculate median interpeak distance for EMG
    t_delta_emg_med = np.median(
        np.array(emg_peak_idxs[1:]) - np.array(emg_peak_idxs[:-1])
    )
    # Check if each median interpeak distance is above the threshold
    t_delta_relative = t_delta_emg_med / t_delta_ecg_med

    return t_delta_relative >= threshold


def percentage_under_baseline(
    signal: ArrayLike,
    fs: int,
    peak_idxs: ArrayLike,
    start_idxs: ArrayLike,
    end_idxs: ArrayLike,
    baseline: ArrayLike,
    aub_window_s: int | None = None,
    ref_signal: ArrayLike | None = None,
    aub_threshold: float = 40.0,
) -> tuple[NDArray[np.bool_], NDArray[np.float64], NDArray[np.float64]]:
    """Calculate the percentage area under the baseline.

    Calculate the percentage area under the baseline, in accordance with
    Warnaar et al. (2024).

    Parameters
    ----------
    signal : ArrayLike
        signal in which the peaks are detected
    fs : int
        sampling frequency
    peak_idxs : ArrayLike
        list of individual peak indices
    start_idxs : ArrayLike
        list of individual peak start indices
    end_idxs : ArrayLike
        list of individual peak end indices
    baseline : ArrayLike
        running baseline of the signal
    aub_window_s : int, optional
        number of samples before and after peak_idxs to look for the nadir.
        Defaults to 5 * fs.
    ref_signal : ArrayLike, optional
        signal in which the nadir is searched. Defaults to the input signal.
    aub_threshold : float, optional, default=40.0
        maximum aub error percentage for a peak

    Returns
    -------
    valid_timeproducts: NDArray[np.bool_]
        boolean list of valid time products

    """
    if aub_window_s is None:
        aub_window_s = 5 * fs

    if ref_signal is None:
        ref_signal = signal

    time_products = feat.time_product(
        signal,
        fs,
        start_idxs,
        end_idxs,
        baseline,
    )
    aubs, y_refs = feat.area_under_baseline(
        signal,
        fs,
        peak_idxs,
        start_idxs,
        end_idxs,
        aub_window_s,
        baseline,
        ref_signal=signal,
    )

    percentages_aub = aubs / (time_products + aubs) * 100
    valid_timeproducts = percentages_aub <= aub_threshold

    return valid_timeproducts, percentages_aub, y_refs


def detect_local_high_aub(
    aubs: ArrayLike,
    threshold_percentile: float = 75.0,
    threshold_factor: float = 4.0,
) -> NDArray[np.bool_]:
    """Detect local upward deflections in the area under the baseline.

    Parameters
    ----------
    aubs : ArrayLike
        List of area under the baseline values. See
        `resurfemg.postprocessing.features.area_under_baseline`.
    threshold_percentile : float, optional, default = 75.0
        percentile for detecting high baseline
    threshold_factor : float, optional, default = 4.0
        multiplication factor for threshold_percentile

    Returns
    -------
    valid_aubs: NDArray[np.bool_]
        valid_aubs: Boolean list of aub values under threshold

    """
    aubs = np.asarray(aubs)
    threshold = threshold_factor * np.percentile(aubs, threshold_percentile)
    return aubs < threshold


def detect_extreme_time_products(
    time_products: ArrayLike,
    upper_percentile: float = 95.0,
    upper_factor: float = 10.0,
    lower_percentile: float = 5.0,
    lower_factor: float = 0.1,
) -> NDArray[np.bool_]:
    """Detect extreme (high or low) time product values.

    See `postprocessing.features.time_product`.

    Parameters
    ----------
    time_products : ArrayLike
        List of time_productsvalues.
    upper_percentile : float, optional, default = 95.0
        percentile for detecting high time products
    upper_factor : float, optional, default = 10.0
        multiplication factor for upper_percentile
    lower_percentile : float, optional, default = 5.0
        percentile for detecting low time products
    lower_factor : float, optional, default = 0.1
        multiplication factor for lower_percentile

    Returns
    -------
    valid_etps: NDArray[np.bool_]
        Boolean list of time product values within bounds

    """
    time_products = np.asarray(time_products)
    upper_threshold = upper_factor * np.percentile(
        time_products, upper_percentile
    )
    lower_threshold = lower_factor * np.percentile(
        time_products, lower_percentile
    )
    return np.all(
        np.array(
            [time_products < upper_threshold, time_products > lower_threshold]
        ),
        axis=0,
    )


def detect_non_consecutive_manoeuvres(
    ventilator_breath_idxs: ArrayLike, manoeuvres_idxs: ArrayLike
) -> NDArray[np.bool_]:
    """Detect manoeuvres with no supported breaths in between.

    Detect manoeuvres (for example Pocc) with no supported breaths
    in between. Input are the ventilator breaths, to be detected with the
    function post_processing.event_detecton.detect_supported_breaths
    If no supported breaths are detected in between two manoeuvres,
    valid_manoeuvres is 'True'.
    Note: fs of both signals should be equal.

    Parameters
    ----------
    ventilator_breath_idxs : ArrayLike
        list of supported breath indices
    manoeuvres_idxs : ArrayLike
        list of manoeuvres indices

    Returns
    -------
    valid_manoeuvres: NDArray[np.bool_]
        Boolean list of valid manoeuvres

    """
    manoeuvres_idxs = np.asarray(manoeuvres_idxs, dtype=int)
    consecutive_manoeuvres = np.zeros(len(manoeuvres_idxs), dtype=bool)
    for idx, _ in enumerate(manoeuvres_idxs):
        if idx > 0:
            # Check for supported breaths in between two Poccs
            intermediate_breaths = np.equal(
                (manoeuvres_idxs[idx - 1] < ventilator_breath_idxs),
                (ventilator_breath_idxs < manoeuvres_idxs[idx]),
            )

            # If no supported breaths are detected in between, a
            # 'double dip' is detected
            intermediate_breath_count = np.sum(intermediate_breaths)
            if intermediate_breath_count > 0:
                consecutive_manoeuvres[idx] = False
            else:
                consecutive_manoeuvres[idx] = True
        else:
            consecutive_manoeuvres[idx] = False

    return np.logical_not(consecutive_manoeuvres)


def evaluate_bell_curve_error(
    peak_idxs: ArrayLike,
    start_idxs: ArrayLike,
    end_idxs: ArrayLike,
    signal: ArrayLike,
    fs: int,
    time_products: ArrayLike,
    bell_window_s: int | None = None,
    bell_threshold: float = 40.0,
) -> tuple[
    NDArray[np.bool_],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Calculate the bell-curve error of signal peaks.

    Calculate the bell-curve error of signal peaks, in accordance with Warnaar
    et al. (2024).

    Parameters
    ----------
    signal : ArrayLike
        filtered signal
    peak_idxs : ArrayLike
        list of peak indices
    start_idxs : ArrayLike
        list of onsets indices
    end_idxs : ArrayLike
        list of offsets indices
    fs : int
        sampling rate
    time_products : ArrayLike
        list of area under the curves per peak
    bell_window_s : int, optional
        number of samples before and after peak_idxs to look for the nadir.
        Defaults to fs * 5.
    bell_threshold : float, optional, default=40.0
        maximum bell error percentage for a valid peak

    Returns
    -------
    valid_peak: NDArray[np.bool_]
        boolean list of valid peaks
    bell_error: NDArray[np.float64]
        the calculated bell error per peak
    percentage_bell_error: NDArray[np.float64]
        the calculated bell error per peak as a percentage of the time product
    y_min: NDArray[np.float64]
        the calculated nadir per peak
    fitted_parameters: NDArray[np.float64]
        the fitted bell curve parameters per peak

    """
    peak_idxs = np.asarray(peak_idxs, dtype=int)
    start_idxs = np.asarray(start_idxs, dtype=int)
    end_idxs = np.asarray(end_idxs, dtype=int)
    time_products = np.asarray(time_products)
    signal = np.asarray(signal)
    if bell_window_s is None:
        bell_window_s = fs * 5
    t = np.array([i / fs for i in range(len(signal))])

    bell_error = np.zeros((len(peak_idxs),))
    percentage_bell_error = np.zeros((len(peak_idxs),))
    fitted_parameters = np.zeros((len(peak_idxs), 3))
    y_min = np.zeros((len(peak_idxs),))
    for idx, (peak_idx, start_idx, end_i, tp) in enumerate(
        zip(peak_idxs, start_idxs, end_idxs, time_products, strict=True)
    ):
        baseline_start_idx = max(0, peak_idx - bell_window_s)
        baseline_end_i = min(len(signal) - 1, peak_idx + bell_window_s)
        y_min[idx] = np.min(signal[baseline_start_idx:baseline_end_i])

        plus_idx = 3 - (end_i - start_idx) if end_i - start_idx < 3 else 0  # noqa: PLR2004

        x_data = t[start_idx : end_i + 1 + plus_idx]
        y_data = signal[start_idx : end_i + 1 + plus_idx] - y_min[idx]

        if (
            np.any(np.isnan(x_data))
            or np.any(np.isnan(y_data))
            or np.any(np.isinf(x_data))
            or np.any(np.isinf(y_data))
        ):
            print(
                f"NaNs or Infs detected in data for peak index {idx}. "
                "Skipping this peak."
            )
            bell_error[idx] = np.nan
            continue

        try:
            popt, *_ = curve_fit(
                mo.bell_curve,
                x_data,
                y_data,
                bounds=(
                    [0.0, t[peak_idx] - 0.5, 0.0],
                    [np.inf, t[peak_idx] + 0.5, np.inf],
                ),
            )
        except RuntimeError as e:
            print(f"Curve fitting failed for peak index {idx} with error: {e}")
            bell_error[idx] = np.nan
            popt = np.array([np.nan, np.nan, np.nan])
            continue

        bell_error[idx] = trapezoid(
            np.abs(
                signal[start_idx : end_i + 1]
                - (mo.bell_curve(t[start_idx : end_i + 1], *popt) + y_min[idx])
            ),
            dx=1 / fs,
        )
        percentage_bell_error[idx] = bell_error[idx] / tp * 100
        fitted_parameters[idx, :] = popt

    valid_peak = percentage_bell_error <= bell_threshold

    return (
        valid_peak,
        bell_error,
        percentage_bell_error,
        y_min,
        fitted_parameters,
    )


def evaluate_event_timing(
    t_events_1: ArrayLike,
    t_events_2: ArrayLike,
    delta_min: float = 0.0,
    delta_max: float | None = None,
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Verify the timing of two sets of events.

    Evaluate whether the timing of the events in `t_events_1` preceeds the
    events in `t_events_2` minimally by `delta_min` and maximally by
    `delta_max`. `t_events_1` and `t_events_2` should be the same length.

    Parameters
    ----------
    t_events_1 : ArrayLike
        Timing of the events that should happen first
    t_events_2 : ArrayLike
        Timing of the events that should happen second
    delta_min : float, optional, default=0.0
        The delta time event 1 should at least preceed event 2.
    delta_max : float, optional
        The delta time event 1 should maximally preceed event 2.

    Returns
    -------
    correct_timing: NDArray[np.bool_]
        Boolean list of correct timing

    """
    delta_time = np.array(t_events_2) - np.array(t_events_1)
    min_crit = delta_time >= delta_min
    if delta_max is not None:
        max_crit = delta_time <= delta_max
        correct_timing = np.all(np.array([min_crit, max_crit]), axis=0)
    else:
        correct_timing = min_crit
    return correct_timing, delta_time


def evaluate_respiratory_rates(
    emg_breath_idxs: ArrayLike,
    t_emg: float,
    rr_vent: float,
    min_fraction: float = 0.1,
) -> tuple[float, bool]:
    """Evaluate the fraction of EMG breaths vs ventilatory respiratory rate.

    This function evaluates fraction of detected EMG breaths relative to the
    ventilatory respiratory rate.

    Parameters
    ----------
    emg_breath_idxs : ArrayLike
        EMG breath indices
    t_emg : float
        Recording time in seconds
    rr_vent : float
        ventilatory respiratory rate (breath/min)
    min_fraction : float, optional, default=0.1
        Required minimum detected fraction of EMG breaths

    Returns
    -------
    detected_fraction: float
        Fraction of detected EMG breaths

    """
    detected_fraction = float(
        len(np.asarray(emg_breath_idxs)) / (rr_vent * t_emg / 60)
    )
    criterium_met = detected_fraction >= min_fraction
    return (detected_fraction, criterium_met)
