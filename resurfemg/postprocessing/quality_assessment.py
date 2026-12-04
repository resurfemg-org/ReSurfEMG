"""Assess the quality of detected peaks and signals.

Copyright 2022 Netherlands eScience Center and University of Twente.
Licensed under the Apache License, version 2.0. See LICENSE for details.

Quality criteria for occlusion pressures, time products, bell-curve
shape, event timing and breath detection, mostly following Warnaar et
al. (2024).
"""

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
    """Estimate the signal-to-noise ratio (SNR) of each peak.

    The SNR is the signal value at each peak divided by the median
    baseline within ``fs`` samples (1 s) on each side of the peak.

    Parameters
    ----------
    src_signal : ArrayLike
        1-D signal, e.g. an EMG envelope.
    peaks : ArrayLike
        Sample indices of the peaks.
    baseline : ArrayLike
        Baseline of ``src_signal``, same length.
    fs : int
        Sampling rate in Hz; also the half-width of the baseline window
        in samples.

    Returns
    -------
    NDArray[np.float64]
        SNR per peak.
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
    et al. (2024). Poccs are labelled invalid if:
    - too many negative deflections happen in the upslope
        (the 10th percentile of the upslope < ``dp_up_10_threshold``)
    - the upslope is too steep
        (the 90th percentile of the upslope > ``dp_up_90_threshold``)
    - the upslope is too steep relative to the pressure-time product
        (the ratio of the 90th percentile of the upslope to the square root
        of the pressure-time product) > ``dp_up_90_norm_threshold``),
    A steep upslope suggests the occlusion was released before the
    patient's inspiratory effort ended. The differences are per sample,
    so the thresholds depend on the sampling rate.

    Parameters
    ----------
    p_vent_signal : ArrayLike
        Airway pressure, e.g. in cmH2O.
    pocc_peaks : ArrayLike
        Sample index of each Pocc nadir (the negative pressure peak).
    pocc_ends : ArrayLike
        Sample index of the end of each Pocc.
    ptp_occs : ArrayLike
        Pressure-time product of each Pocc.
    dp_up_10_threshold : float, optional
        The 10th percentile of the upslope differences must exceed
        this, in pressure units per sample. Default is 0.
    dp_up_90_threshold : float, optional
        Maximum 90th percentile of the upslope differences, in pressure
        units per sample. Default is 2.
    dp_up_90_norm_threshold : float, optional
        Maximum 90th percentile divided by ``sqrt(ptp_occs)``. Default
        is 0.8.

    Returns
    -------
    valid_poccs : NDArray[np.bool_]
        True for valid Poccs.
    criteria_matrix : NDArray[np.float64]
        Shape ``(3, n_poccs)``: 10th percentile, 90th percentile and
        normalized 90th percentile per Pocc.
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

    Compares the median interval between EMG peaks with the median
    interval between ECG peaks. A ratio of at least ``threshold`` means
    the respiratory rate is lower than the heart rate, as expected.

    Parameters
    ----------
    ecg_peak_idxs : ArrayLike
        Sample indices of the ECG peaks.
    emg_peak_idxs : ArrayLike
        Sample indices of the EMG peaks, at the same sampling rate.
    threshold : float, optional
        Minimum ratio of median EMG interval to median ECG interval.
        Default is 1.1.

    Returns
    -------
    bool
        True if the ratio is at least ``threshold``.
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

    return bool(t_delta_relative >= threshold)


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
    Warnaar et al. (2024). For each peak, the percentage is
    ``100 * AUB / (time product + AUB)``, computed with
    :func:`resurfemg.postprocessing.features.time_product` and
    :func:`resurfemg.postprocessing.features.area_under_baseline`. A
    peak is valid if its percentage is at most ``aub_threshold``.

    Parameters
    ----------
    signal : ArrayLike
        1-D signal in which the peaks were detected.
    fs : int
        Sampling rate in Hz.
    peak_idxs : ArrayLike
        Sample index of each peak.
    start_idxs : ArrayLike
        Start index of each peak.
    end_idxs : ArrayLike
        End index (inclusive) of each peak.
    baseline : ArrayLike
        Baseline of ``signal``, same length.
    aub_window_s : int | None, optional
        Samples before and after each peak to search for the reference
        level, despite the name. Default is None, which uses
        ``5 * fs``.
    ref_signal : ArrayLike | None, optional
        Signal in which to search for the reference level. Default is
        None, which uses ``signal``.
    aub_threshold : float, optional
        Maximum percentage for a valid peak. Default is 40.

    Returns
    -------
    valid_timeproducts : NDArray[np.bool_]
        True where the percentage is at most ``aub_threshold``.
    percentages_aub : NDArray[np.float64]
        Percentage area under the baseline per peak.
    y_refs : NDArray[np.float64]
        Reference level per peak.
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
    """Flag peaks with an unusually high area under the baseline (AUB).

    A peak is valid if its AUB is below ``threshold_factor`` times the
    ``threshold_percentile`` percentile of all AUBs.

    Parameters
    ----------
    aubs : ArrayLike
        AUB per peak, see
        :func:`resurfemg.postprocessing.features.area_under_baseline`.
    threshold_percentile : float, optional
        Percentile (0-100) used as the reference. Default is 75.
    threshold_factor : float, optional
        Multiple of the reference above which an AUB is too high.
        Default is 4.

    Returns
    -------
    NDArray[np.bool_]
        True where the AUB is below the threshold.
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

    A time product is valid if it is below ``upper_factor`` times the
    ``upper_percentile`` percentile and above ``lower_factor`` times
    the ``lower_percentile`` percentile of all time products.

    Parameters
    ----------
    time_products : ArrayLike
        Time product per peak, see
        :func:`resurfemg.postprocessing.features.time_product`.
    upper_percentile : float, optional
        Percentile (0-100) for the upper reference. Default is 95.
    upper_factor : float, optional
        Multiple of the upper reference. Default is 10.
    lower_percentile : float, optional
        Percentile (0-100) for the lower reference. Default is 5.
    lower_factor : float, optional
        Multiple of the lower reference. Default is 0.1.

    Returns
    -------
    NDArray[np.bool_]
        True where the time product is within bounds.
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
    """Flag manoeuvres without a supported breath since the previous one.

    Two manoeuvres (e.g. Poccs) without a ventilator-supported breath
    in between are consecutive, and the second one is invalid. The
    first manoeuvre is always valid. Both index arrays must use the
    same sampling rate.

    Parameters
    ----------
    ventilator_breath_idxs : ArrayLike
        Sample indices of supported breaths, e.g. from
        ``event_detection.detect_ventilator_breath``.
    manoeuvres_idxs : ArrayLike
        Sample indices of the manoeuvres, in ascending order.

    Returns
    -------
    NDArray[np.bool_]
        True for manoeuvres with at least one supported breath since
        the previous manoeuvre.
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

    Assess how well each peak fits a bell curve., as in Warnaar et al. (2024).
    For each peak, the signal minus its minimum within ``bell_window_s``
    samples of the peak is fitted with ``math_operations.bell_curve``, with the
    curve centre within 0.5 s of the peak. The bell error is the absolute area
    between the signal and the fitted curve over the peak; a peak is valid if
    this is at most ``bell_threshold`` percent of its time product.
    Peaks shorter than 4 samples are extended to 4 samples for the fit.

    Parameters
    ----------
    peak_idxs : ArrayLike
        Sample index of each peak.
    start_idxs : ArrayLike
        Start index of each peak.
    end_idxs : ArrayLike
        End index (inclusive) of each peak.
    signal : ArrayLike
        1-D signal, e.g. an EMG envelope or airway pressure.
    fs : int
        Sampling rate in Hz.
    time_products : ArrayLike
        Time product per peak, e.g. from
        :func:`resurfemg.postprocessing.features.time_product`.
    bell_window_s : int | None, optional
        Samples before and after each peak to search for the minimum,
        despite the name. Default is None, which uses ``5 * fs``.
    bell_threshold : float, optional
        Maximum bell error, in percent of the time product, for a valid
        peak. Default is 40.

    Returns
    -------
    valid_peak : NDArray[np.bool_]
        True where the percentage bell error is at most
        ``bell_threshold``.
    bell_error : NDArray[np.float64]
        Bell error per peak, in signal units times seconds; NaN if the
        fit failed.
    percentage_bell_error : NDArray[np.float64]
        Bell error as a percentage of the time product.
    y_min : NDArray[np.float64]
        Signal minimum used as the fit offset, per peak.
    fitted_parameters : NDArray[np.float64]
        Fitted bell-curve parameters, shape ``(n_peaks, 3)``.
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
    """Check that events in one set precede the paired events in another.

    For each pair, ``t_events_2 - t_events_1`` must be at least
    ``delta_min`` and, if given, at most ``delta_max``.

    Parameters
    ----------
    t_events_1 : ArrayLike
        Times of the events that should come first.
    t_events_2 : ArrayLike
        Times of the events that should come second, same length.
    delta_min : float, optional
        Minimum delay from event 1 to event 2. Default is 0.
    delta_max : float | None, optional
        Maximum delay from event 1 to event 2. Default is None, no
        maximum.

    Returns
    -------
    correct_timing : NDArray[np.bool_]
        True where the delay is within bounds.
    delta_time : NDArray[np.float64]
        Delay ``t_events_2 - t_events_1`` per pair.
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
    """Compare the number of detected EMG breaths with the ventilator rate.

    The detected fraction is the number of EMG breaths divided by the
    number of breaths expected from ``rr_vent`` over ``t_emg``.

    Parameters
    ----------
    emg_breath_idxs : ArrayLike
        Sample indices of the detected EMG breaths.
    t_emg : float
        Recording duration in seconds.
    rr_vent : float
        Ventilator respiratory rate in breaths per minute.
    min_fraction : float, optional
        Minimum detected fraction. Default is 0.1.

    Returns
    -------
    detected_fraction : float
        Detected EMG breaths as a fraction of the expected number.
    criterium_met : bool
        True if ``detected_fraction`` is at least ``min_fraction``.
    """
    detected_fraction = float(
        len(np.asarray(emg_breath_idxs)) / (rr_vent * t_emg / 60)
    )
    criterium_met = detected_fraction >= min_fraction
    return (detected_fraction, criterium_met)
