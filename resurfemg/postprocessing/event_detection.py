"""Copyright 2022 Netherlands eScience Center and University of Twente
Licensed under the Apache License, version 2.0. See LICENSE for details.

This file contains functions to extract detect peak, on- and offset samples.
"""  # noqa: D205

import warnings

import numpy as np
import scipy
import scipy.signal
from numpy.typing import ArrayLike, NDArray

from resurfemg.helper_functions.math_operations import derivative


def find_occluded_breaths(
    p_vent: ArrayLike,
    fs: int,
    peep: float,
    start_idx: int = 0,
    end_idx: int | None = None,
    prominence_factor: float = 0.8,
    min_width_s: int | None = None,
    distance_s: int | None = None,
) -> NDArray[np.int_]:
    """Find end-expiratory occlusion manoeuvres (Pocc) in ventilator pressure.

    Find end-expiratory occlusion manoeuvres (Pocc) in ventilator pressure
    timeseries data. start_idx and end_idx specify the samples to look into.
    The prominence_factor, min_width_s, and distance_s specify the minimal
    peak prominence relative to the PEEP level, peak width in samples, and
    distance to other peaks.

    Parameters
    ----------
    p_vent : ArrayLike
        ventilator pressure signal
    fs : int
        sampling rate of the ventilator signal
    peep : float
        positive end-expiratory pressure
    start_idx : int, optional, default=0
        start index to start looking for Pocc manoeuvres (Default value = 0)
    end_idx : int, optional
        end index to start looking for Pocc manoeuvres. Defaults to the length
        of p_vent.
    prominence_factor : float, optional, default=0.8
        multiplier in setting the minimum peak prominence
    min_width_s : int, optional
        minimum peak width in samples. Defaults to 0.1 * fs.
    distance_s : int, optional
        mininum interpeak distance in samples. Defaults to 0.5 * fs.

    Returns
    -------
    peak_idxs : NDArray[np.int_]
        list of Pocc peak indices

    """
    p_vent = np.asarray(p_vent)
    if end_idx is None:
        end_idx = len(p_vent) - 1

    if min_width_s is None:
        if fs is None:
            msg = (
                "Minimmal peak min_width_s and ventilator"
                " sampling rate are not defined."
            )
            raise ValueError(msg)
        min_width_s = int(0.1 * fs)

    if distance_s is None:
        if fs is None:
            msg = (
                "Minimmal peak distance and ventilator sampling"
                " rate are not defined."
            )
            raise ValueError(msg)
        distance_s = int(0.5 * fs)

    prominence = prominence_factor * np.abs(peep - min(p_vent))
    height = prominence - peep

    peak_idxs, _ = scipy.signal.find_peaks(
        -p_vent[start_idx:end_idx],
        height=height,
        prominence=prominence,
        width=min_width_s,
        distance=distance_s,
    )
    return peak_idxs


def onoffpeak_baseline_crossing(
    signal_env: ArrayLike,
    baseline: ArrayLike,
    peak_idxs: ArrayLike,
) -> tuple[
    NDArray[np.int_],
    NDArray[np.int_],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.bool_],
]:
    """Get on- and offsets of peaks in a signal by zero crossing the baseline.

    This function calculates the peaks of each breath using the
    slopesum baseline of envelope data.

    Parameters
    ----------
    signal_env : ArrayLike
        envelope signal
    baseline : ArrayLike
        baseline signal of EMG data for baseline detection
    peak_idxs : ArrayLike
        list of peak indices for which to find on- and offset

    Returns
    -------
    peak_start_idxs : NDArray[np.int_]
        list of start indices of the peaks
    peak_end_idxs : NDArray[np.int_]
        list of end indices of the peaks
    valid_starts_bools : NDArray[np.bool_]
        list of boolean values for valid starts
    valid_ends_bools : NDArray[np.bool_]
        list of boolean values for valid ends
    valid_peaks : NDArray[np.bool_]
        list of boolean values for valid peaks

    """
    signal_env = np.asarray(signal_env)
    peak_idxs = np.asarray(peak_idxs)
    # Detect the sEAdi on- and offsets
    baseline_crossings_idx = np.nonzero(
        np.diff(np.sign(signal_env - baseline)) != 0
    )[0]

    peak_start_idxs = np.zeros((len(peak_idxs),), dtype=int)
    peak_end_idxs = np.zeros((len(peak_idxs),), dtype=int)
    valid_starts_bools = np.array([True for _ in range(len(peak_idxs))])
    valid_ends_bools = np.array([True for _ in range(len(peak_idxs))])
    for peak_nr, peak_idx in enumerate(peak_idxs):
        delta_samples = (
            peak_idx
            - baseline_crossings_idx[baseline_crossings_idx < peak_idx]
        )
        if len(delta_samples) < 1:
            peak_start_idxs[peak_nr] = 0
            peak_end_idxs[peak_nr] = baseline_crossings_idx[
                baseline_crossings_idx > peak_idx
            ][0]
        else:
            a = np.argmin(delta_samples)

            peak_start_idxs[peak_nr] = int(baseline_crossings_idx[a])
            if a < len(baseline_crossings_idx) - 1:
                peak_end_idxs[peak_nr] = int(baseline_crossings_idx[a + 1])
            else:
                peak_end_idxs[peak_nr] = len(signal_env) - 1

        # Evaluate start validity
        if (peak_nr > 0) and (peak_start_idxs[peak_nr] > peak_idx):
            valid_starts_bools[peak_nr] = False

        # Evaluate end validity
        if (peak_nr < (len(peak_idxs) - 2)) and (
            valid_ends_bools[peak_nr] > peak_idxs[peak_nr + 1]
        ):
            valid_ends_bools[peak_nr] = False

        # Evaluate conflicts
        if (peak_nr > 0) and (
            peak_start_idxs[peak_nr] <= peak_end_idxs[peak_nr - 1]
        ):
            if valid_starts_bools[peak_nr] is False:
                # The current start is already labelled as incorrect
                pass
            elif valid_ends_bools[peak_nr - 1] is False:
                # The previous end is already labelled as incorrect
                pass
            elif (peak_idx - peak_start_idxs[peak_nr]) > (
                peak_end_idxs[peak_nr - 1] - peak_idxs[peak_nr - 1]
            ):
                # New start is further apart from peak idx than previous end
                # New start is probably invalid
                valid_starts_bools[peak_nr] = False
            else:
                # Previous end is further apart from peak idx than new start
                # Previous end is probably invalid
                valid_ends_bools[peak_nr - 1] = False

    valid_peaks = np.asarray(
        [
            valid_detections[0] and valid_detections[1]
            for valid_detections in zip(valid_starts_bools, valid_ends_bools)  # noqa: B905
        ]
    ).astype(bool)

    return (
        peak_start_idxs,
        peak_end_idxs,
        valid_starts_bools,
        valid_ends_bools,
        valid_peaks,
    )


def onoffpeak_slope_extrapolation(  # noqa: PLR0912
    signal_env: ArrayLike,
    fs: int,
    peak_idxs: ArrayLike,
    slope_window_s: int,
) -> tuple[
    NDArray[np.int_],
    NDArray[np.int_],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.bool_],
]:
    """Get on- and offsets of peaks in a signal via slope extrapolation.

    This function calculates the peak on- and offsets of a signal by extra-
    polating the maximum slopes in de slope_window_s to the zero crossings.
    The validity arrays provide feedback on the validity of the detected on-
    and offsets, aiming to prevent onsets after peak indices, offsets before
    peak indices, and overlapping peaks.

    Parameters
    ----------
    signal_env : ArrayLike
        signal to identify on- and offsets in
    fs : int
        sampling rate of the signal
    peak_idxs : ArrayLike
        list of peak indices for which to find on- and offset
    slope_window_s : int
        how many samples on each side to use for the comparison to consider
        for detecting the local maximum slope


    Returns
    -------
    peak_start_idxs : NDArray[np.int_]
        list of start indices of the peaks
    peak_end_idxs : NDArray[np.int_]
        list of end indices of the peaks
    valid_starts_bools : NDArray[np.bool_]
        list of boolean values for valid starts
    valid_ends_bools : NDArray[np.bool_]
        list of boolean values for valid ends
    valid_peaks : NDArray[np.bool_]
        list of boolean values for valid peaks
    """
    signal_env = np.asarray(signal_env)
    peak_idxs = np.asarray(peak_idxs)
    dsignal_dt = derivative(signal_env, fs)

    max_upslope_idxs = scipy.signal.argrelextrema(
        dsignal_dt, np.greater, order=slope_window_s
    )[0]
    max_downslope_idxs = scipy.signal.argrelextrema(
        dsignal_dt, np.less, order=slope_window_s
    )[0]

    peak_start_idxs = np.zeros((len(peak_idxs),), dtype=int)
    peak_end_idxs = np.zeros((len(peak_idxs),), dtype=int)
    valid_peaks = np.zeros((len(peak_idxs),), dtype=bool)
    valid_starts_bools = np.array([True for _ in range(len(peak_idxs))])
    valid_ends_bools = np.array([True for _ in range(len(peak_idxs))])
    prev_downslope = 0
    max_downslope_idx = 0
    new_upslope = 0
    for peak_nr, peak_idx in enumerate(peak_idxs):
        if len(max_upslope_idxs[max_upslope_idxs < peak_idx]) < 1:
            start_idx = 0
        else:
            max_upslope_idx = int(
                max_upslope_idxs[max_upslope_idxs < peak_idx][-1]
            )

            new_upslope = dsignal_dt[max_upslope_idx]
            y_val = signal_env[max_upslope_idx]
            dy_dt_val = dsignal_dt[max_upslope_idx]
            upslope_idx_ds = np.array(
                y_val * fs // (dy_dt_val), dtype=int
            ).astype(np.int64)

            start_idx = max([0, max_upslope_idx - upslope_idx_ds])

        peak_start_idxs[peak_nr] = start_idx

        if len(max_downslope_idxs[max_downslope_idxs > peak_idx]) < 1:
            end_idx = len(signal_env) - 1
        else:
            if peak_nr > 0:
                prev_downslope = dsignal_dt[max_downslope_idx]

            max_downslope_idx = int(
                max_downslope_idxs[max_downslope_idxs > peak_idx][0]
            )
            y_val = signal_env[max_downslope_idx]
            dy_dt_val = dsignal_dt[max_downslope_idx]
            downslope_idx_ds = np.array(
                y_val * fs // (dy_dt_val), dtype=int
            ).astype(np.int64)

            end_idx = min(
                [len(signal_env) - 1, max_downslope_idx - downslope_idx_ds]
            )

        peak_end_idxs[peak_nr] = end_idx

        # Evaluate start validity
        if start_idx > peak_idx:
            valid_starts_bools[peak_nr] = False

        # Evaluate end validity
        if end_idx < peak_idx:
            valid_ends_bools[peak_nr] = False

        if (peak_nr < (len(peak_idxs) - 2)) and (
            end_idx > peak_idxs[peak_nr + 1]
        ):
            valid_ends_bools[peak_nr] = False

        # Evaluate conflicts
        if (peak_nr > 0) and (start_idx < peak_end_idxs[peak_nr - 1]):
            if valid_ends_bools[peak_nr - 1] is False:
                # The previous end is already labelled as incorrect
                pass
            elif new_upslope > -prev_downslope:
                # New upslope is steeper than previous downslope
                # Previous downslope is probably invalid
                valid_ends_bools[peak_nr - 1] = False
            else:
                # Previous downslope is steeper than new upslope
                # New upslope is probably invalid
                valid_starts_bools[peak_nr] = False

    valid_peaks = np.asarray(
        [
            valid_detections[0] and valid_detections[1]
            for valid_detections in zip(valid_starts_bools, valid_ends_bools)  # noqa: B905
        ],
        dtype=bool,
    )

    return (
        peak_start_idxs,
        peak_end_idxs,
        valid_starts_bools,
        valid_ends_bools,
        valid_peaks,
    )


def detect_ventilator_breath(
    signal: ArrayLike,
    start_idx: int,
    end_idx: int,
    width_s: int,
    threshold: float | None = None,
    prominence: float | None = None,
    threshold_new: float | None = None,
    prominence_new: float | None = None,
) -> NDArray[np.int_]:
    """Detect breaths in a ventilator signal.

    Identify the breaths from the ventilator signal and return an array
    of ventilator peak breath indices, in two steps of peak detection.
    Input of threshold and prominence values is optional.

    Parameters
    ----------
    signal : ArrayLike
        Ventilator signal
    start_idx : int
        start sample of the window in which to be searched
    end_idx : int
        end sample of the window in which to be searched
    width_s : int
        required width of peak in samples
    threshold : int, optional
        required threshold of peaks, vertical threshold to neighbouring samples
        Defaults to 0.25 * 90th percentile of the signal in the window.
    prominence : int, optional
        required prominence of peaks.
        Defaults to 0.10 * 90th percentile of the signal in the window.
    threshold_new : int, optional
        required threshold of peaks in the second step.
        Defaults to 0.5 * 90th percentile of the peaks found in the window
        during the first step.
    prominence_new : int, optional
        required prominence of peaks in the second step.
        Defaults to 0.5 * 90th percentile of the signal in the window.


    Returns
    -------
    ventilator_breath_idxs : NDArray[np.int_]
        list of ventilator breath peak indices

    """
    signal = np.asarray(signal)
    start_idx = int(start_idx)
    end_idx = int(end_idx)
    v_t_slice = signal[int(start_idx) : int(end_idx)]
    if threshold is None:
        threshold = 0.25 * np.percentile(v_t_slice, 90)
    if prominence is None:
        prominence = 0.10 * np.percentile(v_t_slice, 90)

    resp_eff, _ = scipy.signal.find_peaks(
        v_t_slice, height=threshold, prominence=prominence, width=width_s
    )

    if threshold_new is None:
        threshold_new = 0.5 * np.percentile(v_t_slice[resp_eff], 90)
    if prominence_new is None:
        prominence_new = 0.5 * np.percentile(v_t_slice, 90)

    ventilator_breath_idxs, _ = scipy.signal.find_peaks(
        v_t_slice,
        height=threshold_new,
        prominence=prominence_new,
        width=width_s,
    )

    return ventilator_breath_idxs.astype(int)


def detect_emg_breaths(
    emg_env: ArrayLike,
    emg_baseline: ArrayLike | None = None,
    threshold: float = 0.0,
    prominence_factor: float = 0.5,
    min_peak_width_s: int = 1,
) -> NDArray[np.int_]:
    """Detect breaths in the EMG envelope.

    Identify the electrophysiological breaths from the EMG envelope and return
    an array breath peak indices. Input of baseline threshold, peak prominence
    factor, and minimal peak width are optional.

    Parameters
    ----------
    emg_env : ArrayLike
        1D EMG envelope signal
    emg_baseline : ArrayLike, optional
        EMG baseline. If none provided, 0 baseline is used.
    threshold : float, optional, default=0.0
        required threshold of peaks, vertical threshold to neighbouring samples
        (Default value = 0)
    prominence_factor : float, optional, default=0.5
        required prominence of peaks, relative to the 75th - 50th percentile of
        the emg_env above the baseline (Default value = 0.5)
    min_peak_width_s : int, optional, default=1
        required width of peak in samples (Default value = 1)

    Returns
    -------
    peak_idxs : NDArray[np.int_]
        list of EMG breath peak indices

    """
    emg_env = np.asarray(emg_env)
    emg_baseline = (
        np.asarray(emg_baseline)
        if emg_baseline is not None
        else np.zeros(emg_env.shape)
    )

    emg_env_delta = emg_env - emg_baseline
    prominence = prominence_factor * (
        np.nanpercentile(emg_env_delta, 75)
        + np.nanpercentile(emg_env_delta, 50)
    )
    peak_idxs, _ = scipy.signal.find_peaks(
        emg_env,
        height=threshold,
        prominence=prominence,
        width=min_peak_width_s,
    )

    return peak_idxs.astype(int)


def find_linked_peaks(
    signal_1_t_peaks: ArrayLike,
    signal_2_t_peaks: ArrayLike,
    tolerance_s: float | None = None,
) -> NDArray[np.int_]:
    """Link peaks in two signals based on timing proximity.

    Find the indices of the peaks in signal 2 closest to the time of the
    peaks in signal 1

    Parameters
    ----------
    signal_1_t_peaks : ArrayLike
        list of timing of peaks in signal 1
    signal_2_t_peaks : ArrayLike
        list of timing of peaks in signal 2
    tolerance_s : float, optional
        maximum allowed time difference between peaks in signal 1 and signal 2

    Returns
    -------
    peaks_idxs_signal_1_in_2 : NDArray[np.int_]
        Peak indices of signal 2 closest to the peaks in signal 1

    """
    signal_1_t_peaks = np.asarray(signal_1_t_peaks)
    signal_2_t_peaks = np.asarray(signal_2_t_peaks)
    peaks_idxs_signal_1_in_2 = np.zeros(signal_1_t_peaks.shape, dtype=float)
    for idx, signal_1_t_peak in enumerate(signal_1_t_peaks):
        min_idx = np.argmin(np.abs(signal_2_t_peaks - signal_1_t_peak))
        if tolerance_s is None:
            peaks_idxs_signal_1_in_2[idx] = min_idx
        else:
            min_diff = np.abs(signal_2_t_peaks - signal_1_t_peak)[min_idx]
            if min_diff <= tolerance_s:
                peaks_idxs_signal_1_in_2[idx] = float(min_idx)
            else:
                peaks_idxs_signal_1_in_2[idx] = np.nan
    return np.array(
        peaks_idxs_signal_1_in_2[~np.isnan(peaks_idxs_signal_1_in_2)]
    ).astype(int)


def neural_expiratory_time(
    env: ArrayLike,
    peak_idxs: ArrayLike,
    end_idxs: ArrayLike,
    threshold: float = 0.70,
) -> NDArray[np.int_]:
    """Find the neural expiratory time (Tne) of each breath.

    Find the neural expiratory time (Tne) of each breath by finding the moment
    at which the envelope drops below a certain percentage of the peak.

    Parameters
    ----------
    env : ArrayLike
        EMG envelope
    peak_idxs : ArrayLike
        indices of the peaks in the envelope
    start_idxs : ArrayLike
        indices of the start of each breath
    end_idxs : ArrayLike
        indices of the end of each breath
    threshold : float, optional, default=0.70
        threshold for the expiratory time (Default value = 0.70)

    Returns
    -------
    cross_idxs : NDArray[np.int_]
        indices of the expiratory times

    """
    peak_idxs = np.asarray(peak_idxs)
    end_idxs = np.asarray(end_idxs)
    env = np.asarray(env)
    cross_idxs = np.full(peak_idxs.shape, np.nan)
    for i, (peak_idx, end_idx) in enumerate(
        zip(peak_idxs, end_idxs, strict=True)
    ):
        _env = env[peak_idx:end_idx]
        _exp_threshold = threshold * env[peak_idx]
        cross_idx = np.where(np.diff(np.sign(_env - _exp_threshold)))[0]
        if len(cross_idx) > 0:
            cross_idx = cross_idx[0] + peak_idx + 1
        else:
            cross_idx = np.nan
        cross_idxs[i] = cross_idx
    if np.sum(np.isnan(cross_idxs)) > 0:
        warnings.warn(
            "Some expiratory times could not be determined. "
            "Check the threshold and the envelope signal."
        )
    return cross_idxs[~np.isnan(cross_idxs)].astype(int)
