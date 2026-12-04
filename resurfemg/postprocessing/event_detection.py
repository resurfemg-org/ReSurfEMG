"""Detect breaths, peaks and peak on- and offsets.

Copyright 2022 Netherlands eScience Center and University of Twente.
Licensed under the Apache License, version 2.0. See LICENSE for details.

Find occlusion manoeuvres in airway pressure, breaths in ventilator
and EMG signals, the on- and offsets of detected peaks, and related
breath timing.
"""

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
    """Find end-expiratory occlusion manoeuvres (Pocc) in airway pressure.

    An occlusion shows as a pressure dip below PEEP. Dips are detected
    as peaks of ``-p_vent`` in ``p_vent[start_idx:end_idx]`` that reach
    at least ``prominence`` below PEEP and have at least that
    prominence, where ``prominence = prominence_factor *
    |peep - min(p_vent)|``.

    Parameters
    ----------
    p_vent : ArrayLike
        Airway pressure, e.g. in cmH2O.
    fs : int
        Sampling rate in Hz.
    peep : float
        PEEP, in the units of ``p_vent``.
    start_idx : int, optional
        First sample to search. Default is 0.
    end_idx : int | None, optional
        Sample to stop the search at (exclusive). Default is None,
        which uses ``len(p_vent) - 1``.
    prominence_factor : float, optional
        Fraction of the largest dip below PEEP that a dip must reach.
        Default is 0.8.
    min_width_s : int | None, optional
        Minimum dip width in samples, despite the name. Default is
        None, which uses ``int(0.1 * fs)``.
    distance_s : int | None, optional
        Minimum distance between dips in samples, despite the name.
        Default is None, which uses ``int(0.5 * fs)``.

    Returns
    -------
    NDArray[np.int_]
        Indices of the dip minima, relative to ``start_idx``.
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
    """Find peak on- and offsets where the envelope crosses the baseline.

    For each peak, the onset is the last crossing of ``baseline`` by
    ``signal_env`` before the peak, and the offset is the crossing that
    follows it. When consecutive peaks overlap (an onset at or before
    the previous offset), the detection furthest from its peak is
    marked invalid.

    Parameters
    ----------
    signal_env : ArrayLike
        1-D signal envelope.
    baseline : ArrayLike
        Baseline of ``signal_env``, same length, e.g. a moving or
        slope-sum baseline.
    peak_idxs : ArrayLike
        Sample indices of the peaks, in ascending order.

    Returns
    -------
    peak_start_idxs : NDArray[np.int_]
        Onset index per peak; 0 if there is no crossing before the peak.
    peak_end_idxs : NDArray[np.int_]
        Offset index per peak; the last sample if there is none.
    valid_starts_bools : NDArray[np.bool_]
        True where the onset is valid.
    valid_ends_bools : NDArray[np.bool_]
        True where the offset is valid. An offset after the next peak
        is invalid.
    valid_peaks : NDArray[np.bool_]
        True where both onset and offset are valid.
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
    """Find peak on- and offsets by extrapolating the steepest slopes.

    For each peak, the onset is found from the nearest local maximum
    of the derivative before the peak (the steepest upslope within
    ``slope_window_s`` samples on each side), and the offset from the
    nearest local minimum after it. The tangent at each is extrapolated
    to zero amplitude. Detections are invalid if the onset is after the
    peak, or the offset is before the peak or after the next peak. If
    an onset overlaps the previous offset, the less steep of the two
    slopes is marked invalid.

    Parameters
    ----------
    signal_env : ArrayLike
        1-D signal envelope.
    fs : int
        Sampling rate in Hz.
    peak_idxs : ArrayLike
        Sample indices of the peaks, in ascending order.
    slope_window_s : int
        Half-width in samples, despite the name, of the window in which
        a slope must be the steepest to count as a local extremum.

    Returns
    -------
    peak_start_idxs : NDArray[np.int_]
        Onset index per peak; 0 if there is no upslope before the peak.
    peak_end_idxs : NDArray[np.int_]
        Offset index per peak; the last sample if there is no
        downslope after the peak.
    valid_starts_bools : NDArray[np.bool_]
        True where the onset is valid.
    valid_ends_bools : NDArray[np.bool_]
        True where the offset is valid.
    valid_peaks : NDArray[np.bool_]
        True where both onset and offset are valid.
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
    """Detect breaths in a ventilator signal in two passes.

    Both passes use :func:`scipy.signal.find_peaks` on
    ``signal[start_idx:end_idx]``. The first pass uses loose criteria
    to find candidate breaths; the second pass sets its height
    threshold from the candidates' amplitudes.

    Parameters
    ----------
    signal : ArrayLike
        Ventilator signal, e.g. pressure or volume.
    start_idx : int
        First sample of the search window.
    end_idx : int
        End of the search window (exclusive).
    width_s : int
        Minimum peak width in samples, despite the name.
    threshold : float | None, optional
        Minimum peak height in the first pass. Default is None, which
        uses 0.25 times the 90th percentile of the window.
    prominence : float | None, optional
        Minimum prominence in the first pass. Default is None, which
        uses 0.10 times the 90th percentile of the window.
    threshold_new : float | None, optional
        Minimum peak height in the second pass. Default is None, which
        uses 0.5 times the 90th percentile of the first-pass peak
        heights.
    prominence_new : float | None, optional
        Minimum prominence in the second pass. Default is None, which
        uses 0.5 times the 90th percentile of the window.

    Returns
    -------
    NDArray[np.int_]
        Indices of the breath peaks, relative to ``start_idx``.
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

    Peaks are found with :func:`scipy.signal.find_peaks` on ``emg_env``.
    The minimum prominence is ``prominence_factor`` times the sum of the 75th
    and 50th percentiles of the envelope above ``emg_baseline``.
    The baseline only affects the prominence; the height threshold applies to
    ``emg_env`` itself.

    Parameters
    ----------
    emg_env : ArrayLike
        1-D EMG envelope.
    emg_baseline : ArrayLike | None, optional
        Baseline of ``emg_env``, same length. Default is None, a zero baseline.
    threshold : float, optional
        Minimum peak height of ``emg_env``. Default is 0.
    prominence_factor : float, optional
        Scales the minimum prominence, see above. Default is 0.5.
    min_peak_width_s : int, optional
        Minimum peak width in samples, despite the name. Default is 1.

    Returns
    -------
    NDArray[np.int_]
        Sample indices of the breath peaks.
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
    """Match peaks in signal 1 to the nearest peaks in signal 2.

    For each signal-1 peak with a match, link the position of the
    nearest peak in ``signal_2_t_peaks``. Signal-1 peaks without a
    match within ``tolerance_s`` are left out, so the result can be
    shorter than ``signal_1_t_peaks``.

    Parameters
    ----------
    signal_1_t_peaks : ArrayLike
        Peak times in signal 1.
    signal_2_t_peaks : ArrayLike
        Peak times in signal 2, in the same units.
    tolerance_s : float | None, optional
        Maximum time difference for a match, in the units of the peak
        times. Default is None, no limit.

    Returns
    -------
    NDArray[np.int_]
        Indices of the matched peaks in ``signal_2_t_peaks``.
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

    Find the neural expiratory time (Tne) of each breath (the onset of
    expiration) by finding the moment at which the envelope drops below a
    certain percentage of the peak.

    Parameters
    ----------
    env : ArrayLike
        1-D EMG envelope.
    peak_idxs : ArrayLike
        Sample indices of the breath peaks.
    end_idxs : ArrayLike
        Sample index of the end of each breath, same length as
        ``peak_idxs``.
    threshold : float, optional
        Fraction of the peak value that marks the onset. Default is 0.7.

    Returns
    -------
    NDArray[np.int_]
        Sample index of the onset per breath. Breaths without a
        crossing before their end are left out.

    Warns
    -----
    UserWarning
        If the onset could not be found for some breaths.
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
