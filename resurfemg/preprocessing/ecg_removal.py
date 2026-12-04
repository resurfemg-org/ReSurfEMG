"""Remove ECG artifacts from EMG signals.

Copyright 2022 Netherlands eScience Center and University of Twente.
Licensed under the Apache License, version 2.0. See LICENSE for details.

Detect ECG peaks, then remove them by gating (replacing the samples
around each peak) or by stationary wavelet denoising.
"""

import numpy as np
import pandas as pd
import pywt
import scipy
from numpy.typing import ArrayLike, NDArray

import resurfemg.preprocessing.filtering as filt
from resurfemg.preprocessing import envelope as evl

# Gate fill method constants (avoid magic-number comparisons)
GATE_FILL_ZEROS = 0  # 0: filled with zeros
GATE_FILL_INTERP = 1  # 1: interpolation
GATE_FILL_PRIOR_MEAN = 2  # 2: prior-window mean
GATE_FILL_RMS = 3  # 3: RMS running average


def detect_ecg_peaks(
    ecg_raw: ArrayLike,
    fs: int,
    peak_fraction: float = 0.4,
    peak_width_s: int | None = None,
    peak_distance: int | None = None,
    bp_filter: bool = True,
) -> NDArray[np.intp]:
    """Detect ECG R-peaks in an ECG or EMG signal.

    The signal is optionally band-pass filtered (1 Hz to 500 Hz, or to
    95 % of the Nyquist frequency if lower), converted to an RMS
    envelope with a 5 ms window, and searched for peaks with
    :func:`scipy.signal.find_peaks`.

    Parameters
    ----------
    ecg_raw : ArrayLike
        1-D ECG, or EMG containing ECG artifacts.
    fs : int
        Sampling rate in Hz.
    peak_fraction : float, optional
        Minimum peak height, as a fraction of the range between the 1st
        and 99th percentile of the envelope. Default is 0.4.
    peak_width_s : int | None, optional
        Minimum peak width in samples, despite the name. Default is
        None, which uses ``fs // 1000`` (about 1 ms).
    peak_distance : int | None, optional
        Minimum distance between peaks in samples. Default is None,
        which uses ``fs // 3`` (about 0.33 s, i.e. at most 180 bpm).
    bp_filter : bool, optional
        If True, band-pass filter before detection. Default is True.

    Returns
    -------
    NDArray[np.intp]
        Sample indices of the detected peaks.
    """
    if peak_width_s is None:
        peak_width_s = fs // 1000

    if peak_distance is None:
        peak_distance = fs // 3

    ecg_raw = np.asarray(ecg_raw)
    if bp_filter:
        lp_cf = min([500, 0.95 * fs / 2])
        ecg_filt = filt.emg_bandpass_butter(
            ecg_raw, high_pass=1, low_pass=lp_cf, fs_emg=fs
        )
        ecg_rms = evl.full_rolling_rms(ecg_filt, fs // 200)
    else:
        ecg_rms = evl.full_rolling_rms(ecg_raw, fs // 200)
    max_ecg_rms = np.percentile(ecg_rms, 99)
    min_ecg_rms = np.percentile(ecg_rms, 1)
    peak_height = peak_fraction * (max_ecg_rms - min_ecg_rms)

    ecg_peak_idxs, _ = scipy.signal.find_peaks(
        ecg_rms, height=peak_height, width=peak_width_s, distance=peak_distance
    )

    return ecg_peak_idxs


def gating(  # noqa: C901, PLR0915
    emg_raw: ArrayLike,
    peak_idxs: ArrayLike,
    gate_width: int = 205,
    method: int = GATE_FILL_RMS,
) -> NDArray[np.float64]:
    """Remove ECG peaks from an EMG signal by gating.

    Replaces a window of ``gate_width`` samples around each peak in
    ``peak_idxs``. Odd widths are centred on the peak; even widths put
    the peak just left of centre. The gated samples are filled with
    one of these methods:

    - ``GATE_FILL_ZEROS`` (0): zeros.
    - ``GATE_FILL_INTERP`` (1): linear interpolation between the
      samples just before and after the gate.
    - ``GATE_FILL_PRIOR_MEAN`` (2): mean of a ``gate_width`` window
      ending at the gate, or starting after it if there is no room
      before the gate.
    - ``GATE_FILL_RMS`` (3, default): local average of the RMS
      envelope of the non-gated signal over about three gate widths,
      interpolated where no envelope value is available. Overlapping
      gates are merged. Filled samples are positive envelope values,
      not EMG-like, so that a later RMS envelope stays continuous
      across the gate.

    Parameters
    ----------
    emg_raw : ArrayLike
        1-D EMG signal.
    peak_idxs : ArrayLike
        Sample indices of the peaks to gate, in any order.
    gate_width : int, optional
        Gate width in samples. Default is 205 (0.1 s at 2048 Hz).
    method : int, optional
        Fill method, one of the ``GATE_FILL_*`` constants above.
        Default is ``GATE_FILL_RMS``.

    Returns
    -------
    NDArray[np.float64]
        Gated signal, same length as ``emg_raw``. The input is not modified.

    Raises
    ------
    ValueError
        If ``method`` is not a valid fill method.
    """

    def _masked_window_means(
        source: NDArray[np.float64],
        start_idxs: NDArray[np.intp],
        width: int,
    ) -> NDArray[np.float64]:
        """Windowed masked mean.

        Calculate means over [start, start + width) windows of `source`,
        ignoring both out-of-bounds positions and NaN values via a MaskedArray.
        Fully-empty windows return NaN.

        Parameters
        ----------
        source : NDArray[np.float64]
            1D array to average over.
        start_idxs : NDArray[np.intp]
            1D array of window start indices.
        width : int
            Window length.


        Returns
        -------
        per_window_mean : NDArray[np.float64]
            Per-window mean, NaN where the window is fully masked.

        """
        # Create a 2D array of indices for each window, shape (peaks, window)
        idx_mat = start_idxs[:, None] + np.arange(width)
        # Out-of-bounds mask
        oob = (idx_mat < 0) | (idx_mat >= source.shape[0])
        # Gather values, clip to bounds, and mask out-of-bounds and NaN values
        vals = source[np.clip(idx_mat, 0, source.shape[0] - 1)]
        # Mask out-of-bounds and NaN values, then compute mean
        masked = np.ma.array(vals, mask=oob | np.isnan(vals))
        # Return the mean of each window, with NaN for fully masked windows
        return masked.mean(axis=1).filled(np.nan)

    def _get_emg_raw_gated_rms(
        emg_raw_gated: NDArray[np.float64],
        gate_mask: NDArray[np.bool_],
        gate_width: int,
    ) -> NDArray[np.float64]:
        """Calculate the RMS of the gated EMG signal.

        Parameters
        ----------
        emg_raw_gated : NDArray[np.float64]
            The gated EMG signal.
        gate_mask : NDArray[np.bool_]
            A boolean mask indicating the locations of the gates.
        gate_width : int
            The width of the gates.

        Returns
        -------
        gated_rms : NDArray[np.float64]
            The RMS of the gated EMG signal.

        """
        emg_raw_gated_base = np.array(emg_raw_gated, copy=True)
        emg_raw_gated_base[gate_mask] = np.nan
        return evl.full_rolling_rms(emg_raw_gated_base, gate_width)

    def _find_corresponding_peak(
        peak_idxs: NDArray[np.intp],
        gate_idxs: NDArray[np.intp],
        gate_width: int,
        max_sample: int,
    ) -> NDArray[np.intp]:
        """Find the corresponding peak index for each gated sample index.

        Parameters
        ----------
        peak_idxs : NDArray[np.intp]
            Indices of the detected peaks.
        gate_idxs : NDArray[np.intp]
            Indices of the gated samples.
        gate_width : int
            The width of the gate.
        max_sample : int.
            The maximum sample index (length of the EMG signal).


        Returns
        -------
        matched_peak : NDArray[np.intp]
            Position in ``peak_idxs`` of the gate each gated sample belongs to.

        """
        start_idxs = np.clip(
            peak_idxs - gate_width // 2 + 1, 0, max_sample
        ).astype(int)
        matched_peak = np.searchsorted(start_idxs, gate_idxs, side="right") - 1
        return np.clip(matched_peak, 0, len(peak_idxs) - 1).astype(int)

    def _interp_missing_samples(
        emg_raw_gated: NDArray[np.float64],
        interp_mask: NDArray[np.bool_],
        sample_idxs: NDArray[np.intp],
    ) -> NDArray[np.float64]:
        """Interpolate missing samples in the gated EMG signal.

        Parameters
        ----------
        emg_raw_gated : NDArray[np.float64]
            The gated EMG signal.
        interp_mask : NDArray[np.bool_]
            A boolean mask indicating the locations of the samples to
            interpolate.
        sample_idxs : NDArray[np.intp]
            The indices of the samples in the EMG signal.

        Returns
        -------
        emg_raw_gated : NDArray[np.float64]
            The EMG signal with the missing samples interpolated.

        """
        interpolate_samples = sample_idxs[interp_mask]
        if interpolate_samples.size == 0:
            return emg_raw_gated

        x_samp = np.arange(emg_raw_gated.shape[0])
        other_mask = ~np.isin(x_samp, interpolate_samples)
        if not other_mask.any():  # no anchors left to interpolate from
            return emg_raw_gated

        emg_raw_gated[interpolate_samples] = np.interp(
            interpolate_samples, x_samp[other_mask], emg_raw_gated[other_mask]
        )
        return emg_raw_gated

    def _gate_fill_interpolation(
        fill_idxs: NDArray[np.intp],
        emg_raw_gated: NDArray[np.float64],
        gated_idxs: NDArray[np.intp],
        peak_idxs: NDArray[np.intp],
        gate_width: int,
    ) -> NDArray[np.float64]:
        """Fill gates using linear interpolation.

        Fill the gated EMG signal using linear interpolation between the values
        before and after the gate.

        Parameters
        ----------
        fill_idxs : NDArray[np.intp]
            Position in ``peak_idxs`` of the gate each gated sample belongs to.
        emg_raw_gated : NDArray[np.float64]
            The gated EMG signal.
        gated_idxs : NDArray[np.intp]
            Indices of the gated samples.
        peak_idxs : NDArray[np.intp]
            Indices of the detected peaks.
        gate_width : int
            The width of the gate.


        Returns
        -------
        emg_raw_gated : NDArray[np.float64]
            The filled EMG signal.

        """
        if gated_idxs.size == 0:
            return emg_raw_gated

        # Compute the indices of the samples just before and after each gate
        # window
        pre_idxs = -gate_width // 2 + peak_idxs
        post_idxs = gate_width // 2 + peak_idxs + 2
        # Check bounds
        pre_in = (pre_idxs >= 0) & (pre_idxs < emg_raw_gated.shape[0])
        post_in = (post_idxs >= 0) & (post_idxs < emg_raw_gated.shape[0])
        # If the indices are out of bounds, use 0.0 as the value
        pre_val = np.where(
            pre_in,
            emg_raw_gated[np.clip(pre_idxs, 0, emg_raw_gated.shape[0] - 1)],
            0.0,
        )
        post_val = np.where(
            post_in,
            emg_raw_gated[np.clip(post_idxs, 0, emg_raw_gated.shape[0] - 1)],
            0.0,
        )

        # Find the corresponding peak for each gated index
        peak_nrs = _find_corresponding_peak(
            peak_idxs, gated_idxs, gate_width, emg_raw_gated.shape[0]
        )
        # Calculate the fraction of the gate width for each gated index
        frac = (gated_idxs - peak_idxs[fill_idxs] + gate_width // 2) / float(
            gate_width
        )
        # Fill the gated EMG signal using linear interpolation
        emg_raw_gated[gated_idxs] = (1.0 - frac) * pre_val[
            peak_nrs
        ] + frac * post_val[peak_nrs]
        return emg_raw_gated

    def _gate_fill_prior_mean(
        emg_raw: NDArray[np.float64],
        emg_raw_gated: NDArray[np.float64],
        gated_idxs: NDArray[np.intp],
        peak_idxs: NDArray[np.intp],
        gate_width: int,
    ) -> NDArray[np.float64]:
        """Fill each gate with the mean of a window next to it.

        Uses the ``gate_width`` window before the gate, or the one
        after it if the window before would start before sample 0.

        Parameters
        ----------
        emg_raw : NDArray[np.float64]
            The original EMG signal.
        emg_raw_gated : NDArray[np.float64]
            The gated EMG signal.
        gated_idxs : NDArray[np.intp]
            Indices of the gated samples.
        peak_idxs : NDArray[np.intp]
            Indices of the detected peaks.
        gate_width : int
            The width of the gate.


        Returns
        -------
        emg_raw_gated : NDArray[np.float64]
            The filled EMG signal.

        """
        prior_start_idxs = peak_idxs - (gate_width // 2) * 3
        oob = prior_start_idxs < 0
        prior_means = _masked_window_means(
            emg_raw, prior_start_idxs, gate_width
        )
        post_means = _masked_window_means(
            emg_raw, peak_idxs + gate_width // 2, gate_width
        )

        fill_means = np.where(oob, post_means, prior_means)
        # Find the corresponding peak for each gated index
        peak_nrs = _find_corresponding_peak(
            peak_idxs, gated_idxs, gate_width, emg_raw_gated.shape[0]
        )
        emg_raw_gated[gated_idxs] = fill_means[peak_nrs]
        return emg_raw_gated

    def _gate_fill_rms(
        emg_raw_gated: NDArray[np.float64],
        gate_mask: NDArray[np.bool_],
        gated_idxs: NDArray[np.intp],
        gate_width: int,
    ) -> NDArray[np.float64]:
        """Fill the gates with the smoothed RMS of the surrounding signal.

        Gated samples without an RMS value are linearly interpolated.

        Parameters
        ----------
        emg_raw_gated : NDArray[np.float64]
            The gated EMG signal.
        gate_mask : NDArray[np.bool_]
            A boolean mask of the gate locations.
        gated_idxs : NDArray[np.intp]
            Indices of the gated samples.
        gate_width : int
            The width of the gate.


        Returns
        -------
        NDArray[np.float64]
            The filled EMG signal.

        """
        emg_raw_gated_rms = _get_emg_raw_gated_rms(
            emg_raw_gated, gate_mask, gate_width
        )

        w = max(1, 2 * int(1.5 * gate_width) + 1)
        closed = "neither" if gate_width % 2 == 0 else "left"
        local_rms = (
            pd.Series(emg_raw_gated_rms)
            .rolling(window=w, min_periods=1, center=True, closed=closed)
            .mean()
            .values
        )

        fill_vals = np.asarray(local_rms[gated_idxs])
        interp_mask = np.isnan(fill_vals)
        emg_raw_gated[gated_idxs[~interp_mask]] = fill_vals[~interp_mask]

        return _interp_missing_samples(
            emg_raw_gated,
            interp_mask,
            gated_idxs,
        )

    def _compute_gated_indices(
        peak_idxs: NDArray[np.intp],
        gate_width: int,
        max_sample: int,
    ) -> NDArray[np.intp]:
        """Compute the indices of the gated samples.

        Parameters
        ----------
        peak_idxs : NDArray[np.intp]
            The indices of the ECG peaks to gate.
        gate_width : int
            The width of the gates.
        max_sample : int
            The maximum sample index (length of the EMG signal).


        Returns
        -------
        NDArray[np.intp]
            The indices of the gated samples, indices outside the signal
            are dropped.
        """
        gated_idxs = (
            peak_idxs[:, None]
            + np.arange(-gate_width // 2, gate_width // 2)
            + 1
        ).ravel()

        return gated_idxs[
            (gated_idxs >= 0) & (gated_idxs < max_sample)
        ].astype(int)

    def _compute_gate_mask(
        peak_idxs: NDArray[np.intp],
        gate_width: int,
        max_sample: int,
    ) -> tuple[NDArray[np.bool_], NDArray[np.intp]]:
        """
        Compute a boolean mask for the gated samples.

        Odd gate widths are centered on the peak, while even gate widths have
        the peak at the left of center.

        Overlapping windows are merged using a difference-array and cumulative
        sum approach.

        Parameters
        ----------
        peak_idxs : NDArray[np.intp]
            The indices of the ECG peaks to gate.
        gate_width : int
            The width of the gates.
        max_sample : int
            The maximum sample index (length of the EMG signal).


        Returns
        -------
        gate_mask : NDArray[np.bool_]
            A boolean mask indicating the locations of the gated samples.
        gated_idxs : NDArray[np.intp]
            The indices of the gated samples.

        """
        k_start = np.clip(
            -gate_width // 2 + peak_idxs + 1,
            0,
            max_sample - 1,
        ).astype(int)

        k_end = np.clip(
            gate_width // 2 + peak_idxs + 1,
            0,
            max_sample - 1,
        ).astype(int)

        delta = np.bincount(k_start, minlength=max_sample) - np.bincount(
            k_end, minlength=max_sample
        )

        gate_mask = np.cumsum(delta)[:max_sample] > 0
        gated_idxs = np.nonzero(gate_mask)[0]

        return gate_mask, gated_idxs

    def _compute_gate_peak_mapping(
        peak_idxs: NDArray[np.intp],
        gated_idxs: NDArray[np.intp],
        gate_width: int,
        max_sample: int,
    ) -> NDArray[np.intp]:
        """Map each gated sample to its corresponding peak index.

        Parameters
        ----------
        peak_idxs : NDArray[np.intp]
            The indices of the ECG peaks to gate.
        gated_idxs : NDArray[np.intp]
            The indices of the gated samples.
        gate_width : int
            The width of the gates.
        max_sample : int
            The maximum sample index (length of the EMG signal).

        Returns
        -------
        mapped_peak_idxs : NDArray[np.intp]
            Position in ``peak_idxs`` of the gate each gated sample belongs to.


        """
        # Compute the start of each gate window, ensuring they are within
        # bounds
        gate_starts = np.clip(
            -gate_width // 2 + peak_idxs + 1,
            0,
            max_sample,
        ).astype(int)

        # For each gated index, find the index of the last gate start that is
        # less than or equal to it. This gives the corresponding peak index.
        return np.clip(
            np.searchsorted(gate_starts, gated_idxs, side="right") - 1,
            0,
            len(peak_idxs) - 1,
        )

    # Main gating function
    peak_idxs = np.sort(np.asarray(peak_idxs))
    emg_raw_gated = np.array(emg_raw, dtype=float, copy=True)

    # These methods operate on individual peak-centered gate windows.
    if method in (GATE_FILL_ZEROS, GATE_FILL_INTERP, GATE_FILL_PRIOR_MEAN):
        # Determine the indices of the gated samples for methods 0, 1, and 2.
        gated_idxs = _compute_gated_indices(
            peak_idxs, gate_width, emg_raw_gated.shape[0]
        )

        # Method 0: Fill with zeros
        if method == GATE_FILL_ZEROS:
            emg_raw_gated[gated_idxs] = 0
            return emg_raw_gated

        # Methods 1 and 2: Compute mask via scatter grid, remaining linkage
        # between sample and the corresponding peak_nr. As a result, pre- and
        # post-gate values can be determined in a vectorized manner.
        fill_idxs = _compute_gate_peak_mapping(
            peak_idxs, gated_idxs, gate_width, emg_raw_gated.shape[0]
        )

        # Method 1: Fill with interpolation pre- and post gate sample
        if method == GATE_FILL_INTERP:  # 1
            return _gate_fill_interpolation(
                fill_idxs=fill_idxs,
                emg_raw_gated=emg_raw_gated,
                gated_idxs=gated_idxs,
                peak_idxs=peak_idxs,
                gate_width=gate_width,
            )

        # Method 2: Fill with window length mean over prior section
        # ..._____|_______|_______|XXXXXXX|XXXXXXX|_____...
        #         ^               ^- gate start   ^- gate end
        #         - peak - half_gate_width * 3 (replacer)  # noqa: ERA001
        if method == GATE_FILL_PRIOR_MEAN:  # 2
            return _gate_fill_prior_mean(
                emg_raw=np.asarray(emg_raw),
                emg_raw_gated=emg_raw_gated,
                gated_idxs=gated_idxs,
                peak_idxs=peak_idxs,
                gate_width=gate_width,
            )

    # Method 3: Fill with moving average over RMS
    # RMS reconstruction operates on merged gate regions because overlapping
    # gates must be treated as a single continuous interval.
    if method == GATE_FILL_RMS:
        # Build mask for all samples within gate windows around detected peaks.
        gate_mask, gated_idxs = _compute_gate_mask(
            peak_idxs, gate_width, emg_raw_gated.shape[0]
        )

        return _gate_fill_rms(
            emg_raw_gated,
            gate_mask,
            gated_idxs,
            gate_width,
        )

    msg = f"Invalid method {method}."
    raise ValueError(msg)


def wavelet_denoising(
    emg_raw: ArrayLike,
    ecg_peak_idxs: ArrayLike,
    fs: int,
    hard_thresholding: bool = True,
    n: int = 4,
    wavelet_type: str = "db2",
    fixed_threshold: float = 4.5,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
]:
    """Remove ECG from an EMG signal with stationary wavelet denoising.

    Python port of the MATLAB implementation by Jan Graßhoff (see
    Notes).

    The zero-padded signal is decomposed with the stationary
    wavelet transform (SWT). In each detail level, coefficients below
    ``fixed_threshold`` times the local noise level are set to zero
    (hard) or shrunk towards zero (soft), keeping the large ECG
    coefficients. The noise level is estimated per sample as the
    rolling median absolute coefficient over 15 s, divided by 0.6745,
    excluding a 0.1 s gate around each ECG peak. The thresholded
    decomposition, including the unthresholded approximation, is
    reconstructed as an ECG estimate and subtracted from ``emg_raw``.

    ``emg_raw`` should already be free of baseline wander, powerline
    interference and aliasing. Recordings must be at least 7.5 s long.

    Parameters
    ----------
    emg_raw : ArrayLike
        1-D EMG signal.
    ecg_peak_idxs : ArrayLike
        Sample indices of the ECG R-peaks, e.g. from
        :func:`detect_ecg_peaks`.
    fs : int
        Sampling rate in Hz.
    hard_thresholding : bool, optional
        True for hard thresholding, False for soft. Default is True.
    n : int, optional
        Number of decomposition levels. Default is 4.
    wavelet_type : str, optional
        Wavelet name accepted by :func:`pywt.swt`. Default is ``"db2"``.
    fixed_threshold : float, optional
        Threshold as a multiple of the estimated noise standard
        deviation. Default is 4.5.

    Returns
    -------
    emg_clean : NDArray[np.float64]
        EMG with the ECG estimate subtracted, same length as
        ``emg_raw``.
    wav_dec : NDArray[np.float64]
        SWT coefficients of the zero-padded ``emg_raw``, shape
        ``(n + 1, n_padded)``: detail levels ``n`` down to 1, then the
        level-1 approximation.
    thresholds : NDArray[np.float64]
        Threshold per level and sample, shape ``(n + 1, len(emg_raw))``,
        in the same row order as ``wav_dec``. The last row is zero.
    gate_bool_array : NDArray[np.bool_]
        True for samples within the 0.1 s gates around ECG peaks.

    Notes
    -----
    Copyright 2019 Institute for Electrical Engineering in Medicine,
    University of Luebeck
    Jan Graßhoff

    Permission is hereby granted, free of charge, to any person obtaining a
    copy of this software and associated documentation files (the "Software"),
    to deal in the Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, sublicense,
    and/or sell copies of the Software, and to permit persons to whom the
    Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included
    in all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
    OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
    FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
    DEALINGS IN THE SOFTWARE.
    """

    def estimate_noise(
        signal: NDArray[np.float64], window_length: int
    ) -> NDArray[np.float64]:
        """Estimate noise level.

        Parameters
        ----------
        signal : NDArray[np.float64]
            wavelet-decomposed signal
        window_length : int
            window length for noise estimation

        Returns
        -------
        std_estimated: NDArray[np.float64]
            estimated noise level

        """
        nb_level = signal.shape[0]
        std_estimated = np.zeros(signal.shape)

        for k in range(nb_level):
            # Estimate std from MAD: std ~ MAD/0.6745
            std_estimated[k, :] = (
                pd.Series(np.abs(signal[k, :]))
                .rolling(window=window_length, min_periods=1, center=True)
                .median()
                .to_numpy(dtype=np.float64)
                / 0.6745
            )

            # Correct on- and offset effects
            std_estimated[k, : window_length // 2] = std_estimated[
                k, window_length // 2
            ]
            std_estimated[k, -window_length // 2 :] = std_estimated[
                k, -window_length // 2
            ]
        return std_estimated

    def get_gate_windows(
        rpeak_bool_vec: NDArray[np.bool_], window_length: int
    ) -> NDArray[np.bool_]:
        """Generate gate windows for the peaks.

        Parameters
        ----------
        rpeak_bool_vec : NDArray[np.bool_]
            1-D boolean array, True at R-peak locations.
        window_length : int
            number of samples to gate around peaks

        Returns
        -------
        gate_windows: NDArray[np.bool_]
            1D boolean array, where gated samples == 1

        """
        window_length = int(np.floor(window_length / 2) * 2)
        rpeak_idxs = np.where(rpeak_bool_vec == 1)[0]

        gate_windows = np.zeros_like(rpeak_bool_vec)
        for _, rpeak_idx in enumerate(rpeak_idxs):
            gate_windows[
                max(rpeak_idx - window_length // 2, 0) : min(
                    rpeak_idx + window_length // 2, len(rpeak_bool_vec)
                )
            ] = 1

        return gate_windows

    def threshold_wavelets(
        data: NDArray[np.float64],
        hard_thresholding: bool,
        threshold: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Apply thresholding to data based on 'soft' or 'hard' option.

        Parameters
        ----------
        data : NDArray[np.float64]
            input data
        hard_thresholding : bool, default=True
            True: hard (default), False: soft
        threshold : NDArray[np.float64]
            Threshold per sample.

        Returns
        -------
        data: NDArray[np.float64]
            data: thresholded data

        """
        if hard_thresholding is True:
            # Hard thresholding
            data[np.abs(data) < threshold] = 0
        elif hard_thresholding is False:
            # Soft thresholding
            data = np.sign(data) * np.maximum(np.abs(data) - threshold, 0)
        return data

    ecg_peak_idxs = np.asarray(ecg_peak_idxs, dtype=int)
    emg_raw = np.asarray(emg_raw, dtype=float)
    # Calculate gate windows
    r_peak_bool = np.zeros(emg_raw.shape, dtype=np.bool_)
    r_peak_bool[ecg_peak_idxs] = 1
    gate_bool_array = get_gate_windows(r_peak_bool, fs // 10)

    # Signal Extension by zero padding
    pow_2_n = 2**n
    n_samp = len(emg_raw)
    n_samp_extended = int(np.ceil(n_samp / pow_2_n) * pow_2_n)
    zero_padding = np.zeros(n_samp_extended - n_samp).astype(np.bool_)
    emg_raw_zero_padded = np.concatenate((emg_raw, zero_padding))
    gate_bool_array = np.concatenate(
        (gate_bool_array, zero_padding), dtype=np.bool_
    )

    # Wavelet decomposition of emg_raw using Stationary Wavelet Transform (SWT)
    wav_dec = pywt.swt(emg_raw_zero_padded, wavelet_type, level=n)
    wav_dec_unpacked = np.array(
        [[subband[0], subband[1]] for subband in wav_dec]
    )
    swc = np.vstack((wav_dec_unpacked[:, 1, :], wav_dec_unpacked[n - 1, 0, :]))

    # Gate out R-peaks in wavelet subbands
    wav_dec_gated = np.array(swc)
    wav_dec_gated[:, gate_bool_array == 1] = np.nan

    # Custom threshold coefficients
    window_length = 15 * fs
    s = estimate_noise(wav_dec_gated[:-1], window_length)

    thresholds = np.zeros_like(swc)
    wxd = np.array(wav_dec_unpacked)

    for k in range(n):
        threshold = fixed_threshold * s[k, :]
        thresholds[k, :] = threshold
        wxd[k, 1, :] = threshold_wavelets(
            wav_dec_unpacked[k, 1, :], hard_thresholding, threshold
        )

    # # Wavelet reconstruction
    ecg_reconstructd = np.asarray(
        pywt.iswt([tuple(subband) for subband in wxd], wavelet_type),
        dtype=np.float64,
    )

    # Return results
    wav_dec = np.array(swc)
    ecg_reconstructd = ecg_reconstructd[:n_samp]
    thresholds = thresholds[:, :n_samp]
    gate_bool_array = gate_bool_array[:n_samp]
    emg_clean = emg_raw - ecg_reconstructd

    return emg_clean, wav_dec, thresholds, gate_bool_array
