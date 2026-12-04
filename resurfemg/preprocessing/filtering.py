"""Filter EMG signals.

Copyright 2022 Netherlands eScience Center and University of Twente.
Licensed under the Apache License, version 2.0. See LICENSE for details.

Zero-phase Butterworth band-, low- and high-pass filters and a notch
filter, plus a helper to quantify the power removed by processing.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import signal


def emg_bandpass_butter(
    emg_raw: ArrayLike,
    high_pass: float,
    low_pass: float,
    fs_emg: int,
    order: int = 3,
) -> NDArray[np.float64]:
    """Band-pass filter an EMG signal with a zero-phase Butterworth filter.

    The filter is applied forward and backward
    (:func:`scipy.signal.sosfiltfilt`), so it adds no phase shift,
    doubles the roll-off, and attenuates by about -6 dB at each cut-off
    instead of -3 dB. Filtering is along the last axis, so a
    ``(n_channels, n_samples)`` array is filtered per channel.

    Parameters
    ----------
    emg_raw : ArrayLike
        EMG signal, 1-D or ``(n_channels, n_samples)``.
    high_pass : float
        Lower cut-off frequency in Hz; frequencies below it are removed.
    low_pass : float
        Upper cut-off frequency in Hz; frequencies above it are removed.
    fs_emg : int
        Sampling rate in Hz.
    order : int, optional
        Order of the Butterworth filter design. Default is 3.

    Returns
    -------
    NDArray[np.float64]
        Filtered signal, same shape as ``emg_raw``.
    """
    sos = signal.butter(
        order,
        [high_pass, low_pass],
        "bandpass",
        fs=fs_emg,
        output="sos",
    )
    # sos (output parameter)is second order section  -> "stabilizes" ?
    return signal.sosfiltfilt(sos, emg_raw)


def emg_lowpass_butter(
    emg_raw: np.ndarray,
    low_pass: float,
    fs_emg: int,
    order: int = 3,
) -> np.ndarray:
    """Low-pass filter an EMG signal with a zero-phase Butterworth filter.

    The filter is applied forward and backward
    (:func:`scipy.signal.sosfiltfilt`), so it adds no phase shift,
    doubles the roll-off, and attenuates by about -6 dB at the cut-off
    instead of -3 dB. Filtering is along the last axis.

    Parameters
    ----------
    emg_raw : ArrayLike
        EMG signal, 1-D or ``(n_channels, n_samples)``.
    low_pass : float
        Cut-off frequency in Hz; frequencies above it are removed.
    fs_emg : int
        Sampling rate in Hz.
    order : int, optional
        Order of the Butterworth filter design. Default is 3.

    Returns
    -------
    NDArray[np.float64]
        Filtered signal, same shape as ``emg_raw``.
    """
    sos = signal.butter(
        order,
        low_pass,
        "lowpass",
        fs=fs_emg,
        output="sos",
    )
    return signal.sosfiltfilt(sos, emg_raw)


def emg_highpass_butter(
    emg_raw: np.ndarray,
    high_pass: float,
    fs_emg: int,
    order: int = 3,
) -> np.ndarray:
    """High-pass filter an EMG signal with a zero-phase Butterworth filter.

    The filter is applied forward and backward
    (:func:`scipy.signal.sosfiltfilt`), so it adds no phase shift,
    doubles the roll-off, and attenuates by about -6 dB at the cut-off
    instead of -3 dB. Filtering is along the last axis.

    Parameters
    ----------
    emg_raw : ArrayLike
        EMG signal, 1-D or ``(n_channels, n_samples)``.
    high_pass : float
        Cut-off frequency in Hz; frequencies below it are removed.
    fs_emg : int
        Sampling rate in Hz.
    order : int, optional
        Order of the Butterworth filter design. Default is 3.

    Returns
    -------
    NDArray[np.float64]
        Filtered signal, same shape as ``emg_raw``.
    """
    sos = signal.butter(
        order,
        high_pass,
        "highpass",
        fs=fs_emg,
        output="sos",
    )
    return signal.sosfiltfilt(sos, emg_raw)


def notch_filter(
    emg_raw: np.ndarray, f_notch: float, fs_emg: int, q: float
) -> np.ndarray:
    """Remove a narrow frequency band with a zero-phase notch filter.

    Designs a second-order IIR notch with :func:`scipy.signal.iirnotch`
    and applies it forward and backward (:func:`scipy.signal.filtfilt`),
    so it adds no phase shift. Filtering is along the last axis.

    Parameters
    ----------
    emg_raw : ArrayLike
        EMG signal, 1-D or ``(n_channels, n_samples)``.
    f_notch : float
        Centre frequency to remove, in Hz, e.g. 50 for mains
        interference.
    fs_emg : int
        Sampling rate in Hz.
    q : float
        Quality factor, ``f_notch / bandwidth`` of the -3 dB stop band.
        Higher values give a narrower notch.

    Returns
    -------
    NDArray[np.float64]
        Filtered signal, same shape as ``emg_raw``.
    """
    b_notch, a_notch = signal.iirnotch(f_notch, q, fs_emg)

    return signal.filtfilt(b_notch, a_notch, emg_raw)


def compute_power_loss(
    signal_original: np.ndarray,
    fs_original: int,
    signal_processed: np.ndarray,
    fs_processed: int,
    n_segment: int | None = None,
    percent_overlap: float = 25,
) -> float:
    """Compute the percentage of signal power removed by processing.

    Estimates the power spectral density of both signals with Welch's
    method and compares their total power:
    ``100 * (1 - P_processed / P_original)``. A positive value means
    power was lost.

    Parameters
    ----------
    signal_original : ArrayLike
        Signal before processing.
    fs_original : int
        Sampling rate of ``signal_original`` in Hz.
    signal_processed : ArrayLike
        Signal after processing.
    fs_processed : int
        Sampling rate of ``signal_processed`` in Hz.
    n_segment : int | None, optional
        Welch segment length in samples. Default is None, which uses
        ``fs_original // 2`` (0.5 s).
    percent_overlap : float, optional
        Overlap between Welch segments, in percent. Default is 25.

    Returns
    -------
    float
        Power loss in percent.
    """
    if n_segment is None:
        n_segment = fs_original // 2

    # TODO: bug fix
    # the overlap is computed from fs_original rather than n_segment
    noverlap = int(percent_overlap / 100 * fs_original)

    # TODO: bug fix
    # Signal.welch returns (freqs, psd), and the code sums the whole tuple,
    # so the frequency axis dominates.

    # power spectrum density of the original and
    # processed signals using Welch method
    pxx_den_orig = signal.welch(  # as per Lu et al. 2009
        signal_original,
        fs_original,
        nperseg=n_segment,
        noverlap=noverlap,
    )
    pxx_den_processed = signal.welch(
        signal_processed,
        fs_processed,
        nperseg=n_segment,
        noverlap=noverlap,
    )
    # TODO: bug fix
    # with different sampling rates the two PSD sums aren't comparable,
    # because the bin widths differ.
    # TODO: bug fix
    # the ratio is inverted, so a real power loss would come out negative.
    # compute the percentage of power loss
    return 100 * (1 - (np.sum(pxx_den_orig) / np.sum(pxx_den_processed)))
