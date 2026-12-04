"""Plot the power spectrum of EMG signals.

Copyright 2022 Netherlands eScience Center and University of Twente.
Licensed under the Apache License, version 2.0. See LICENSE for details.

Each function computes a spectrum, plots it with Matplotlib, shows the
figure and returns the values.
"""

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.fft import fft, fftfreq
from scipy.signal import periodogram, welch


def show_power_spectrum(
    signal: ArrayLike,
    fs_emg: int,
    t_window_s: int,
    axis_spec: int = 1,
    signal_unit: str = "uV",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Plot the power spectrum of a signal from its Fourier transform.

    Computes the squared magnitude of the FFT, plots the frequencies
    from 0 to ``t_window_s`` Hz and calls :func:`matplotlib.pyplot.show`.
    The values are not scaled to a power spectral density, although the
    y-axis is labelled as one.

    Parameters
    ----------
    signal : ArrayLike
        1-D signal.
    fs_emg : int
        Sampling rate in Hz.
    t_window_s : int
        Highest frequency to plot, in Hz, despite the name.
    axis_spec : int, optional
        1 for a logarithmic y-axis, 0 for a linear one. Default is 1.
    signal_unit : str, optional
        Unit of ``signal``, used in the y-axis label. Default is
        ``"uV"``.

    Returns
    -------
    y_f : NDArray[np.float64]
        Squared FFT magnitude at all frequencies, not only the plotted
        ones.
    x_f : NDArray[np.float64]
        Frequencies in Hz, in :func:`scipy.fft.fftfreq` order (positive
        first, then negative).

    Raises
    ------
    ValueError
        If ``axis_spec`` is not 0 or 1.
    """
    signal = np.asarray(signal)
    n_samples = len(signal)
    # for our emgs sampling rate is usually 2048
    y_f = np.abs(np.asarray(fft(signal))) ** 2
    x_f = fftfreq(n_samples, 1 / fs_emg)

    idx = [i for i, v in enumerate(x_f) if 0 <= v <= t_window_s]
    psd_label = f"PSD [{signal_unit}**2/Hz]"

    if axis_spec == 1:
        plt.semilogy(x_f[idx], y_f[idx])
    elif axis_spec == 0:
        plt.plot(x_f[idx], y_f[idx])
    else:
        msg = (
            "Invalid axis_spec value. Please use 1 "
            "for logarithmic axis or 0 for linear axis."
        )
        raise ValueError(msg)

    plt.xlabel("Frequency [Hz]")
    plt.ylabel(psd_label)
    plt.title("Power Spectral Density")
    plt.show()

    return y_f, x_f


def show_psd_welch(
    signal: ArrayLike,
    fs_emg: int,
    t_window_s: int,
    axis_spec: int = 1,
    signal_unit: str = "uV",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Plot the power spectral density (PSD) estimated with Welch's method.

    The signal is split into Hann-windowed segments of ``t_window_s``
    samples with 50 % overlap (the :func:`scipy.signal.welch` default),
    and their periodograms are averaged. The PSD is plotted and
    :func:`matplotlib.pyplot.show` is called.

    Parameters
    ----------
    signal : ArrayLike
        1-D signal.
    fs_emg : int
        Sampling rate in Hz.
    t_window_s : int
        Segment length in samples, despite the name.
    axis_spec : int, optional
        1 for a logarithmic y-axis, 0 for a linear one. Default is 1.
    signal_unit : str, optional
        Unit of ``signal``, used in the y-axis label. Default is
        ``"uV"``.

    Returns
    -------
    f : NDArray[np.float64]
        Frequencies in Hz, from 0 to ``fs_emg / 2``.
    pxx_den : NDArray[np.float64]
        PSD in ``signal_unit**2 / Hz``.

    Raises
    ------
    ValueError
        If ``signal`` is not 1-D, or ``axis_spec`` is not 0 or 1.
    """
    signal = np.asarray(signal)
    if signal.ndim != 1:
        msg = "Sample array must be 1-dimensional"
        raise ValueError(msg)

    window = np.hanning(t_window_s)
    f, pxx_den = welch(signal, fs_emg, window=window, nperseg=t_window_s)  # pyright: ignore[reportArgumentType] # scipy doesn't implement type hints for this function, pylance infers only one possible type for the window argument.
    psd_label = f"PSD [{signal_unit}**2/Hz]"

    if axis_spec == 1:
        plt.semilogy(f, pxx_den)
    elif axis_spec == 0:
        plt.plot(f, pxx_den)
    else:
        msg = (
            "Invalid axis_spec value. Please use 1 "
            "for logarithmic axis or 0 for linear axis."
        )
        raise ValueError(msg)

    plt.xlabel("Frequency [Hz]")
    plt.ylabel(psd_label)
    plt.title("Power Spectral Density")
    plt.show()

    return f, pxx_den


def show_periodogram(
    signal: ArrayLike,
    fs_emg: int,
    axis_spec: int = 1,
    signal_unit: str = "uV",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Plot the periodogram of a signal.

    Computes the power spectral density with
    :func:`scipy.signal.periodogram` (a single segment, no window),
    plots it and calls :func:`matplotlib.pyplot.show`.

    Parameters
    ----------
    signal : ArrayLike
        1-D signal.
    fs_emg : int
        Sampling rate in Hz.
    axis_spec : int, optional
        1 for a logarithmic y-axis, 0 for a linear one. Default is 1.
    signal_unit : str, optional
        Unit of ``signal``, used in the y-axis label. Default is
        ``"uV"``.

    Returns
    -------
    f : NDArray[np.float64]
        Frequencies in Hz, from 0 to ``fs_emg / 2``.
    pxx_den : NDArray[np.float64]
        PSD in ``signal_unit**2 / Hz``.

    Raises
    ------
    ValueError
        If ``axis_spec`` is not 0 or 1.
    """
    f, Pxx_den = periodogram(signal, fs_emg)  # noqa: N806
    psd_label = f"PSD [{signal_unit}**2/Hz]"

    if axis_spec == 1:
        plt.semilogy(f, Pxx_den)
    elif axis_spec == 0:
        plt.plot(f, Pxx_den)
    else:
        msg = (
            "Invalid axis_spec value. Please use 1 for "
            "logarithmic axis or 0 for linear axis."
        )
        raise ValueError(msg)
    plt.xlabel("Frequency [Hz]")
    plt.ylabel(psd_label)
    plt.title("Periodogram")
    plt.show()

    return f, Pxx_den
