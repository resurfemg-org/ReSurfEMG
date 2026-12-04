"""Process pneumatic (ventilator flow and volume) signals.

Copyright 2022 Netherlands eScience Center and University of Twente.
Licensed under the Apache License, version 2.0. See LICENSE for details.

Detect inspiratory flow onsets and compute baseline-corrected volume
from flow.
"""

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import medfilt


def zero_cros_flow(
    flow: ArrayLike, flow_threshold: float = 0.3
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Find the onsets of inspiratory flow in the flow signal.

    Function to find the onset of inspiratory,i.e., positive, flow in the
    flow signal. Flow onsets are defined as the points where the flow signal
    crosses the zero line to become positive and the flow signal reaches
    above the flow_threshold during the breath.

    Parameters
    ----------
    flow : ArrayLike
        1-D flow signal, positive during inspiration (e.g. L/s).
    flow_threshold : float, optional
        Minimum peak flow of a breath, in the units of ``flow``.
        Default is 0.3.

    Returns
    -------
    zc_idxs : NDArray[np.int64]
        Sample indices of the inspiratory onsets.
    zc_candi : NDArray[np.int64]
        Sample indices of all sign changes of ``flow``, in either
        direction (first sample after each change).
    """
    flow = np.asarray(flow)
    zc_candi = np.argwhere(np.diff(np.sign(flow))).flatten() + 1
    mask_positive = np.zeros_like(zc_candi, dtype=bool)
    for i, (_zc, _zc_next) in enumerate(
        zip(zc_candi[:-1], zc_candi[1:], strict=True)  # noqa: RUF007
    ):
        # Check if the maximum flow in the range is above the threshold and if
        # the flow signal is positive at the next sample.
        _flow_seg = flow[_zc:_zc_next]
        if np.max(_flow_seg) > flow_threshold and flow[_zc + 1] > 0:
            mask_positive[i] = True

    zc_idxs = zc_candi[mask_positive]
    return zc_idxs, zc_candi


def volume_computation(
    t: ArrayLike,
    flow: ArrayLike,
    fs: float,
    zc_idxs: ArrayLike,
    method: Literal["Last point", "Last points", "Mask"],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.int64],
]:
    """Compute the volume signal from the flow signal.

    The volume signal is computed by integrating the flow signal, and
    then baseline corrected using the end-expiratory samples. The end-
    expiratory samples are selected around the zero crossings of the flow
    signal.

    End-expiratory samples are chosen with ``method``:
    - ``"Last point"``: the samples at ``zc_idxs``; the baseline
      values are median-filtered over 3 consecutive breaths.
    - ``"Last points"``: the samples in the 0.1 s before each index in
      ``zc_idxs``; median-filtered over about 0.1 s worth of samples.
    - ``"Mask"``: all samples where flow is between -0.01 and 0 and the
      uncorrected volume is below 0.1, in the units of ``flow`` and
      volume (e.g. L/s and L); median-filtered over 5 samples.
      ``zc_idxs`` is not used.

    Parameters
    ----------
    t : ArrayLike
        Time axis, same length as ``flow``.
    flow : ArrayLike
        1-D flow signal, positive during inspiration (e.g. L/s).
    fs : float
        Sampling rate in Hz.
    zc_idxs : ArrayLike
        Inspiratory onsets, e.g. from :func:`zero_cros_flow`; these
        mark the ends of the preceding expirations.
    method : str
        End-expiratory sample selection: ``"Last point"``,
        ``"Last points"`` or ``"Mask"`` (case-sensitive).

    Returns
    -------
    volume : NDArray[np.float64]
        Baseline-corrected volume, same length as ``t``.
    vol_baseline : NDArray[np.float64]
        Baseline that was subtracted, same length as ``t``.
    volume_raw : NDArray[np.float64]
        Uncorrected volume, starting at 0, same length as ``t``.
    end_exp_idxs : NDArray[np.int64]
        Sample indices used to estimate the baseline.

    Raises
    ------
    ValueError
        If no end-expiratory samples are found, including when
        ``method`` is not one of the options above.
    """
    t = np.asarray(t)
    zc_idxs = np.asarray(zc_idxs)
    flow = np.asarray(flow)
    volume_raw = np.cumsum(flow) / fs
    volume_raw = np.insert(volume_raw, 0, 0)[: len(t)]
    end_exp_idxs = np.array([], dtype=int)
    vol_zc = np.array([], dtype=float)
    match method:
        case "Last point":
            end_exp_idxs = np.array((zc_idxs), dtype=int)
            vol_zc = medfilt(volume_raw[end_exp_idxs], kernel_size=3)

        case "Last points":
            end_exp_idxs = []
            zc_start_idxs = np.clip(
                zc_idxs - int(0.1 * fs) - 1, 0, len(flow)
            ).astype(int)
            zc_end_idxs = zc_idxs
            delta = np.zeros(volume_raw.shape, dtype=np.int64)
            np.add.at(delta, zc_start_idxs, 1)  # Increment + 1 at start idxs
            np.add.at(delta, zc_end_idxs, -1)  # Decrement - 1 at end idxs
            end_exp_idxs = np.where(np.cumsum(delta) > 0)[0]

            vol_zc = medfilt(
                volume_raw[end_exp_idxs], kernel_size=int(0.1 * fs) - 1
            )
        case "Mask":
            # Select the samples where the flow signal is below 0.01 L/s and
            # the raw volume signal is below 0.1 L.
            end_exp_mask = (flow < 0) & (flow > -0.01) & (volume_raw < 0.1)  # noqa: PLR2004
            end_exp_idxs = np.argwhere(end_exp_mask).flatten()
            vol_zc = medfilt(volume_raw[end_exp_idxs], kernel_size=5)

    vol_baseline = np.interp(t, t[end_exp_idxs], vol_zc)
    volume = volume_raw - vol_baseline

    return volume, vol_baseline, volume_raw, end_exp_idxs
