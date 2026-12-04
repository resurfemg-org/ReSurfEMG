"""Generate synthetic respiratory EMG and ventilator signals.

Copyright 2022 Netherlands eScience Center and University of Twente.
Licensed under the Apache License, version 2.0. See LICENSE for details.

Building blocks for simulated data: an on/off breathing pattern, muscle
activation dynamics, surface EMG with drift and noise, and ventilator
pressure, flow and volume under pressure support with occlusion
manoeuvres.
"""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import signal

from resurfemg.preprocessing import filtering as filt


def respiratory_pattern_generator(
    t_end: float = 7 * 60,
    fs: int = 2048,
    rr: float = 22,
    ie_ratio: float = 1 / 2,
    t_p_occs: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Simulate an on/off respiratory muscle activation pattern.

    Returns a square wave that is 1 during inspiration and 0 during
    expiration, for use as input to :func:`simulate_muscle_dynamics`.
    Each occlusion time is rounded down to the start of a respiratory
    cycle, and one full cycle is inserted there, starting with
    inspiration.

    Parameters
    ----------
    t_end : float, optional
        Duration in seconds. Default is 420 (7 min).
    fs : int, optional
        Sampling rate in Hz. Default is 2048.
    rr : float, optional
        Respiratory rate in breaths per minute. Default is 22.
    ie_ratio : float, optional
        Ratio of inspiratory to expiratory time. Default is 1/2, i.e.
        inspiration takes one third of each cycle.
    t_p_occs : ArrayLike | None, optional
        Time, or sequence of times, of occlusion manoeuvres in seconds.
        Each must be at least one respiratory cycle before ``t_end``.
        Default is None, no occlusions.

    Returns
    -------
    NDArray[np.float64]
        Pattern of 0s and 1s with ``int(t_end * fs)`` samples.
    """
    ie_fraction = ie_ratio / (ie_ratio + 1)
    if t_p_occs is None:
        t_occs = np.array([])
    else:
        t_occs = np.floor(np.array(t_p_occs) * rr / 60) * 60 / rr

    for _, t_occ in enumerate(t_occs):
        if t_end < (t_occ + 60 / rr):
            print(
                "t="
                + str(t_occ)
                + ":t_occ"
                + "should be at least a full respiratory cycle from t_end."
            )
    # time axis
    t_emg = np.array([i / fs for i in range(int(t_end * fs))])

    # reference signal pattern generator
    respiratory_pattern = (
        np.asarray(
            signal.square(t_emg * rr / 60 * 2 * np.pi + 0.5, ie_fraction) + 1
        )
        / 2
    )
    for _, t_occ in enumerate(t_occs):
        i_occ = int(t_occ * fs)
        blocker = np.arange(int(fs * 60 / rr) + 1) / fs * rr / 60 * 2 * np.pi
        squared_wave = (signal.square(blocker, ie_fraction) + 1) / 2
        respiratory_pattern[i_occ : i_occ + int(fs * 60 / rr) + 1] = (
            squared_wave
        )
    return respiratory_pattern


def simulate_muscle_dynamics(
    block_pattern: ArrayLike,
    fs: int = 2048,
    tau_mus_up: float = 0.3,
    tau_mus_down: float = 0.3,
) -> NDArray[np.float64]:
    """Simulate respiratory muscle activation from an on/off pattern.

    Smooths ``block_pattern`` with a first-order lag that has separate
    time constants for rising (contraction) and falling (relaxation)
    activation. The output starts at 0 and lags the input by one
    sample.

    Parameters
    ----------
    block_pattern : ArrayLike
        On/off pattern, e.g. from :func:`respiratory_pattern_generator`.
    fs : int, optional
        Sampling rate in Hz. Default is 2048.
    tau_mus_up : float, optional
        Contraction time constant in seconds. Default is 0.3.
    tau_mus_down : float, optional
        Relaxation time constant in seconds. Default is 0.3.

    Returns
    -------
    NDArray[np.float64]
        Muscle activation, same length as ``block_pattern``, between 0
        and 1 for a 0/1 input.
    """
    block_pattern = np.asarray(block_pattern, dtype=np.float64)
    # simulate up- and downslope dynamics of EMG
    muscle_activation = np.zeros((len(block_pattern),))
    for i in range(1, len(block_pattern)):
        pat = muscle_activation[i - 1]
        if (block_pattern[i - 1] - pat) > 0:
            muscle_activation[i] = pat + (
                (block_pattern[i - 1] - pat) / (tau_mus_up * fs)
            )
        else:
            muscle_activation[i] = pat + (
                (block_pattern[i - 1] - pat) / (tau_mus_down * fs)
            )
    return muscle_activation


def simulate_ventilator_data(
    p_mus: ArrayLike,
    fs_vent: int = 100,
    t_occ_bool: ArrayLike | None = None,
    **kwargs,
) -> NDArray[np.float64]:
    """Simulate pressure-support ventilation with occlusion manoeuvres.

    Integrates the single-compartment equation of motion,
    ``flow = (p_support + p_mus - volume / c) / r``, driven by ``p_mus``
    and a pressure-support ventilator. The ventilator triggers when
    flow exceeds ``flow_trigger``, applies ``dp`` above PEEP, and
    cycles off when flow drops below ``flow_cycle`` times the peak
    flow. During an occlusion, flow is zero and airway pressure moves
    towards the negative of the mean ``p_mus`` over the preceding
    0.5 s.

    A pressure noise term is computed but currently scaled by zero, so
    the output is noise-free.

    Parameters
    ----------
    p_mus : ArrayLike
        Respiratory muscle pressure in cmH2O, sampled at ``fs_vent``.
        Positive values drive inspiration.
    fs_vent : int, optional
        Sampling rate in Hz. Default is 100.
    t_occ_bool : ArrayLike | None, optional
        Boolean array, same length as ``p_mus``, True during occlusion
        manoeuvres. Default is None, no occlusions.
    **kwargs
        Override lung mechanics or ventilator settings:

        - c: compliance in L/cmH2O. Default 0.050.
        - r: resistance in cmH2O/(L/s). Default 5.
        - dp: pressure support above PEEP in cmH2O. Default 5.
        - peep: PEEP in cmH2O. Default 5.
        - flow_cycle: cycle-off threshold as a fraction of peak flow.
          Default 0.25.
        - flow_trigger: trigger threshold in L/min. Default 2.
        - tau_dp_up: rise time constant of the support pressure, in
          samples. Default 10.
        - tau_dp_down: fall time constant of the support pressure, in
          samples. Default 5.

    Returns
    -------
    NDArray[np.float64]
        Array of shape ``(3, n_samples)``: airway pressure (cmH2O),
        flow (L/s) and volume (L).

    Raises
    ------
    UserWarning
        If an unknown keyword argument is given (raised as an
        exception).
    """

    def evaluate_ventilator_status(
        idx: int,
        y_vent: NDArray[np.float64],
        vent_settings: dict,
        vent_status: dict,
    ) -> dict:
        """Derive the ventilator status based on its settings.

        Define the ventilator status (active support, sensitive for trigger)
        based on the ventilator settings and ventilator flow.

        Parameters
        ----------
        idx : int
            The index to evaluate the ventilator status
        y_vent : NDArray(np.float64)
            The ventilator pressure, flow and volume
        vent_settings : dict
            The ventilator settings
        vent_status : dict
            The current ventilator status

        Returns
        -------
        vent_status : dict
            The new ventilator status

        """
        if (vent_status["sensitive"] is True) and (
            60 * y_vent[1, idx] > vent_settings["flow_trigger"]
        ):
            vent_status["active"] = True
            vent_status["sensitive"] = False

        if vent_status["active"] and y_vent[1, idx] > vent_status["F_max"]:
            vent_status["p_set"] = vent_settings["dp"]
            vent_status["F_max"] = y_vent[1, idx]
        elif (
            y_vent[1, idx] < vent_settings["flow_cycle"] * vent_status["F_max"]
        ) and vent_status["active"]:
            vent_status["active"] = False
            vent_status["p_set"] = 0
        return vent_status

    p_mus = np.asarray(p_mus, dtype=np.float64)

    if t_occ_bool is None:
        t_occ_bool = np.zeros(p_mus.shape, dtype=bool)

    t_occ_bool = np.asarray(t_occ_bool, dtype=bool)

    lung_mechanics = {
        "c": 0.050,
        "r": 5,
    }
    vent_settings = {
        "dp": 5,
        "peep": 5,
        "flow_cycle": 0.25,  # Fraction F_max
        "flow_trigger": 2,  # L/min
        "tau_dp_up": 10,
        "tau_dp_down": 5,
    }
    for key, value in kwargs.items():
        if key in lung_mechanics:
            lung_mechanics[key] = value
        elif key in vent_settings:
            vent_settings[key] = value
        else:
            msg = f"kwarg `{key}` not available."
            raise UserWarning(msg)

    # Simulate up- and downslope dynamics of airway pressure
    p_noise_ma = 0 * pd.Series(
        np.random.normal(0, 2, size=(len(p_mus),))  # noqa: NPY002
    ).rolling(fs_vent, min_periods=1, center=True).mean().to_numpy(
        dtype=np.float64
    )

    vent_status = {
        "p_set": 0,
        "active": False,
        "sensitive": True,
        "F_max": 0,
    }
    p_dp = -p_mus
    y_vent = np.zeros((3, len(p_mus)))
    for i in range(1, len(p_mus)):
        vent_status = evaluate_ventilator_status(
            idx=i - 1,
            y_vent=y_vent,
            vent_settings=vent_settings,
            vent_status=vent_status,
        )
        dp_step = vent_status["p_set"] - (p_dp[i - 1] + p_noise_ma[i - 1])
        if t_occ_bool[i]:
            vent_status["active"] = False
            vent_status["sensitive"] = False
            vent_status["p_set"] = 0
            vent_status["F_max"] = 0

            # Occlusion pressure results into negative airway pressure:
            dp_step = (
                -np.mean(p_mus[i - int(1 * fs_vent / 2) : int(i - 1)])
                - p_dp[i - 1]
            )
            p_dp[i] = p_dp[i - 1] + dp_step / (vent_settings["tau_dp_up"])
            # During occlusion manoeuvre: flow and volume are zero
            y_vent[1:2, i] = 0
        else:
            if (vent_status["p_set"] - p_dp[i - 1]) > 0:
                p_dp[i] = p_dp[i - 1] + dp_step / vent_settings["tau_dp_up"]
            else:
                p_dp[i] = p_dp[i - 1] + dp_step / vent_settings["tau_dp_down"]
            # Calculate flows and volumes from equation of motion:
            y_vent[1, i] = (
                (p_dp[i - 1] + p_mus[i - 1])
                - y_vent[2, i - 1] / lung_mechanics["c"]
            ) / lung_mechanics["r"]
            y_vent[2, i] = y_vent[2, i - 1] + y_vent[1, i] * 1 / fs_vent
            if (vent_status["sensitive"] is False) and (y_vent[1, i] < 0):
                vent_status["sensitive"] = True
                vent_status["F_max"] = 0
    y_vent[0, :] = vent_settings["peep"] + p_dp

    return y_vent


def simulate_emg(
    muscle_activation: ArrayLike,
    fs_emg: int = 2048,
    emg_amp: float = 5,
    drift_amp: float = 100,
    noise_amp: float = 2,
) -> NDArray[np.float64]:
    """Simulate a raw surface respiratory EMG without ECG.

    The EMG is Gaussian noise modulated by ``muscle_activation``. Two
    components are added: white baseline noise and low-frequency drift
    (white noise low-pass filtered at 0.05 Hz). No ECG is included;
    it can be added to the result separately.

    Parameters
    ----------
    muscle_activation : ArrayLike
        Muscle activation, e.g. from :func:`simulate_muscle_dynamics`.
    fs_emg : int, optional
        Sampling rate in Hz. Default is 2048.
    emg_amp : float, optional
        Approximate RMS of the EMG component at full activation, in uV.
        Default is 5.
    drift_amp : float, optional
        Approximate RMS of the drift, in uV. Default is 100.
    noise_amp : float, optional
        Approximate RMS of the baseline noise, in uV. Default is 2.

    Returns
    -------
    NDArray[np.float64]
        Synthetic EMG, same length as ``muscle_activation``.
    """
    muscle_activation = np.asarray(muscle_activation, dtype=np.float64)

    n_samp = len(muscle_activation)
    # make respiratory EMG component
    part_emg = muscle_activation * np.random.normal(0, 2, size=(n_samp,))  # noqa: NPY002

    # make noise and drift components
    part_noise = np.random.normal(0, 2 * noise_amp, size=(n_samp,))  # noqa: NPY002
    part_drift = np.zeros((n_samp,))

    f_high = 0.05
    white_noise = np.random.normal(  # noqa: NPY002
        0, drift_amp, size=(n_samp + int(1 / f_high) * fs_emg,)
    )
    part_drift_tmp = filt.emg_lowpass_butter(
        white_noise, f_high, fs_emg, order=3
    )
    part_drift = part_drift_tmp[int(1 / f_high) * fs_emg :] / f_high

    # mix channels, could be remixed with an ecg
    return emg_amp * part_emg + part_drift + part_noise
