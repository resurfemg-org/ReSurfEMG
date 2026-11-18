"""Copyright 2022 Netherlands eScience Center and Twente University.
Licensed under the Apache License, version 2.0. See LICENSE for details.

This file contains methods to create synthetic data with several methods.
"""  # noqa: D205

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
    t_p_occs: float | None = None,
) -> NDArray[np.float64]:
    """Simulate on/off respiratory muscle activation pattern.

    This function simulates an on/off respiratory muscle activiation pattern
    for generating a synthetic EMG.
    ---------------------------------------------------------------------------

    Parameters
    ----------
    t_end : float, optional, default=420
        The total duration of the simulation in seconds.
    fs : int
        Sampling rate (Default value = 2048)
    rr : float
        Respiratory rate (/min) (Default value = 22)
    ie_ratio : float
        Ratio between inspiratory and expiratory time
        (Default value = 1 / 2)
    t_p_occs : float
        Timing of occlusions (s) (Default value = None)

    Returns
    -------
    respiratory_pattern : NDArray(np.float64)
        The simulated on/off respiratory muscle pattern.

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
    """Simulate muscle activation dynamics.

    This function simulates an respiratory muscle activation dynamics for
    generating a synthetic EMG.
    ---------------------------------------------------------------------------

    Parameters
    ----------
    block_pattern : NDArray(np.float64)
        Simulated on/off respiratory muscle pattern.
    fs : int, optional, default=2048
        Sampling rate (Default value = 2048)
    tau_mus_up : float, optional, default=0.3
        Muscle contraction time constant (s) (Default value = 0.3)
    tau_mus_down : float, optional, default=0.3
        Muscle relaxation time constant (s) (Default value = 0.3)

    Returns
    -------
    muscle_activation : NDArray(np.float64)
        The simulated muscle activation pattern.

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
    """Simulate ventilator data with occlusion manouevers.

    This function simulates ventilator data with occlusion manouevers based on
    the provided `p_mus` and adds noise to the signal.
    ---------------------------------------------------------------------------

    Parameters
    ----------
        p_mus : ArrayLike
            Respiratory muscle pressure
        fs_vent : int
            Ventilator sampling rate(Default value = 100)
        t_occ_bool : ArrayLike, optional
            Boolean array that is true when a Pocc manoeuver is done.
        **kwargs:
            Additional keyword arguments for lung mechanics and ventilator
            settings.

    Returns
    -------
    y_vent : NDArray(np.float64)
        The synthetic ventilator pressure, flow and volume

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

    t_occ_bool = np.asarray(t_occ_bool, dtype=bool)
    p_mus = np.asarray(p_mus, dtype=np.float64)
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

    if t_occ_bool is None:
        t_occ_bool = np.zeros(p_mus.shape, dtype=bool)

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
    """Simulate surface respiratory EMG.

    This function simulates an surface respiratory emg based on the provided
    `muscle_activation` and adds noise and drift to the signal. No ecg
    component is included, but can be added later.
    ---------------------------------------------------------------------------

    Parameters
    ----------
    muscle_activation : ArrayLike
        The muscle activation pattern
    fs_emg : int, optional, default=2048
        EMG sampling rate (Default value = 2048)
    emg_amp : float, optional, default = 5
        Approximate EMG-RMS amplitude (uV) (Default value = 5)
    drift_amp : float, optional, default = 100
        Approximate drift RMS amplitude (uV) (Default value = 100)
    noise_amp : float, optional, default = 2
        Approximate baseline noise RMS amplitude (uV) (Default value = 2)

    Returns
    -------
    emg_raw : NDArray(np.float64)
        The raw synthetic EMG without the ECG added.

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
