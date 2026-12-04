"""Copyright 2026 Netherlands eScience Center and University of Twente
Licensed under the Apache License, version 2.0. See LICENSE for details.

This file contains functions for estimating the time constant (tau) of the
respiratory system.
"""

import logging

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from numpy.typing import ArrayLike, NDArray

from resurfemg.preprocessing.pneumatic import zero_cros_flow

logger = logging.getLogger(__name__)


def tau_mask(
    p_aw: ArrayLike,
    flow: ArrayLike,
    volume: ArrayLike,
    peep: ArrayLike,
    fs: int,
    zc_idxs: ArrayLike | None = None,
    **kwargs,
) -> tuple[pd.DataFrame, NDArray[np.bool_], pd.DataFrame]:
    """Create a mask for the breaths.

    Function to create a mask for the breaths based on various criteria. The
    criteria include the difference between Paw and PEEP, the flow signal, and
    the quality of the breaths. The function returns a boolean mask indicating
    the samples that meet the criteria. Optional keyword arguments can be
    provided to customize the criteria: theta_paw_peep, theta_flow,
    flow_threshold (zero-crossing), min_duration, min_tv, max_v0, and min_vol.

    Parameters
    ----------
    p_aw : numpy.ndarray
        The airway pressure signal.
    flow : numpy.ndarray
        The flow signal.
    volume : numpy.ndarray
        The volume signal.
    peep : numpy.ndarray
        The PEEP signal.
    fs : int
        The sampling rate of the signals.
    zc_idxs : numpy.ndarray
        The indices of the zero-crossings of the flow signal. (Default value = None)
    kwargs : dict.
        Additional keyword arguments for the criteria.

    Returns
    -------
    mask : A boolean mask indicating the samples that meet the criteria.


    """

    def _mask_paw_min_peep(
        p_aw: NDArray[np.float64],
        peep: NDArray[np.float64],
        theta_paw_peep: float = 0.5,
    ) -> NDArray[np.bool_]:
        """Mask samples according to the difference between Paw and PEEP.

        Select samples where the difference between Paw and PEEP is less than
        the threshold theta_paw_peep.

        Parameters
        ----------
        p_aw : numpy.ndarray
            The airway pressure signal.
        peep : numpy.ndarray
            The PEEP signal.
        theta_paw_peep : float.
            The difference threshold for between Paw and PEEP. (Default value = 0.5)

        Returns
        -------
        mask : A boolean mask indicating where the difference between
        Paw and PEEP is less than the threshold.

        """
        return np.abs(p_aw - peep) < theta_paw_peep

    def _mask_expiration(
        flow: NDArray[np.float64], theta_flow: float = 0.0
    ) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
        """Select expiration samples according to the flow signal.

        Select samples where the flow signal is negative (i.e., during
        expiration).

        Parameters
        ----------
        flow : numpy.ndarray
            The flow signal.
        theta_flow : float.
            The threshold for the flow signal. (Default value = 0.0)

        Returns
        -------
        mask_inspiration, mask_expiration: Boolean masks indicating
            the inspiration and expiration phases.

        """
        mask_inspiration = flow >= theta_flow
        mask_expiration = flow < theta_flow
        return mask_inspiration, mask_expiration

    def _quality_mask(
        breath_df: pd.DataFrame,
        fs: int,
        min_duration: float = 1.5,
        min_tv: float = 0.2,
        max_v0: float = 0.1,
        min_vol: float = -0.05,
    ) -> NDArray[np.bool_]:
        """Create a quality mask for the breaths based on various criteria.

        Parameters
        ----------
        breath_df : pandas.DataFrame
            A DataFrame containing the breath identifiers and
            associated signals.
        fs : int
            The sampling rate of the signals.
        min_duration : float
            The minimum duration of a breath in seconds. (Default value = 1.5)
        min_tv : float
            The minimum tidal volume of a breath in liters. (Default value = 0.2)
        max_v0 : float
            The maximum volume at the end of a breath. (Default value = 0.1)
        min_vol : float.
            The minimum volume during a breath. (Default value = -0.05)

        Returns
        -------
        mask : A boolean mask indicating the samples that meet the quality criteria.
        """
        mask = np.zeros(len(breath_df), dtype=bool)
        breath_ids = np.unique(breath_df.breath_id.dropna())
        for _, breath_id in enumerate(breath_ids):
            mask_breath = breath_df.breath_id == breath_id
            vol_seg = breath_df.volume[mask_breath].to_numpy()
            sample_seg = breath_df.sample_idx[mask_breath].to_numpy()

            time_bool = (sample_seg[-1] - sample_seg[0]) > min_duration * fs
            vol_max_bool = max(vol_seg) > min_tv
            v0_bool = vol_seg[-1] < max_v0
            min_vol_bool = min(vol_seg) > min_vol
            if time_bool and vol_max_bool and v0_bool and min_vol_bool:
                mask[mask_breath] = True
        return mask

    p_aw = np.asarray(p_aw)
    flow = np.asarray(flow)
    peep = np.asarray(peep)
    mask_paw_peep = _mask_paw_min_peep(
        p_aw, peep, theta_paw_peep=kwargs.get("theta_paw_peep", 0.5)
    )

    mask_insp, mask_exp = _mask_expiration(
        flow, theta_flow=kwargs.get("theta_flow", 0.0)
    )

    if zc_idxs is None:
        zc_idxs, _ = zero_cros_flow(
            flow, flow_threshold=kwargs.get("flow_threshold", 0.2)
        )
    breath_df = _breath_id(flow, zc_idxs, volume)
    mask_quality = _quality_mask(
        breath_df,
        fs=fs,
        min_duration=kwargs.get("min_duration", 1.5),
        min_tv=kwargs.get("min_tv", 0.2),
        max_v0=kwargs.get("max_v0", 0.1),
        min_vol=kwargs.get("min_vol", -0.05),
    )

    mask = mask_paw_peep & mask_exp & mask_quality
    df_submask = pd.DataFrame(
        {
            "paw_peep": mask_paw_peep,
            "inspiration": mask_insp,
            "expiration": mask_exp,
            "quality": mask_quality,
        }
    )
    return breath_df, mask, df_submask


def _breath_id(
    flow: ArrayLike, zc_idxs: ArrayLike, volume: ArrayLike
) -> pd.DataFrame:
    """Assign a unique identifier to each breath.

    Parameters
    ----------
    flow : numpy.ndarray
        The flow signal.
    zc_idxs : numpy.ndarray
        The indices of the zero-crossings of the flow signal.
    volume : numpy.ndarray
        The volume signal.

    Returns
    -------
    df_breaths: A DataFrame containing the breath identifiers and
    associated signals.


    """
    flow = np.asarray(flow)
    zc_idxs = np.asarray(zc_idxs)
    volume = np.asarray(volume)
    # Initialize arrays
    sample_array = np.arange(len(flow))
    breath_array = np.full(flow.shape, np.nan)
    flow_output = np.full(flow.shape, np.nan)
    volume_output = np.full(flow.shape, np.nan)
    # Calculate breath indices
    breath_delta = np.zeros(flow.shape, dtype=int)
    np.add.at(breath_delta, zc_idxs, 1)  # Increment + 1 at start indices
    breath_idxs = np.cumsum(breath_delta) - 1  # Breath IDs start from 0
    # Detect expiration segments
    delta = np.zeros(flow.shape, dtype=np.int64)
    np.add.at(delta, zc_idxs[:-1], 1)  # Increment + 1 at start indices
    np.add.at(delta, zc_idxs[1:] + 1, -1)  # Decrement - 1 at end indices
    exp_idxs = np.argwhere(np.cumsum(delta) > 0)
    # Assign breath IDs and flow/volume values for expiration segments
    breath_array[exp_idxs] = breath_idxs[exp_idxs]
    flow_output[exp_idxs] = flow[exp_idxs]
    volume_output[exp_idxs] = volume[exp_idxs]
    return pd.DataFrame(
        {
            "breath_id": pd.Series(breath_array),
            "flow": pd.Series(flow_output),
            "volume": pd.Series(volume_output),
            "sample_idx": pd.Series(sample_array),
        }
    )


def tau_switch_smf(
    df: pd.DataFrame, theta_act_exp: float = 4.685, verbose: bool = False
) -> tuple[float, sm.regression.linear_model.RegressionResultsWrapper]:
    """Estimate the time constant via robust linear model.

    Estimate the time constant (tau) using a robust linear model with Tukey's
    biweight function. The model is fitted to the end-expiratory slope between
    volume and flow data. The breath ID is included as a categorical variable
    to account for breath-specific offsets.

    Parameters
    ----------
    df : pandas.DataFrame
        A DataFrame containing the flow, volume, and breath identifier.
    theta_act_exp : float
        The tuning constant for Tukey's biweight function. (Default value = 4.685)
    verbose : bool.
        If True, print the model summary and estimated tau. (Default value = False)

    Returns
    -------
    tau, mdl: The estimated time constant and the fitted model.
        If True, print the model summary and estimated tau. (Default value = False)

    """
    mdl = smf.rlm(
        "volume ~ flow + C(breath_id)",
        data=df,
        M=sm.robust.norms.TukeyBiweight(c=theta_act_exp),
    ).fit()
    tau = -1 * mdl.params.iloc[-1]
    if verbose:
        logger.info("Estimated Tau is: %s", tau)
        logger.info(mdl.summary())
    return tau, mdl
