"""Run peak quality tests on TimeSeries and PeaksSet objects.

Copyright 2022 Netherlands eScience Center and University of Twente.
Licensed under the Apache License, version 2.0. See LICENSE for details.

Runs the criteria in :mod:`resurfemg.postprocessing.quality_assessment`
on PeaksSets stored in TimeSeries objects, with "tolerant" and "strict"
cut-off presets, and updates peak validity in the PeaksSet.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from resurfemg.postprocessing import quality_assessment as qa

CUTOFF_OPTIONS_TYPE = Literal["tolerant", "strict"]
CUTOFF_DICT_TYPE = dict[str, float]
PARAMETER_NAMES_TYPE = dict[str, str]

if TYPE_CHECKING:
    from resurfemg.data_connector.data_classes import TimeSeries
    from resurfemg.data_connector.peakset_class import PeaksSet


def initialize_emg_tests(  # noqa: C901, PLR0912
    timeseries: TimeSeries,
    peak_set_name: str,
    cutoff: CUTOFF_OPTIONS_TYPE | CUTOFF_DICT_TYPE | None = None,
    skip_tests: list[str] | None = None,
    parameter_names: PARAMETER_NAMES_TYPE | None = None,
) -> tuple[
    list[str],
    CUTOFF_DICT_TYPE,
    PeaksSet,
    PARAMETER_NAMES_TYPE,
    int,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Initialize local parameters.

    See :meth:`TimeSeries.test_emg_quality` method in
    :mod:`resurfemg.data_connector.data_classes` for more information.

    Cut-off presets:

    =================================  ========  ======
    Key                                tolerant  strict
    =================================  ========  ======
    ``interpeak_distance``             1.1       1.1
    ``snr``                            1.4       1.75
    ``aub`` (%)                        40        30
    ``curve_fit`` (%)                  30        25
    ``aub_window_s`` (samples)         5 * fs    5 * fs
    ``bell_window_s`` (samples)        5 * fs    5 * fs
    ``relative_aub_percentile``        75        75
    ``relative_aub_factor``            4         2
    ``relative_etp_upper_percentile``  95        95
    ``relative_etp_upper_factor``      10        10
    ``relative_etp_lower_percentile``  5         5
    ``relative_etp_lower_factor``      0.1       0.1
    =================================  ========  ======

    A dict ``cutoff`` must contain the keys of every test that is not skipped:
    ``interpeak_distance``, ``snr``, ``aub`` and ``aub_window_s``,
    ``curve_fit`` and ``bell_window_s``, ``relative_aub_*``, and
    ``relative_etp_*``.

    Parameters
    ----------
    timeseries : TimeSeries
        TimeSeries holding the EMG data and the PeaksSet to test.
    peak_set_name : str
        Key of the PeaksSet in ``timeseries.peaks``.
    cutoff : dict | {"tolerant", "strict"} | None, optional
        Cut-off values, see above. Default is None, the tolerant preset.
    skip_tests : list[str] | None, optional
        Names of tests to skip. Default is None, run all.
    parameter_names : dict[str, str] | None, optional
        Custom names for ``"ecg"``, ``"baseline"`` and ``"time_product"``,
        see :func:`test_emg_quality`. Default is None.

    Returns
    -------
    skip_tests : list[str]
        Tests to skip.
    cutoff : dict[str, float]
        Cut-off values.
    peak_set : PeaksSet
        The PeaksSet to test.
    parameter_names : dict[str, str]
        Parameter names, with defaults filled in.
    n_peaks : int
        Number of peaks in the PeaksSet.
    quality_values_df : pd.DataFrame
        Empty table of test values, with a ``peak_idx`` column.
    quality_outcomes_df : pd.DataFrame
        Empty table of test outcomes, with a ``peak_idx`` column.

    Raises
    ------
    KeyError
        If the specified peak_set_name does not exist in the TimeSeries object,
        or if required cutoff values are not provided in the cutoff dictionary.
    ValueError
        If the provided cutoff value is not a float.

    Examples
    --------
    >>> (skip_tests, cutoff, peak_set, parameter_names, n_peaks,
    ...  quality_values_df, quality_outcomes_df) = initialize_emg_tests(
    ...     timeseries=timeseries,
    ...     peak_set_name="breaths",
    ...     cutoff={"interpeak_distance": 1.1, "curve_fit": 30,
    ...             "bell_window_s": 10240},
    ...     skip_tests=["snr", "aub", "relative_aub", "relative_etp"],
    ...     parameter_names={"ecg": "ECG", "time_product": "ETP"},
    ... )
    """
    if peak_set_name in timeseries.peaks:
        peak_set = timeseries.peaks[peak_set_name]
    else:
        msg = "Non-existent PeaksSet key"
        raise KeyError(msg)

    if skip_tests is None:
        skip_tests = []

    if cutoff is None or (isinstance(cutoff, str) and cutoff == "tolerant"):
        cutoff = {
            "interpeak_distance": 1.1,
            "snr": 1.4,
            "aub": 40,
            "curve_fit": 30,
            "aub_window_s": 5 * timeseries.param["fs"],
            "bell_window_s": 5 * timeseries.param["fs"],
            "relative_aub_percentile": 75.0,
            "relative_aub_factor": 4.0,
            "relative_etp_upper_percentile": 95.0,
            "relative_etp_upper_factor": 10.0,
            "relative_etp_lower_percentile": 5.0,
            "relative_etp_lower_factor": 0.1,
        }
    elif isinstance(cutoff, str) and cutoff == "strict":
        cutoff = {
            "interpeak_distance": 1.1,
            "snr": 1.75,
            "aub": 30,
            "curve_fit": 25,
            "aub_window_s": 5 * timeseries.param["fs"],
            "bell_window_s": 5 * timeseries.param["fs"],
            "relative_aub_percentile": 75.0,
            "relative_aub_factor": 2.0,
            "relative_etp_upper_percentile": 95.0,
            "relative_etp_upper_factor": 10.0,
            "relative_etp_lower_percentile": 5.0,
            "relative_etp_lower_factor": 0.1,
        }
    elif isinstance(cutoff, dict):
        tests = ["interpeak_distance", "snr", "aub", "curve_fit"]
        test = ""
        for _, test in enumerate(tests):
            if test not in skip_tests:
                if test not in cutoff:
                    raise KeyError("No cut-off value provided for: " + test)
                if isinstance(cutoff, float):
                    raise ValueError(
                        "Invalid cut-off value provided for: " + test
                    )

        if "aub" not in skip_tests and "aub_window_s" not in cutoff:
            raise KeyError(
                "No area under the baseline window provided for: " + test
            )
        if "relative_aub" not in skip_tests:
            if "relative_aub_percentile" not in cutoff:
                msg_0 = (
                    "No relative area under the baseline percentile"
                    " provided for: relative_aub"
                )
                raise KeyError(msg_0)
            if "relative_aub_factor" not in cutoff:
                msg_0 = (
                    "No relative area under the baseline factor "
                    "provided for: relative_aub"
                )
                raise KeyError(msg_0)
        if "relative_etp" not in skip_tests:
            _params = [
                "upper_percentile",
                "upper_factor",
                "lower_percentile",
                "lower_factor",
            ]
            for _param in _params:
                if ("relative_etp_" + _param) not in cutoff:
                    msg_0 = (
                        f"No relative_etp_{_param} provided for: relative_aub"
                    )
                    raise KeyError(msg_0)

    if parameter_names is None:
        parameter_names = {}

    for parameter in ["ecg", "time_product", "baseline", "ecg"]:
        if parameter not in parameter_names:
            parameter_names[parameter] = parameter

    n_peaks = len(peak_set.peak_df["peak_idx"].to_numpy())
    quality_values_df = pd.DataFrame(
        data=peak_set.peak_df["peak_idx"], columns=pd.Index(["peak_idx"])
    )
    quality_outcomes_df = pd.DataFrame(
        data=peak_set.peak_df["peak_idx"], columns=pd.Index(["peak_idx"])
    )
    return (
        skip_tests,
        cutoff,
        peak_set,
        parameter_names,
        n_peaks,
        quality_values_df,
        quality_outcomes_df,
    )


def test_interpeak_distance(
    timeseries: TimeSeries,
    peak_set: PeaksSet,
    quality_outcomes_df: pd.DataFrame,
    n_peaks: int,
    cutoff: CUTOFF_DICT_TYPE,
    parameter_names: PARAMETER_NAMES_TYPE,
) -> pd.DataFrame:
    """Test interpeak distance.

    See TimeSeries.test_emg_quality method in
    resurfemg.data_connector.data_classes for more information.

    Parameters
    ----------
    timeseries : TimeSeries
        TimeSeries object containing the EMG data and associated PeaksSet
        to test
    peak_set : PeaksSet
        The PeaksSet to test
    quality_outcomes_df : pd.DataFrame
        DataFrame containing the outcomes of the quality tests
    n_peaks : int
        Number of peaks in the native PeaksSet.
    cutoff : dict
        Cut-off criteria for passing the tests.
    parameter_names : dict
        A dictionary specifying the names by which the default parameters are
        referred to in the PeaksSet.

    Returns
    -------
    quality_outcomes_df : pd.DataFrame
        The updated DataFrame containing the outcomes of the quality tests
        after evaluating the interpeak distance.

    Raises
    ------
    ValueError
        If ECG peaks are not determined in the TimeSeries object, which are
        required for interpeak distance evaluation.

    """
    if parameter_names["ecg"] not in timeseries.peaks:
        msg = (
            "ECG peaks not determined, but required for interpeak"
            " distance evaluation."
        )
        raise ValueError(msg)
    ecg_peaks = (
        timeseries.peaks[parameter_names["ecg"]].peak_df["peak_idx"].to_numpy()
    )
    valid_interpeak = qa.interpeak_dist(
        ecg_peak_idxs=ecg_peaks,
        emg_peak_idxs=peak_set.peak_df["peak_idx"].to_numpy(),
        threshold=cutoff["interpeak_distance"],
    )

    valid_interpeak_vec = np.array(n_peaks * [valid_interpeak])
    quality_outcomes_df["interpeak_distance"] = valid_interpeak_vec
    return quality_outcomes_df


def test_snr(
    timeseries: TimeSeries,
    peak_set: PeaksSet,
    quality_outcomes_df: pd.DataFrame,
    quality_values_df: pd.DataFrame,
    cutoff: CUTOFF_DICT_TYPE,
    parameter_names: PARAMETER_NAMES_TYPE,
) -> pd.DataFrame:
    """Test signal-to-noise ratio.

    See TimeSeries.test_emg_quality method in
    resurfemg.data_connector.data_classes for more information.

    Parameters
    ----------
    timeseries : TimeSeries
        TimeSeries object containing the EMG data and associated PeaksSet
        to test
    peak_set : PeaksSet
        The PeaksSet to test
    quality_outcomes_df : pd.DataFrame
        DataFrame containing the outcomes of the quality tests
    quality_values_df : pd.DataFrame
        DataFrame containing the values of the metrics used in the tests
    cutoff : dict
        Cut-off criteria for passing the tests.
    parameter_names : dict
        A dictionary specifying the names by which the default parameters are
        referred to in the PeaksSet.

    Returns
    -------
    quality_outcomes_df : pd.DataFrame
        The updated DataFrame containing the outcomes of the quality tests
        after evaluating the signal-to-noise ratio.

    Raises
    ------
    ValueError
        If the baseline is not determined in the TimeSeries object, which is
        required for SNR evaluation.


    """
    if parameter_names["baseline"] not in timeseries._y_data:  # noqa: SLF001
        msg = "Baseline not determined, but required for  SNR evaluaton."
        raise ValueError(msg)
    snr_peaks = qa.snr_pseudo(
        src_signal=peak_set.signal,
        peaks=peak_set.peak_df["peak_idx"].to_numpy(),
        baseline=timeseries[parameter_names["baseline"]],
        fs=timeseries.param["fs"],
    )
    quality_values_df["snr"] = snr_peaks
    valid_snr = snr_peaks > cutoff["snr"]
    quality_outcomes_df["snr"] = valid_snr
    return quality_outcomes_df


def test_aub(
    timeseries: TimeSeries,
    peak_set: PeaksSet,
    quality_outcomes_df: pd.DataFrame,
    quality_values_df: pd.DataFrame,
    cutoff: CUTOFF_DICT_TYPE,
    parameter_names: PARAMETER_NAMES_TYPE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test percentage area under the baseline.

    See TimeSeries.test_emg_quality method in
    `resurfemg.data_connector.data_classes` for more information.

    Parameters
    ----------
    timeseries : TimeSeries
        TimeSeries object containing the EMG data and associated PeaksSet
        to test
    peak_set : PeaksSet
        The PeaksSet to test
    quality_outcomes_df : pd.DataFrame
        DataFrame containing the outcomes of the quality tests
    quality_values_df : pd.DataFrame
        DataFrame containing the values of the metrics used in the tests
    cutoff : dict
        Cut-off criteria for passing the tests.
    parameter_names : dict
        A dictionary specifying the names by which the default parameters are
        referred to in the PeaksSet.

    Returns
    -------
    quality_outcomes_df : pd.DataFrame
        The updated DataFrame containing the outcomes of the quality tests
        after evaluating the area under the baseline.
    quality_values_df : pd.DataFrame
        The updated DataFrame containing the values of the metrics used in the
        quality tests.

    Raises
    ------
    ValueError
        - If the baseline is not determined in the TimeSeries object
        - If the start_idxs are not determined in the PeaksSet
        - If the end_idxs are not determined in the PeaksSet

    """
    if parameter_names["baseline"] not in timeseries._y_data:  # noqa: SLF001
        msg = (
            "Baseline not determined, but required for "
            " area under the baseline (AUB) evaluaton."
        )
        raise ValueError(msg)
    if "start_idx" not in peak_set.peak_df.columns:
        msg = (
            "start_idxs not determined, but required for "
            " area under the baseline (AUB) evaluaton."
        )
        raise ValueError(msg)
    if "end_idx" not in peak_set.peak_df.columns:
        msg = (
            "end_idxs not determined, but required for "
            " area under the baseline (AUB) evaluaton."
        )
        raise ValueError(msg)
    outputs = qa.percentage_under_baseline(
        signal=peak_set.signal,
        fs=timeseries.param["fs"],
        peak_idxs=peak_set.peak_df["peak_idx"].to_numpy(),
        start_idxs=peak_set.peak_df["start_idx"].to_numpy(),
        end_idxs=peak_set.peak_df["end_idx"].to_numpy(),
        baseline=timeseries[parameter_names["baseline"]],
        aub_window_s=None,
        ref_signal=None,
        aub_threshold=cutoff["aub"],
    )

    (valid_timeproducts, percentages_aub, y_refs) = outputs
    quality_values_df["aub"] = percentages_aub
    quality_values_df["aub_y_refs"] = y_refs
    quality_outcomes_df["aub"] = valid_timeproducts
    return quality_outcomes_df, quality_values_df


def test_curve_fits(
    timeseries: TimeSeries,
    peak_set: PeaksSet,
    quality_outcomes_df: pd.DataFrame,
    quality_values_df: pd.DataFrame,
    cutoff: CUTOFF_DICT_TYPE,
    parameter_names: PARAMETER_NAMES_TYPE,
) -> tuple[pd.DataFrame, pd.DataFrame, PeaksSet]:
    """Test curve fit.

    See TimeSeries.test_emg_quality method in
    resurfemg.data_connector.data_classes for more information.

    Parameters
    ----------
    timeseries : TimeSeries
        TimeSeries object containing the EMG data and associated PeaksSet
        to test
    peak_set : PeaksSet
        The PeaksSet to test
    quality_outcomes_df : pd.DataFrame
        DataFrame containing the outcomes of the quality tests
    quality_values_df : pd.DataFrame
        DataFrame containing the values of the metrics used in the tests
    cutoff : dict
        Cut-off criteria for passing the tests.
    parameter_names : dict
        A dictionary specifying the names by which the default parameters are
        referred to in the PeaksSet.

    Returns
    -------
    quality_outcomes_df : pd.DataFrame
        The updated DataFrame containing the outcomes of the quality tests
        after evaluating the curve fit.
    quality_values_df : pd.DataFrame
        The updated DataFrame containing the values of the metrics used in the
        quality tests.
    peak_set : PeaksSet
        The updated PeaksSet object

    Raises
    ------
    ValueError
        - If the baseline is not determined in the TimeSeries object
        - If the start_idxs or end_idxs are not determined in the PeaksSet
        - If the time products are not determined in the PeaksSet

    """
    if (
        parameter_names["baseline"] not in timeseries._y_data  # noqa: SLF001
        or timeseries[parameter_names["baseline"]] is None
    ):
        msg = (
            "Baseline not determined, but required for "
            " area under the baseline (AUB) evaluaton."
        )
        raise ValueError(msg)

    if "start_idx" not in peak_set.peak_df.columns:
        msg = (
            "start_idxs not determined, but required for  curve fit evaluaton."
        )
        raise ValueError(msg)
    if "end_idx" not in peak_set.peak_df.columns:
        msg = "end_idxs not determined, but required for  curve fit evaluaton."
        raise ValueError(msg)
    if parameter_names["time_product"] not in peak_set.peak_df.columns:
        msg = "ETPs not determined, but required for curve fit evaluaton."
        raise ValueError(msg)
    outputs = qa.evaluate_bell_curve_error(
        peak_idxs=peak_set.peak_df["peak_idx"].to_numpy(),
        start_idxs=peak_set.peak_df["start_idx"].to_numpy(),
        end_idxs=peak_set.peak_df["end_idx"].to_numpy(),
        signal=peak_set.signal,
        fs=timeseries.param["fs"],
        time_products=peak_set.peak_df[
            parameter_names["time_product"]
        ].to_numpy(),
        bell_window_s=int(cutoff["bell_window_s"]),
        bell_threshold=cutoff["curve_fit"],
    )
    (valid_bell_shape, _, percentage_bell_error, y_min, parameters) = outputs

    peak_set.peak_df["bell_y_min"] = y_min
    for idx, parameter in enumerate(["a", "b", "c"]):
        peak_set.peak_df["bell_" + parameter] = parameters[:, idx]

    quality_values_df["bell"] = percentage_bell_error
    quality_outcomes_df["bell"] = valid_bell_shape
    return quality_outcomes_df, quality_values_df, peak_set


def test_relative_aub(
    peak_set: PeaksSet,
    quality_outcomes_df: pd.DataFrame,
    cutoff: CUTOFF_DICT_TYPE,
) -> pd.DataFrame:
    """Test the relative area under the baseline.

    See `TimeSeries.test_emg_quality method` in
    `resurfemg.data_connector.data_classes`
    for more information.

    Parameters
    ----------
    peak_set : PeaksSet
        The PeaksSet to test
    quality_outcomes_df : pd.DataFrame
        DataFrame containing the outcomes of the quality tests
    cutoff : dict
        Cut-off criteria for passing the tests.

    Returns
    -------
    quality_outcomes_df : pd.DataFrame
        The updated DataFrame containing the outcomes of the quality tests
        after evaluating the relative area under the baseline.

    Raises
    ------
    ValueError
        If the PeaksSet has no AUB column.

    """
    if "AUB" not in peak_set.peak_df.columns:
        msg = (
            "AUB not determined, but required for relative area "
            "under the baseline (AUB) evaluaton."
        )
        raise ValueError(msg)
    valid_relative_aubs = qa.detect_local_high_aub(
        aubs=peak_set.peak_df["AUB"].to_numpy(),
        threshold_percentile=cutoff["relative_aub_percentile"],
        threshold_factor=cutoff["relative_aub_factor"],
    )
    quality_outcomes_df["relative_aub"] = valid_relative_aubs
    return quality_outcomes_df


def test_relative_etp(
    peak_set: PeaksSet,
    quality_outcomes_df: pd.DataFrame,
    cutoff: CUTOFF_DICT_TYPE,
    parameter_names: PARAMETER_NAMES_TYPE,
) -> pd.DataFrame:
    """Evaluate extremely low and high timeproducts.

    See `TimeSeries.test_emg_quality` method in
    `resurfemg.data_connector.data_classes` for more information.

    Parameters
    ----------
    peak_set : PeaksSet
        The PeaksSet to test
    quality_outcomes_df : pd.DataFrame
        DataFrame containing the outcomes of the quality tests
    cutoff : dict
        Cut-off criteria for passing the tests.
    parameter_names : dict
        A dictionary specifying the names by which the default parameters are
        referred to in the PeaksSet.

    Returns
    -------
    quality_outcomes_df : pd.DataFrame
        The updated DataFrame containing the outcomes of the quality tests
        after evaluating the relative time products.

    Raises
    ------
    ValueError
        If the time products are not determined in the PeaksSet

    """
    if parameter_names["time_product"] not in peak_set.peak_df.columns:
        msg = "ETPs not determined, but required for curve fit evaluaton."
        raise ValueError(msg)
    valid_etps = qa.detect_extreme_time_products(
        time_products=peak_set.peak_df[
            parameter_names["time_product"]
        ].to_numpy(),
        upper_percentile=cutoff["relative_etp_upper_percentile"],
        upper_factor=cutoff["relative_etp_upper_factor"],
        lower_percentile=cutoff["relative_etp_lower_percentile"],
        lower_factor=cutoff["relative_etp_lower_factor"],
    )
    quality_outcomes_df["relative_etp"] = valid_etps
    return quality_outcomes_df


def initialize_pocc_tests(
    timeseries: TimeSeries,
    peak_set_name: str,
    cutoff: CUTOFF_DICT_TYPE | CUTOFF_OPTIONS_TYPE | None,
    skip_tests: list[str] | None,
    parameter_names: PARAMETER_NAMES_TYPE | None,
) -> tuple[
    list[str],
    CUTOFF_DICT_TYPE,
    PeaksSet,
    PARAMETER_NAMES_TYPE,
    int,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Validate the inputs of :func:`test_pocc_quality` and fill defaults.

    A dict ``cutoff`` must contain ``consecutive_poccs`` unless that
    test is skipped, and ``dP_up_10``, ``dP_up_90`` and
    ``dP_up_90_norm`` unless ``pocc_upslope`` is skipped.

    Parameters
    ----------
    timeseries : TimeSeries
        TimeSeries holding the ventilator data and the Pocc PeaksSet.
    peak_set_name : str
        Key of the Pocc PeaksSet in ``timeseries.peaks``.
    cutoff : dict | {"tolerant", "strict"} | None
        Cut-off values, see above. None uses the presets.
    skip_tests : list[str] | None
        Names of tests to skip. None runs all.
    parameter_names : dict[str, str] | None
        Custom names, see :func:`test_pocc_quality`. None uses the defaults.

    Returns
    -------
    skip_tests : list[str]
        Tests to skip.
    cutoff : dict[str, float]
        Cut-off values.
    peak_set : PeaksSet
        The PeaksSet to test.
    parameter_names : dict[str, str]
        Parameter names, with defaults filled in.
    n_peaks : int
        Number of peaks in the PeaksSet.
    quality_values_df : pd.DataFrame
        Empty table of test values, with a ``peak_idx`` column.
    quality_outcomes_df : pd.DataFrame
        Empty table of test outcomes, with a ``peak_idx`` column.

    Raises
    ------
    KeyError
        If ``peak_set_name`` is not in ``timeseries.peaks``, or a
        required cut-off value is missing.
    """
    if peak_set_name in timeseries.peaks:
        peak_set = timeseries.peaks[peak_set_name]
    else:
        msg = "Non-existent PeaksSet key"
        raise KeyError(msg)

    if skip_tests is None:
        skip_tests = []

    if (
        cutoff is None
        or (isinstance(cutoff, str) and cutoff == "tolerant")
        or (isinstance(cutoff, str) and cutoff == "strict")
    ):
        cutoff = {}
        cutoff["consecutive_poccs"] = 0
        cutoff["dP_up_10"] = 0.0
        cutoff["dP_up_90"] = 2.0
        cutoff["dP_up_90_norm"] = 0.8
    elif isinstance(cutoff, dict):
        tests = ["consecutive_poccs", "pocc_upslope"]
        tests_crit = {}
        tests_crit["consecutive_poccs"] = ["consecutive_poccs"]
        tests_crit["pocc_upslope"] = ["dP_up_10", "dP_up_90", "dP_up_90_norm"]

        for _, test in enumerate(tests):
            if test not in skip_tests:
                for test_crit in tests_crit[test]:
                    if test_crit not in cutoff:
                        raise KeyError(
                            "No cut-off value provided for: " + test
                        )

    if parameter_names is None:
        parameter_names = {}

    for parameter in ["ventilator_breaths", "time_product", "AUB"]:
        if parameter not in parameter_names:
            parameter_names[parameter] = parameter

    n_peaks = len(peak_set.peak_df["peak_idx"].to_numpy())
    quality_values_df = pd.DataFrame(
        data=peak_set.peak_df["peak_idx"], columns=pd.Index(["peak_idx"])
    )
    quality_outcomes_df = pd.DataFrame(
        data=peak_set.peak_df["peak_idx"], columns=pd.Index(["peak_idx"])
    )
    return (
        skip_tests,
        cutoff,
        peak_set,
        parameter_names,
        n_peaks,
        quality_values_df,
        quality_outcomes_df,
    )


def test_consecutive_poccs(
    timeseries: TimeSeries,
    peak_set: PeaksSet,
    quality_outcomes_df: pd.DataFrame,
    parameter_names: PARAMETER_NAMES_TYPE,
) -> pd.DataFrame:
    """Test for consecutive Pocc manoeuvres.

    See `TimeSeries.test_pocc_quality` method in
    `resurfemg.data_connector.data_classes` for more information.

    Parameters
    ----------
    timeseries : TimeSeries
        TimeSeries object containing the ventilator data
    peak_set : PeaksSet
        The PeaksSet to test
    quality_outcomes_df : pd.DataFrame
        DataFrame containing the outcomes of the quality tests
    parameter_names : dict
        A dictionary specifying the names by which the default parameters are
        referred to in the PeaksSet.

    Returns
    -------
    quality_outcomes_df : pd.DataFrame
        The updated DataFrame containing the outcomes of the quality tests
        after evaluating the consecutive Pocc manoeuvres.

    Raises
    ------
    ValueError
        If the ventilator breaths are not determined in the TimeSeries object,
        which are required for consecutive Pocc evaluation.
    """
    if parameter_names["ventilator_breaths"] not in timeseries.peaks:
        msg = (
            "Ventilator breaths not determined, but required for "
            "consecutive Pocc evaluation."
        )
        raise ValueError(msg)
    vent_breaths = parameter_names["ventilator_breaths"]
    ventilator_breath_idxs = (
        timeseries.peaks[vent_breaths].peak_df["peak_idx"].to_numpy()
    )
    valid_manoeuvres = qa.detect_non_consecutive_manoeuvres(
        ventilator_breath_idxs=ventilator_breath_idxs,
        manoeuvres_idxs=peak_set.peak_df["peak_idx"].to_numpy(),
    )
    quality_outcomes_df["consecutive_poccs"] = valid_manoeuvres
    return quality_outcomes_df


def test_pocc_upslope(
    timeseries: TimeSeries,
    peak_set: PeaksSet,
    quality_outcomes_df: pd.DataFrame,
    quality_values_df: pd.DataFrame,
    cutoff: CUTOFF_DICT_TYPE,
    parameter_names: PARAMETER_NAMES_TYPE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test for sudden Pocc release.

    See `TimeSeries.test_pocc_quality` method in
    `resurfemg.data_connector.data_classes` for more information.

    Parameters
    ----------
    timeseries : TimeSeries
        TimeSeries object containing the ventilator data
    peak_set : PeaksSet
        The PeaksSet to test
    quality_outcomes_df : pd.DataFrame
        DataFrame containing the outcomes of the quality tests
    quality_values_df : pd.DataFrame
        DataFrame containing the values of the metrics used in the tests
    cutoff : dict
        Cut-off criteria for passing the tests.
    parameter_names : dict
        A dictionary specifying the names by which the default parameters are
        referred to in the PeaksSet.

    Returns
    -------
    quality_outcomes_df : pd.DataFrame
        The updated DataFrame containing the outcomes of the quality tests
        after evaluating the upslope of the Pocc manoeuvres.
    quality_values_df : pd.DataFrame
        The DataFrame containing the values of the metrics used in the
        quality tests, updated with the Pocc upslope values.

    Raises
    ------
    ValueError
        If the end_idxs or time products are not determined in the PeaksSet.

    """
    if "end_idx" not in peak_set.peak_df.columns:
        msg = (
            "Pocc end_idx not determined, but required for Pocc "
            "upslope evaluaton."
        )
        raise ValueError(msg)
    if parameter_names["time_product"] not in peak_set.peak_df.columns:
        msg = "PTPs not determined, but required for Pocc upslope evaluaton."
        raise ValueError(msg)
    valid_poccs, criteria_matrix = qa.pocc_quality(
        p_vent_signal=timeseries["raw"],
        pocc_peaks=peak_set.peak_df["peak_idx"].to_numpy(),
        pocc_ends=peak_set.peak_df["end_idx"].to_numpy(),
        ptp_occs=peak_set.peak_df[parameter_names["time_product"]].to_numpy(),
        dp_up_10_threshold=cutoff["dP_up_10"],
        dp_up_90_threshold=cutoff["dP_up_90"],
        dp_up_90_norm_threshold=cutoff["dP_up_90_norm"],
    )
    quality_values_df["dP_up_10"] = criteria_matrix[0, :]
    quality_values_df["dP_up_90"] = criteria_matrix[1, :]
    quality_values_df["dP_up_90_norm"] = criteria_matrix[2, :]

    quality_outcomes_df["pocc_upslope"] = valid_poccs
    return quality_outcomes_df, quality_values_df


def initialize_linked_peaks_tests(  # noqa: PLR0912
    timeseries: TimeSeries,
    peak_set_name: str,
    linked_timeseries: TimeSeries,
    linked_peak_set_name: str,
    cutoff: CUTOFF_DICT_TYPE | CUTOFF_OPTIONS_TYPE | None,
    skip_tests: list[str] | None,
    parameter_names: PARAMETER_NAMES_TYPE | None,
) -> tuple[
    list[str],
    CUTOFF_DICT_TYPE,
    PeaksSet,
    PeaksSet,
    PARAMETER_NAMES_TYPE,
    int,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Validate the inputs of :func:`test_linked_peak_sets`.

    Cut-off presets: ``fraction_emg_breaths`` 0.1 (tolerant) or 0.5
    (strict); ``delta_min`` -0.5 s and ``delta_max`` 2.0 s for both. A
    dict ``cutoff`` must contain ``fraction_emg_breaths`` unless that
    test is skipped, and ``delta_min`` and ``delta_max`` unless
    ``event_timing`` is skipped.

    Parameters
    ----------
    timeseries : TimeSeries
        TimeSeries holding the native PeaksSet.
    peak_set_name : str
        Key of the native PeaksSet in ``timeseries.peaks``.
    linked_timeseries : TimeSeries
        TimeSeries holding the linked PeaksSet.
    linked_peak_set_name : str
        Key of the linked PeaksSet in ``linked_timeseries.peaks``.
    cutoff : dict | {"tolerant", "strict"} | None
        Cut-off values, see above. None uses the tolerant preset.
    skip_tests : list[str] | None
        Names of tests to skip. None runs all.
    parameter_names : dict[str, str] | None
        Custom names, see :func:`test_linked_peak_sets`. None uses the
        defaults.

    Returns
    -------
    skip_tests : list[str]
        Tests to skip.
    cutoff : dict[str, float]
        Cut-off values.
    peak_set : PeaksSet
        The native PeaksSet.
    linked_peak_set : PeaksSet
        The linked PeaksSet.
    parameter_names : dict[str, str]
        Parameter names, with defaults filled in.
    n_peaks : int
        Number of peaks in the native PeaksSet.
    quality_values_df : pd.DataFrame
        Empty table of test values, with a ``peak_idx`` column.
    quality_outcomes_df : pd.DataFrame
        Empty table of test outcomes, with a ``peak_idx`` column.

    Raises
    ------
    KeyError
        If a PeaksSet name is not found, or a required cut-off value is
        missing.
    """
    if peak_set_name in timeseries.peaks:
        peak_set = timeseries.peaks[peak_set_name]
    else:
        msg = "Non-existent PeaksSet key"
        raise KeyError(msg)

    if linked_peak_set_name in linked_timeseries.peaks:
        linked_peak_set = linked_timeseries.peaks[linked_peak_set_name]
    else:
        msg = "Non-existent linked PeaksSet key"
        raise KeyError(msg)

    if skip_tests is None:
        skip_tests = []

    if (cutoff is None) or (isinstance(cutoff, str) and cutoff == "tolerant"):
        cutoff = {}
        cutoff["fraction_emg_breaths"] = 0.1
        cutoff["delta_min"] = -0.5
        cutoff["delta_max"] = 2.0
    elif isinstance(cutoff, str) and cutoff == "strict":
        cutoff = {}
        cutoff["fraction_emg_breaths"] = 0.5
        cutoff["delta_min"] = -0.5
        cutoff["delta_max"] = 2.0
    elif isinstance(cutoff, dict):
        tests = ["fraction_emg_breaths", "event_timing"]
        tests_crit = {}
        tests_crit["fraction_emg_breaths"] = ["fraction_emg_breaths"]
        tests_crit["event_timing"] = ["delta_min", "delta_max"]

        for _, test in enumerate(tests):
            if test not in skip_tests:
                for crit in tests_crit[test]:
                    if crit not in cutoff:
                        raise KeyError(
                            "No cut-off value provided for: " + test
                        )

    if parameter_names is None:
        parameter_names = {}

    for parameter in ["ventilator_breaths", "rr"]:
        if parameter not in parameter_names:
            parameter_names[parameter] = parameter

    n_peaks = len(peak_set.peak_df["peak_idx"].to_numpy())
    quality_values_df = pd.DataFrame(
        data=peak_set.peak_df["peak_idx"], columns=pd.Index(["peak_idx"])
    )
    quality_outcomes_df = pd.DataFrame(
        data=peak_set.peak_df["peak_idx"], columns=pd.Index(["peak_idx"])
    )
    return (
        skip_tests,
        cutoff,
        peak_set,
        linked_peak_set,
        parameter_names,
        n_peaks,
        quality_values_df,
        quality_outcomes_df,
    )


def test_fraction_detected_breaths(
    native_peak_set: PeaksSet,
    linked_time_series: TimeSeries,
    quality_outcomes_df: pd.DataFrame,
    quality_values_df: pd.DataFrame,
    n_peaks: int,
    cutoff: CUTOFF_DICT_TYPE,
    parameter_names: PARAMETER_NAMES_TYPE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test detected peak fraction.

    See TimeSeries.test_linked_peak_sets method in
    `resurfemg.data_connector.data_classes` for more information.

    Parameters
    ----------
    native_peak_set : PeaksSet
        PeaksSet object for the native peaks.
    linked_time_series : TimeSeries
        TimeSeries object for the linked time series.
    quality_outcomes_df : pd.DataFrame
        DataFrame to store quality outcomes.
    quality_values_df : pd.DataFrame
        DataFrame to store quality values.
    n_peaks : int
        Number of peaks in the native PeaksSet.
    cutoff : CUTOFF_DICT_TYPE
        Cut-off criteria for passing the tests.
        parameter_names : dict[str, str]
        Parameter names; ``"rr"`` is the key of the respiratory rate
        in ``linked_time_series.param``.

    Returns
    -------
    quality_outcomes_df : pd.DataFrame
        Outcomes, with a ``detected_fraction`` column added.
    quality_values_df : pd.DataFrame
        Values, with a ``detected_fraction`` column added.

    """
    native_peak_idxs = native_peak_set.peak_df["peak_idx"].to_numpy()

    fraction_emg_breaths, _ = qa.evaluate_respiratory_rates(
        emg_breath_idxs=native_peak_idxs,
        t_emg=max(native_peak_set.t_data),
        rr_vent=linked_time_series.param[parameter_names["rr"]],
    )
    valid_fraction = fraction_emg_breaths > cutoff["fraction_emg_breaths"]
    fraction_emg_breaths_vec = np.array(n_peaks * [fraction_emg_breaths])
    valid_fraction_vec = np.array(n_peaks * [valid_fraction])
    quality_outcomes_df["detected_fraction"] = valid_fraction_vec
    quality_values_df["detected_fraction"] = fraction_emg_breaths_vec
    return quality_outcomes_df, quality_values_df


def test_event_timing(
    timeseries: TimeSeries,
    native_peak_set: PeaksSet,
    linked_timeseries: TimeSeries,
    linked_peak_set: PeaksSet,
    quality_outcomes_df: pd.DataFrame,
    quality_values_df: pd.DataFrame,
    cutoff: CUTOFF_DICT_TYPE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test event timing relative to other peak_set.

    See TimeSeries.test_linked_peak_sets method in
    resurfemg.data_connector.data_classes for more information.

    Peaks are paired by position; both PeaksSets must have the same
    number of peaks.

    Parameters
    ----------
    timeseries : TimeSeries
        TimeSeries object containing the original data
    native_peak_set : PeaksSet
        The original PeaksSet against which the linked PeaksSet is compared
    linked_timeseries : TimeSeries
        TimeSeries object containing the linked data
    linked_peak_set : PeaksSet
        The linked PeaksSet to be compared against the native PeaksSet
    quality_outcomes_df : pd.DataFrame
        DataFrame containing the outcomes of the quality tests
    quality_values_df : pd.DataFrame
        DataFrame containing the values of the metrics used in the tests
    cutoff : dict
        Cut-off criteria for passing the tests.

    Returns
    -------
    quality_outcomes_df : pd.DataFrame
        The updated DataFrame containing the outcomes of the quality tests
        after evaluating the event timing.
    quality_values_df : pd.DataFrame
        The updated DataFrame containing the values of the metrics used in the
        quality tests after evaluating the event timing.

    """
    native_peak_idxs = native_peak_set.peak_df["peak_idx"].to_numpy()
    linked_peak_idxs = linked_peak_set.peak_df["peak_idx"].to_numpy()

    t_events_1 = native_peak_idxs / timeseries.param["fs"]
    t_events_2 = linked_peak_idxs / linked_timeseries.param["fs"]

    correct_timing, delta_time = qa.evaluate_event_timing(
        t_events_1,
        t_events_2,
        delta_min=cutoff["delta_min"],
        delta_max=cutoff["delta_max"],
    )
    quality_outcomes_df["event_timing"] = correct_timing
    quality_values_df["event_delta_time"] = delta_time
    return quality_outcomes_df, quality_values_df


def test_emg_quality(
    timeseries: TimeSeries,
    peak_set_name: str,
    cutoff: CUTOFF_DICT_TYPE | CUTOFF_OPTIONS_TYPE | None = None,
    skip_tests: list[str] | None = None,
    parameter_names: PARAMETER_NAMES_TYPE | None = None,
    verbose: bool = True,
) -> None:
    """Test the quality of detected EMG peaks.

    Runs the quality tests of Warnaar et al. (2024) on a PeaksSet in
    ``timeseries.peaks``, plus two relative tests, and updates peak
    validity in the PeaksSet. Tests, by the name used in
    ``skip_tests``:

    - ``interpeak_dist``: EMG peaks are further apart than ECG peaks.
      Needs ECG peaks in ``timeseries.peaks``.
    - ``snr``: peak-to-baseline ratio above the cut-off. Needs a
      baseline.
    - ``aub``: percentage area under the baseline at most the cut-off.
      Needs a baseline and peak start and end indices.
    - ``curve_fit``: bell-curve error at most the cut-off. Needs a
      baseline, start and end indices, and time products.
    - ``relative_aub``: no unusually high area under the baseline.
      Needs an ``AUB`` column in the PeaksSet.
    - ``relative_etp``: no extremely high or low time products. Needs
      time products.

    Parameters
    ----------
    timeseries : TimeSeries
        TimeSeries holding the EMG data and the PeaksSet to test.
    peak_set_name : str
        Key of the PeaksSet in ``timeseries.peaks``.
    cutoff : dict | {"tolerant", "strict"} | None, optional
        Cut-off values. A string selects a preset; a dict must contain
        the keys listed in :func:`initialize_emg_tests`. Default is
        None, the tolerant preset.
    skip_tests : list[str] | None, optional
        Names of tests to skip, see above. Default is None, run all.
    parameter_names : dict[str, str] | None, optional
        Custom names for the required data: ``"ecg"`` (key of the ECG
        PeaksSet in ``timeseries.peaks``), ``"baseline"`` (key of the
        baseline in ``timeseries``) and ``"time_product"`` (column in
        the PeaksSet). Default is None, which uses these names as-is.
    verbose : bool, optional
        If True, print the test values and outcomes. Default is True.

    Raises
    ------
    KeyError
        If ``peak_set_name`` is not in ``timeseries.peaks``, or a
        cut-off value is missing.
    ValueError
        If data needed by a test that is not skipped is missing.
    """
    output = initialize_emg_tests(
        timeseries, peak_set_name, cutoff, skip_tests, parameter_names
    )
    (
        skip_tests,
        cutoff,
        peak_set,
        parameter_names,
        n_peaks,
        quality_values_df,
        quality_outcomes_df,
    ) = output

    if "interpeak_dist" not in skip_tests:
        quality_outcomes_df = test_interpeak_distance(
            timeseries,
            peak_set,
            quality_outcomes_df,
            n_peaks,
            cutoff,
            parameter_names,
        )

    if "snr" not in skip_tests:
        quality_outcomes_df = test_snr(
            timeseries,
            peak_set,
            quality_outcomes_df,
            quality_values_df,
            cutoff,
            parameter_names,
        )

    if "aub" not in skip_tests:
        quality_outcomes_df, quality_values_df = test_aub(
            timeseries,
            peak_set,
            quality_outcomes_df,
            quality_values_df,
            cutoff,
            parameter_names,
        )

    if "curve_fit" not in skip_tests:
        quality_outcomes_df, quality_values_df, peak_set = test_curve_fits(
            timeseries,
            peak_set,
            quality_outcomes_df,
            quality_values_df,
            cutoff,
            parameter_names,
        )

    if "relative_aub" not in skip_tests:
        quality_outcomes_df = test_relative_aub(
            peak_set, quality_outcomes_df, cutoff
        )

    if "relative_etp" not in skip_tests:
        quality_outcomes_df = test_relative_etp(
            peak_set, quality_outcomes_df, cutoff, parameter_names
        )

    peak_set.update_test_outcomes(quality_values_df)
    peak_set.evaluate_validity(quality_outcomes_df)
    if verbose:
        print("Test values:\n", peak_set.quality_values_df)
        print("Test outcomes:\n", peak_set.quality_outcomes_df)


def test_pocc_quality(
    timeseries: TimeSeries,
    peak_set_name: str,
    cutoff: CUTOFF_DICT_TYPE | CUTOFF_OPTIONS_TYPE | None = None,
    skip_tests: list[str] | None = None,
    parameter_names: PARAMETER_NAMES_TYPE | None = None,
    verbose: bool = True,
) -> None:
    """Test the quality of detected occlusion manoeuvres (Poccs).

    Runs the Pocc quality tests of Warnaar et al. (2024) on a PeaksSet
    of Poccs in a ventilator TimeSeries, and updates peak validity in
    the PeaksSet. Tests, by the name used in ``skip_tests``:

    - ``consecutive_poccs``: at least one supported breath since the
      previous Pocc. Needs a PeaksSet of ventilator breaths in
      ``timeseries.peaks``.
    - ``pocc_upslope``: no drops or sudden release in the pressure
      upslope. Needs Pocc end indices and time products, and the
      airway pressure in ``timeseries["raw"]``.

    Parameters
    ----------
    timeseries : TimeSeries
        TimeSeries holding the ventilator data and the Pocc PeaksSet.
    peak_set_name : str
        Key of the Pocc PeaksSet in ``timeseries.peaks``.
    cutoff : dict | {"tolerant", "strict"} | None, optional
        Cut-off values, see :func:`initialize_pocc_tests`. Default is
        None, the tolerant preset.
    skip_tests : list[str] | None, optional
        Names of tests to skip, see above. Default is None, run all.
    parameter_names : dict[str, str] | None, optional
        Custom names for ``"ventilator_breaths"`` (key of the breath
        PeaksSet in ``timeseries.peaks``) and ``"time_product"``
        (column in the Pocc PeaksSet). Default is None, which uses
        these names as-is.
    verbose : bool, optional
        If True, print the test values and outcomes. Default is True.

    Raises
    ------
    KeyError
        If ``peak_set_name`` is not in ``timeseries.peaks``, or a
        cut-off value is missing.
    ValueError
        If data needed by a test that is not skipped is missing.
    """
    output = initialize_pocc_tests(
        timeseries, peak_set_name, cutoff, skip_tests, parameter_names
    )
    (
        skip_tests,
        cutoff,
        peak_set,
        parameter_names,
        _,
        quality_values_df,
        quality_outcomes_df,
    ) = output

    if "consecutive_poccs" not in skip_tests:
        quality_outcomes_df = test_consecutive_poccs(
            timeseries, peak_set, quality_outcomes_df, parameter_names
        )

    if "pocc_upslope" not in skip_tests:
        quality_outcomes_df, quality_values_df = test_pocc_upslope(
            timeseries,
            peak_set,
            quality_outcomes_df,
            quality_values_df,
            cutoff,
            parameter_names,
        )

    peak_set.update_test_outcomes(quality_values_df)
    peak_set.evaluate_validity(quality_outcomes_df)
    if verbose:
        print("Test values:\n", peak_set.quality_values_df)
        print("Test outcomes:\n", peak_set.quality_outcomes_df)


def test_linked_peak_sets(
    timeseries: TimeSeries,
    peak_set_name: str,
    linked_timeseries: TimeSeries,
    linked_peak_set_name: str,
    parameter_names: PARAMETER_NAMES_TYPE | None = None,
    cutoff: CUTOFF_DICT_TYPE | CUTOFF_OPTIONS_TYPE | None = None,
    skip_tests: list[str] | None = None,
    verbose: bool = True,
) -> None:
    """Test a PeaksSet against a linked PeaksSet in another TimeSeries.

    Updates peak validity in the native PeaksSet. Tests, by the name
    used in ``skip_tests``:

    - ``fraction_emg_breaths``: the number of native peaks is at least
      a fraction of the breaths expected from the respiratory rate in
      ``linked_timeseries.param``.
    - ``event_timing``: each linked peak follows the native peak at the
      same position by between ``delta_min`` and ``delta_max``
      seconds. Peaks are paired by position, so both PeaksSets must
      have the same number of peaks, in matching order.

    Parameters
    ----------
    timeseries : TimeSeries
        TimeSeries holding the native PeaksSet.
    peak_set_name : str
        Key of the native PeaksSet in ``timeseries.peaks``.
    linked_timeseries : TimeSeries
        TimeSeries holding the linked PeaksSet.
    linked_peak_set_name : str
        Key of the linked PeaksSet in ``linked_timeseries.peaks``.
    parameter_names : dict[str, str] | None, optional
        Custom name for ``"rr"``, the key of the respiratory rate
        (breaths per minute) in ``linked_timeseries.param``. Default is
        None, which uses ``"rr"``.
    cutoff : dict | {"tolerant", "strict"} | None, optional
        Cut-off values, see :func:`initialize_linked_peaks_tests`.
        Default is None, the tolerant preset.
    skip_tests : list[str] | None, optional
        Names of tests to skip, see above. Default is None, run all.
    verbose : bool, optional
        If True, print the test values and outcomes. Default is True.

    Raises
    ------
    KeyError
        If a PeaksSet name is not found, a cut-off value is missing, or
        the respiratory rate is not in ``linked_timeseries.param``.
    """
    output = initialize_linked_peaks_tests(
        timeseries,
        peak_set_name,
        linked_timeseries,
        linked_peak_set_name,
        cutoff,
        skip_tests,
        parameter_names,
    )
    (
        skip_tests,
        cutoff,
        native_peak_set,
        linked_peak_set,
        parameter_names,
        n_peaks,
        quality_values_df,
        quality_outcomes_df,
    ) = output

    if "fraction_emg_breaths" not in skip_tests:
        quality_outcomes_df, quality_values_df = (
            test_fraction_detected_breaths(
                native_peak_set,
                linked_timeseries,
                quality_outcomes_df,
                quality_values_df,
                n_peaks,
                cutoff,
                parameter_names,
            )
        )

    if "event_timing" not in skip_tests:
        quality_outcomes_df, quality_values_df = test_event_timing(
            timeseries,
            native_peak_set,
            linked_timeseries,
            linked_peak_set,
            quality_outcomes_df,
            quality_values_df,
            cutoff,
        )

    native_peak_set.update_test_outcomes(quality_values_df)
    native_peak_set.evaluate_validity(quality_outcomes_df)
    if verbose:
        print("Test values:\n", native_peak_set.quality_values_df)
        print("Test outcomes:\n", native_peak_set.quality_outcomes_df)
