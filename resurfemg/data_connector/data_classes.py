"""Data classes for standardized data storage and automation.

This file contains data classes for standardized data storage and method
automation.

Copyright 2022 Netherlands eScience Center and University of Twente
Licensed under the Apache License, version 2.0. See LICENSE for details.
"""

from __future__ import annotations

import functools
import inspect
import logging
import warnings
from inspect import Parameter
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    TypeAlias,
    cast,
)

import matplotlib.pyplot as plt
import numpy as np
import scipy
from numpy.typing import NDArray

from resurfemg.data_connector.peakset_class import PeaksSet
from resurfemg.helper_functions import (
    data_classes_quality_assessment as data_qa,
)
from resurfemg.helper_functions import math_operations as mo
from resurfemg.pipelines.processing import ecg_removal_gating
from resurfemg.postprocessing import baseline as bl
from resurfemg.postprocessing import event_detection as evt
from resurfemg.postprocessing import features as feat
from resurfemg.preprocessing import ecg_removal as ecg_rm
from resurfemg.preprocessing import envelope as evl
from resurfemg.preprocessing import filtering as filt

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from matplotlib.axes import Axes
    from numpy.typing import ArrayLike

logger = logging.getLogger(__name__)

CHANNEL_TYPE: TypeAlias = (
    int
    | str
    | list[int]
    | list[str]
    | list[int | str]
    | NDArray[np.integer[Any]]
    | NDArray[np.str_]
    | None
)


class TimeSeries:
    """Store, process and plot a single-channel time series.

    Signals are stored by name and accessed with ``ts[name]``, e.g.
    ``ts["raw"]``. The processing methods read from and write to these
    names, by default in the order ``"raw"`` -> ``"filt"`` (band-pass
    filtered) -> ``"clean"`` (ECG removed) -> ``"env"`` (envelope, with
    ``"env_ci"`` for its confidence interval) and ``"baseline"``. Custom
    names can be used through each method's ``signal_io`` argument.

    Parameters
    ----------
    y_raw : ArrayLike
        Raw signal, 1-D.
    t_data : ArrayLike | None, optional
        Time axis in seconds, same length as ``y_raw``. Default is None,
        which builds it from ``fs``, or uses sample numbers if ``fs`` is
        also None.
    fs : int | None, optional
        Sampling rate in Hz. Default is None, which derives it from
        ``t_data``.
    label : str | None, optional
        Channel label. Default is None, an empty label.
    units : str | None, optional
        Signal units, used in plot labels. Default is None, ``"?"``.

    Attributes
    ----------
    t_data : NDArray[np.float64]
        Time axis in seconds.
    label : str
        Channel label.
    y_units : str
        Signal units.
    param : dict[str, Any]
        Channel parameters: ``"fs"`` (sampling rate in Hz) and
        ``"n_samp"`` (number of samples).
    peaks : dict[str, PeaksSet]
        Detected peaks by name, e.g. ``"ecg"`` or ``"breaths"``.

    Raises
    ------
    ValueError
        If ``y_raw`` or ``t_data`` has too many dimensions.
    """

    t_data: NDArray[np.float64]
    label: str
    y_units: str
    param: dict[str, int | Any]
    peaks: dict[str, PeaksSet]
    _y_data: dict[
        str, NDArray[np.float64] | tuple[NDArray[np.float64], np.ndarray]
    ]

    _data_fields: ClassVar[tuple[str, ...]] = (
        "raw",
        "filt",
        "clean",
        "env",
        "env_ci",
        "baseline",
    )

    def __init__(
        self,
        y_raw: ArrayLike,
        t_data: ArrayLike | None = None,
        fs: int | None = None,
        label: str | None = None,
        units: str | None = None,
    ) -> None:
        """Store the raw signal and resolve the time axis.

        See the class docstring for parameters and raised exceptions.
        """
        # initialize the dictionaries
        self.peaks = {}
        self._y_data = {}
        self.param = {}

        # parse the input arguments
        t_data = (
            np.asarray(t_data, dtype=np.float64)
            if t_data is not None
            else None
        )
        y_raw = np.asarray(y_raw, dtype=np.float64)
        fs = int(fs) if fs is not None else None
        y_raw = np.asarray(y_raw, dtype=np.float64)

        # Determine the number of samples and validate the input dimensions
        if fs is not None:
            fs = int(fs)
        data_dims = y_raw.ndim
        if data_dims == 1:
            n_samp = len(y_raw)
        elif data_dims == 2:  # noqa: PLR2004
            if y_raw.shape[0] < y_raw.shape[1]:
                y_raw = y_raw.T
            n_samp = y_raw.shape[0]
        else:
            msg = "Invalid y_raw dimensions"
            raise ValueError(msg)

        # Determine the time axis based on t_data and fs
        if t_data is None and fs is None:
            t_data = np.arange(n_samp, dtype=np.float64)
        elif t_data is not None:
            if len(np.array(t_data).shape) > 1:
                msg = "Invalid t_data dimensions"
                raise ValueError(msg)
            t_data = np.array(t_data, dtype=np.float64)
            if fs is None:
                fs = int(1 / (t_data[1:] - t_data[:-1]))
        else:
            # At this point t_data is None and `fs` must be provided. Use an
            # explicit runtime check (raise) instead of `assert` so linters
            # and optimized Python runs don't skip the check.
            if fs is None:
                msg = (
                    "Sampling rate (fs) must be provided when t_data is None."
                )
                raise ValueError(msg)
            # Use numpy arithmetic for efficiency and to produce float times
            t_data = np.arange(n_samp) / float(fs)

        # Store the signal data, time axis, and parameters
        # Signal storage: values can be a single ndarray (signal) or a
        # tuple of two ndarrays for confidence-interval data (lower, upper).
        self._y_data = {
            "raw": y_raw,
        }
        self.t_data = t_data
        self.param["n_samp"] = n_samp
        self.param["fs"] = fs
        self.label = label or ""
        self.y_units = units or "?"

    def __getattr__(self, item: str) -> Any:  # noqa: ANN401
        """Support deprecated attribute access, with a ``FutureWarning``.

        ``ts.y_<name>`` returns ``ts["<name>"]``, ``ts.<peak set>`` returns
        ``ts.peaks["<peak set>"]`` and ``ts.<param>`` returns
        ``ts.param["<param>"]``.
        """
        default_y_data = ["raw", "filt", "clean", "env", "env_ci", "baseline"]
        if item.replace("y_", "") in default_y_data:
            key = item.replace("y_", "")
            msg = (
                f"The attribute y_{key} is deprecated to allow for more, "
                "and custom, signal types. Use "
                f'{self.__class__.__name__}["{key}"] instead.'
            )
            warnings.warn(
                msg,
                FutureWarning,
            )
            return self._y_data.get(key)
        if item in self.peaks:
            msg = (
                f"The attribute {item} is deprecated to allow for multiple "
                f'peak sets. Use self.peaks["{item}"] instead.'
            )
            warnings.warn(
                msg,
                FutureWarning,
            )
            return self.peaks[item]
        if item in self.param:
            msg = (
                f"The attribute {item} is deprecated to allow for more "
                f'parameters. Use self.param["{item}"] instead.'
            )
            warnings.warn(
                msg,
                FutureWarning,
            )
            return self.param[item]
        # `__getattr__` is only called when normal attribute lookup fails.
        # The correct behavior is to raise `AttributeError` to signal the
        # attribute does not exist (rather than calling `object.__getattr__`,
        # which doesn't exist and confuses static analyzers).
        raise AttributeError(item)

    def __getitem__(
        self, key: str
    ) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return a stored signal by name.

        Parameters
        ----------
        key : str
            Signal name, e.g. ``"raw"``, ``"filt"``, ``"clean"``,
            ``"env"``, ``"env_ci"``, ``"baseline"``, or a custom name.

        Returns
        -------
        NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]
            The signal, or ``(lower, upper)`` for confidence intervals.

        Raises
        ------
        KeyError
            If no signal with that name is stored.
        """
        return self._y_data[key]

    def __setitem__(
        self,
        key: str,
        value: NDArray[np.float64]
        | tuple[NDArray[np.float64], NDArray[np.float64]],
    ):
        """Store a signal by name, replacing any existing one.

        Parameters
        ----------
        key : str
            Signal name, e.g. ``"filt"`` or a custom name.
        value : NDArray[np.float64] | tuple[NDArray, NDArray]
            The signal, same length as ``t_data``, or ``(lower, upper)``
            for confidence intervals.
        """
        self._y_data[key] = value

    def __iter__(self):
        """Iterate over the names of the stored signals."""
        return iter(self._y_data)

    @property
    def y_data(self) -> dict[str, NDArray[np.float64]]:
        """Stored default signals, excluding confidence intervals.

        Only the default names (``"raw"``, ``"filt"``, ``"clean"``,
        ``"env"``, ``"baseline"``) are included; custom names are not.
        """
        return {
            field: np.asarray(self._y_data[field])
            for field in self._data_fields
            if field in self._y_data
            and isinstance(self._y_data[field], np.ndarray)
        }

    def signal_type_data(
        self, signal_type: str | None = None
    ) -> NDArray[np.float64]:
        """Return most processed data of the requested signal type.

        Automatically select the most advanced data type eligible for a
        subprocess ("env" {=envelope} > "clean" > "filt" > "raw").


        Parameters
        ----------
        signal_type : str | None, optional
            Signal name. Default is None, the most processed signal.

        Returns
        -------
        NDArray[np.float64]
            The selected signal.

        Raises
        ------
        KeyError
            If ``"env"`` or a custom signal is requested but not stored.
        """
        # Use direct dict access for the raw signal since `self.__getitem__`
        # can return `None` (static checkers complain about `.shape` on None).

        y_data = np.zeros(
            self._y_data["raw"].shape
            if isinstance(self._y_data["raw"], np.ndarray)
            else (0,)
        )
        res_order = ["env", "clean", "filt", "raw"]
        if signal_type == "env":
            if "env" in self._y_data:
                y_data = self._y_data["env"]
            else:
                msg = "No envelope defined for this signal."
                raise KeyError(msg)
        elif signal_type is None or signal_type in res_order:
            # If the signal type is one of the resolution order, find the data
            # or its next best option
            search_signal_type = signal_type or "env"
            start_idx = res_order.index(search_signal_type)
            _res_order = res_order[start_idx:]
            for idx, option in enumerate(_res_order):
                if option in self._y_data:
                    y_data = self._y_data[option]
                    find_idx = idx
                    break
            else:
                msg = (
                    f"Invalid signal type: {signal_type}, or no data "
                    f"available for {signal_type}."
                )
                raise KeyError(msg)
            if signal_type is not None and find_idx > 0:
                msg = (
                    f"Warning: No {signal_type} data available,",
                    "using raw data instead.",
                )
                warnings.warn("\n".join(msg))
        # If the signal type is not in the resolution order, find the data
        # or its next best option
        elif signal_type in self._y_data:
            y_data = self._y_data[signal_type]
        else:
            msg_0 = f"Invalid signal type: {signal_type}"
            raise KeyError(msg_0)
        return np.asarray(y_data)

    def filter_emg(
        self,
        signal_io: tuple[str, str] = ("raw", "filt"),
        hp_cf: float = 20.0,
        lp_cf: float = 500.0,
        order: int = 3,
        **kwargs,
    ) -> None:
        """Band-pass filter the EMG to remove baseline wander and noise.

        Uses the zero-phase Butterworth filter in
        :func:`resurfemg.preprocessing.filtering.emg_bandpass_butter`.

        Parameters
        ----------
        signal_io : tuple[str, str], optional
            Names of the input and output signals. Default is
            ``("raw", "filt")``.
        hp_cf : float, optional
            Lower cut-off frequency in Hz. Default is 20.
        lp_cf : float, optional
            Upper cut-off frequency in Hz. Default is 500.
        order : int, optional
            Butterworth filter order. Default is 3.
        **kwargs
            Deprecated: ``signal_type``, the input signal name.
        """
        if "signal_type" in kwargs:
            msg = (
                "The 'signal_type' argument is deprecated. Use 'signal_io' "
                "instead: signal_io = (`input_name`, `output_name`)."
            )

            warnings.warn(msg, FutureWarning)
            signal_io = (str(kwargs.get("signal_type", "raw")), "filt")
        y_data = self.signal_type_data(signal_type=signal_io[0])
        # Eliminate the baseline wander from the data using a band-pass filter
        self[signal_io[1]] = filt.emg_bandpass_butter(
            y_data,
            high_pass=hp_cf,
            low_pass=lp_cf,
            fs_emg=self.param["fs"],
            order=order,
        )

    def get_ecg_peaks(
        self,
        ecg_raw: NDArray[np.float64] | None = None,
        bp_filter: bool = True,
        overwrite: bool = True,
        name: str = "ecg",
    ) -> None:
        """Detect ECG R-peaks in a signal and store them as a PeaksSet.

        See preprocessing.ecg_removal submodule.

        The peaks are detected in the ``ecg_raw`` signal, if one is provided.
        Otherwise, it will use the raw signal of the TimeSeries, band-pass
        filtered from 1 Hz to 500 Hz (or 95 % of the Nyquist frequency).

        The detected peaks are stored in a :class:`PeaksSet` object in
        ``self.peaks[name]``.

        Parameters
        ----------
        ecg_raw : NDArray[np.float64] | None, optional
            ECG signal, same length as this TimeSeries. Default is None,
            which uses this channel's raw signal, band-pass filtered from
            1 Hz to 500 Hz (or 95 % of the Nyquist frequency).
        bp_filter : bool, optional
            If True, band-pass filter again inside the peak detection.
            Default is True.
        overwrite : bool, optional
            If True, replace an existing PeaksSet with the same name.
            Default is True.
        name : str, optional
            Name of the PeaksSet. Default is ``"ecg"``.

        Raises
        ------
        UserWarning
            If the PeaksSet exists and ``overwrite`` is False (raised as
            an exception).
        """
        if name in self.peaks and not overwrite:
            msg = "ECG peaks already detected. Use overwrite=True"
            raise UserWarning(msg)

        if ecg_raw is None:
            lp_cf = min(500.0, 0.95 * self.param["fs"] / 2)
            ecg_raw = cast(
                "np.ndarray",
                filt.emg_bandpass_butter(
                    self["raw"],
                    high_pass=1,
                    low_pass=lp_cf,
                    fs_emg=self.param["fs"],
                ),
            )

        ecg_peak_idxs = ecg_rm.detect_ecg_peaks(
            ecg_raw=ecg_raw,
            fs=self.param["fs"],
            bp_filter=bp_filter,
        )

        self.set_peaks(
            signal=ecg_raw,
            peak_idxs=ecg_peak_idxs,
            peak_set_name=name,
            overwrite=overwrite,
        )

    def gating(
        self,
        signal_io: tuple[str, str] = ("filt", "clean"),
        ecg_peakset_name: str = "ecg",
        gate_width_samples: int | None = None,
        fill_method: int = 3,
        **kwargs,
    ) -> None:
        """Remove ECG artifacts by gating around the ECG peaks.

        The peaks are taken from the PeaksSet stored in
        ``self.peaks[ecg_peakset_name]``, and they must be detected first with
        :meth:`get_ecg_peaks` or :meth:`set_peaks`.

        The cleaned signal is stored in ``self[signal_io[1]]``
        (default: ``self["clean"]``).

        This function wraps
        :func:`resurfemg.pipelines.ecg_removal.ecg_removal_gating` and
        :func:`resurfemg.preprocessing.ecg_removal.gating`, see the
        documentation there for details on the gating method and fill methods.


        Parameters
        ----------
        signal_io : tuple[str, str], optional
            Names of the input and output signals. Default is
            ``("filt", "clean")``.
        ecg_peakset_name : str, optional
            Name of the ECG PeaksSet. Default is ``"ecg"``.
        gate_width_samples : int | None, optional
            Gate width in samples. Default is None, which uses
            ``fs // 10`` (0.1 s).
        fill_method : int, optional
            How gated samples are filled: 0 zeros, 1 linear interpolation,
            2 mean of the neighbouring window, 3 local RMS (default).
        **kwargs
            Deprecated: ``signal_type``, ``ecg_peak_idxs``, ``ecg_raw``,
            ``bp_filter`` and ``overwrite``, which detect or set the ECG
            peaks first.

        Raises
        ------
        KeyError
            If the ECG PeaksSet does not exist.
        """
        if "signal_type" in kwargs:
            msg = (
                "The 'signal_type' argument is deprecated. Use 'signal_io' "
                "instead: signal_io = (`input_name`, `output_name`)."
            )
            warnings.warn(msg, FutureWarning)
            signal_io = (str(kwargs.get("signal_type", "env")), "filt")

        if any(
            key in kwargs
            for key in ["ecg_peak_idxs", "ecg_raw", "bp_filter", "overwrite"]
        ):
            msg = (
                'The kwargs "ecg_peak_idxs", "ecg_raw", "bp_filter" and '
                '"overwrite" will be removed in a future version of '
                "ReSurfEMG. ECG removal is being split into QRS detection "
                "(`get_ecg_peaks`) and ECG elimination (`gating` / "
                "`wavelet_denoising`). Alternatively, create an ECG peak set "
                "with `set_peaks` and use `gating` or `wavelet_denoising` "
                "directly."
            )
            warnings.warn(
                msg,
                FutureWarning,
            )
            ecg_peak_idxs = kwargs.get("ecg_peak_idxs")
            bp_filter = kwargs.get("bp_filter", True)
            overwrite = kwargs.get("overwrite", False)
            if ecg_peak_idxs is None:
                ecg_raw = kwargs.get("ecg_raw")
                self.get_ecg_peaks(
                    ecg_raw=ecg_raw,
                    bp_filter=bp_filter,
                    overwrite=overwrite,
                    name=ecg_peakset_name,
                )
            else:
                if ecg_peakset_name not in self.peaks and not overwrite:
                    msg = "ECG peaks already detected. Use overwrite=True"
                    raise UserWarning(msg)

                ecg_raw = kwargs.get(
                    "ecg_raw", self.signal_type_data(signal_type="raw")
                )
                self.set_peaks(
                    signal=ecg_raw,
                    peak_idxs=ecg_peak_idxs,
                    peak_set_name=ecg_peakset_name,
                    overwrite=overwrite,
                )
        if ecg_peakset_name not in self.peaks:
            msg = (
                f"Peakset {ecg_peakset_name} does not yet exist. First "
                "detect ECG peaks before using gating."
            )
            raise KeyError(msg)
        y_data = self.signal_type_data(signal_type=signal_io[0])
        ecg_peak_idxs = self.peaks[ecg_peakset_name]["peak_idx"]
        if gate_width_samples is None:
            gate_width_samples = self.param["fs"] // 10
        self[signal_io[1]] = ecg_removal_gating(
            y_data,
            ecg_peak_idxs,
            cast("int", gate_width_samples),
            ecg_shift=10,
            method=fill_method,
        )

    def wavelet_denoising(
        self,
        signal_io: tuple[str, str] = ("filt", "clean"),
        ecg_peakset_name: str = "ecg",
        n: int | None = None,
        fixed_threshold: float | None = None,
        **kwargs,
    ) -> None:
        """Remove ECG artifacts with stationary wavelet denoising.

        The peaks are taken from the PeaksSet stored in
        ``self.peaks[ecg_peakset_name]``, and they must be detected first with
        :meth:`get_ecg_peaks` or :meth:`set_peaks`.

        The cleaned signal is stored in ``self[signal_io[1]]``
        (default: ``self["clean"]``).

        This function applies
        :func:`resurfemg.preprocessing.ecg_removal.wavelet_denoising`, with
        hard thresholding and a Daubechies 2 wavelet. See the documentation
        there for details.

        Parameters
        ----------
        signal_io : tuple[str, str], optional
            Names of the input and output signals. Default is
            ``("filt", "clean")``.
        ecg_peakset_name : str, optional
            Name of the ECG PeaksSet. Default is ``"ecg"``.
        n : int | None, optional
            Number of decomposition levels. Default is None, which uses
            ``floor(log2(fs / 20))``.
        fixed_threshold : float | None, optional
            Threshold as a multiple of the estimated noise level. Default
            is None, which uses 4.5.
        **kwargs
            Deprecated: ``signal_type``, ``ecg_peak_idxs``, ``ecg_raw``,
            ``bp_filter`` and ``overwrite``, which detect or set the ECG
            peaks first.

        Raises
        ------
        KeyError
            If the ECG PeaksSet does not exist.
        ValueError
            If the sampling rate is not defined.
        """
        if "signal_type" in kwargs:
            msg = (
                "The 'signal_type' argument is deprecated. Use 'signal_io' "
                "instead: signal_io = (`input_name`, `output_name`)"
            )
            warnings.warn(
                msg,
                FutureWarning,
            )
            signal_io = (str(kwargs.get("signal_type", "env")), "filt")

        if any(
            key in kwargs
            for key in ["ecg_peak_idxs", "ecg_raw", "bp_filter", "overwrite"]
        ):
            msg = (
                'The kwargs "ecg_peak_idxs", "ecg_raw", "bp_filter" and '
                '"overwrite" will be removed in a future version of '
                "ReSurfEMG. ECG removal is being split into QRS detection "
                "(`get_ecg_peaks`) and ECG elimination (`gating` / "
                "`wavelet_denoising`). Alternatively, create an ECG peak set "
                "with `set_peaks` and use `gating` or `wavelet_denoising` "
                "directly."
            )
            warnings.warn(
                msg,
                FutureWarning,
            )
            ecg_peak_idxs = kwargs.get("ecg_peak_idxs")
            bp_filter = kwargs.get("bp_filter", True)
            overwrite = kwargs.get("overwrite", False)
            if ecg_peak_idxs is None:
                ecg_raw = kwargs.get("ecg_raw")
                self.get_ecg_peaks(
                    ecg_raw=ecg_raw,
                    bp_filter=bp_filter,
                    overwrite=overwrite,
                    name=ecg_peakset_name,
                )
            else:
                if ecg_peakset_name not in self.peaks and not overwrite:
                    msg = "ECG peaks already detected. Use overwrite=True"
                    raise UserWarning(msg)
                ecg_raw = kwargs.get(
                    "ecg_raw", self.signal_type_data(signal_type="raw")
                )
                self.set_peaks(
                    signal=ecg_raw,
                    peak_idxs=ecg_peak_idxs,
                    peak_set_name=ecg_peakset_name,
                    overwrite=overwrite,
                )
        if ecg_peakset_name not in self.peaks:
            msg = (
                f"ECG peakset {ecg_peakset_name} does not yet exist. First "
                "detect ECG peaks before using wavelet denoising."
            )
            raise KeyError(msg)
        y_data = self.signal_type_data(signal_type=signal_io[0])
        ecg_peak_idxs = self.peaks["ecg"]["peak_idx"]

        fs = self.param.get("fs")
        if fs is None:
            msg = "Sampling rate is not defined."
            raise ValueError(msg)

        if fixed_threshold is None:
            fixed_threshold = 4.5

        self[signal_io[1]], *_ = ecg_rm.wavelet_denoising(
            y_data,
            ecg_peak_idxs,
            fs=fs,
            hard_thresholding=True,
            n=int(np.log(fs / 20) // np.log(2)) if n is None else int(n),
            fixed_threshold=fixed_threshold,
            wavelet_type="db2",
        )

    def envelope(
        self,
        env_window: int | None = None,
        env_type: Literal["rms", "arv"] = "rms",
        signal_io: tuple[str, str] = ("clean", "env"),
        ci_alpha: float | None = None,
        **kwargs,
    ) -> None:
        """Compute the rolling RMS or ARV envelope.

        The envelope is stored in ``self[signal_io[1]]``
        (default: ``self["env"]``).
        If ``ci_alpha`` is not None, the confidence interval is stored as
        ``self[signal_io[1] + "_ci"]`` (default ``self["env_ci"]``).

        See :mod:`resurfemg.preprocessing.envelope` for details on the envelope
        computation and confidence interval.

        Parameters
        ----------
        env_window : int | None, optional
            Window length in samples. Default is None, which uses
            ``fs // 4`` (0.25 s).
        env_type : {"rms", "arv"}, optional
            Root-mean-square or average rectified value. Default is
            ``"rms"``.
        signal_io : tuple[str, str], optional
            Names of the input and output signals. Default is
            ``("clean", "env")``.
        ci_alpha : float | None, optional
            Significance level of the confidence interval, e.g. 0.05.
            Default is None, no confidence interval.
        **kwargs
            Deprecated: ``signal_type``, the input signal name.

        Raises
        ------
        ValueError
            If ``env_type`` is invalid, or ``env_window`` and the sampling
            rate are both undefined.
        """
        if "signal_type" in kwargs:
            msg = (
                "The 'signal_type' argument is deprecated. Use 'signal_io' "
                " instead: signal_io = (`input_name`, `output_name`)."
            )
            warnings.warn(
                msg,
                FutureWarning,
            )
            signal_io = (str(kwargs.get("signal_type", "env")), "env")
        if env_window is None:
            fs = self.param.get("fs")
            if fs is None:
                msg = "Envelope window and sampling rate are not defined."
                raise ValueError(msg)
            env_window = int(fs) // 4

        y_data = self.signal_type_data(signal_type=signal_io[0])
        if env_type == "rms" or env_type is None:
            self[signal_io[1]] = np.asarray(
                evl.full_rolling_rms(y_data, env_window)
            )
            if ci_alpha is not None:
                self[signal_io[1] + "_ci"] = evl.rolling_rms_ci(
                    y_data, env_window, alpha=ci_alpha
                )
        elif env_type == "arv":
            self[signal_io[1]] = np.asarray(
                evl.full_rolling_arv(y_data, env_window)
            )
            if ci_alpha is not None:
                self[signal_io[1] + "_ci"] = evl.rolling_arv_ci(
                    y_data, env_window, alpha=ci_alpha
                )
        else:
            msg = "Invalid envelope type"
            raise ValueError(msg)

    def baseline(
        self,
        percentile: int = 33,
        window_s: int | None = None,
        step_s: int | None = None,
        base_method: Literal[
            "default", "moving_baseline", "slopesum_baseline"
        ] = "default",
        signal_io: tuple[str | None, str] = ("env", "baseline"),
        augm_percentile: int = 25,
        ma_window: int | None = None,
        perc_window: int | None = None,
        **kwargs,
    ) -> None:
        """Derive the moving baseline of the provided signal.

        The computed baseline is stored in ``self[signal_io[1]]``
        (default: ``self["baseline"]``).

        See :mod:`resurfemg.postprocessing.baseline` for details on the
        baseline computation.

        Parameters
        ----------
        percentile : int, optional
            Percentile (0-100) of the moving baseline. Default is 33.
        window_s : int | None, optional
            Window length in samples. Default is None,
            which uses ``7.5 * fs`` (7.5 s).
        step_s : int | None, optional
            Step in samples. Default is None, which uses
            ``fs // 5`` (0.2 s).
        base_method : {"default", "moving_baseline", "slopesum_baseline"}
            Baseline method; ``"default"`` is ``"moving_baseline"``.
        signal_io : tuple[str | None, str], optional
            Names of the input and output signals; None as input uses
            ``"env"``. Default is ``("env", "baseline")``.
        augm_percentile : int, optional
            Percentile of the slope-sum baseline. Default is 25.
        ma_window : int | None, optional
            Derivative smoothing window in samples, for the slope-sum
            baseline. Default is None, ``fs // 2``.
        perc_window : int | None, optional
            Block length in samples, for the slope-sum baseline. Default is
            None, ``fs``.
        **kwargs
            ``omit_nan`` (bool) for the moving baseline. Deprecated:
            ``signal_type``, the input signal name.

        Raises
        ------
        ValueError
            If ``base_method`` is invalid.
        """
        if "signal_type" in kwargs:
            msg = (
                "The 'signal_type' argument is deprecated. Use 'signal_io'"
                "instead: signal_io = (`input_name`, `output_name`)."
            )
            warnings.warn(
                msg,
                FutureWarning,
            )
            signal_io = (str(kwargs.get("signal_type", "env")), "baseline")
        window_s = window_s or int(7.5 * self.param.get("fs", 1))
        step_s = int(step_s or self.param.get("fs", 5) // 5)
        if signal_io[0] is None:
            signal_io = ("env", "baseline")

        y_baseline_data = self.signal_type_data(signal_type=signal_io[0])
        if base_method in ("default", "moving_baseline"):
            omit_nan = kwargs.get("omit_nan", False)
            self[signal_io[1]] = bl.moving_baseline(
                y_baseline_data,
                window_s=window_s,
                step_s=step_s,
                set_percentile=percentile,
                omit_nan=omit_nan,
            )
        elif base_method == "slopesum_baseline":
            if "fs" not in self.param:
                msg = "Sampling rate is not defined."
                raise ValueError(msg)
            self[signal_io[1]], _, _, _ = bl.slopesum_baseline(
                y_baseline_data,
                window_s=window_s,
                step_s=step_s,
                fs=self.param["fs"],
                set_percentile=percentile,
                augm_percentile=augm_percentile,
                ma_window=ma_window,
                perc_window=perc_window,
            )
        else:
            msg = "Invalid method"
            raise ValueError(msg)

    def set_peaks(
        self,
        peak_idxs: ArrayLike,
        signal: NDArray[np.float64],
        peak_set_name: str,
        overwrite: bool = True,
    ) -> None:
        """Store peaks as a PeaksSet in ``self.peaks[peak_set_name]``.

        Parameters
        ----------
        peak_idxs : ArrayLike
            Sample indices of the peaks.
        signal : NDArray[np.float64]
            Signal the peaks belong to, same length as ``t_data``.
        peak_set_name : str
            Name of the PeaksSet.
        overwrite : bool, optional
            If True, replace an existing PeaksSet with the same name.
            Default is True.

        Raises
        ------
        UserWarning
            If the PeaksSet exists and ``overwrite`` is False (raised as
            an exception).
        """
        if peak_set_name in self.peaks and not overwrite:
            msg = "PeaksSet already exists. Use overwrite=True"
            raise UserWarning(msg)
        self.peaks[peak_set_name] = PeaksSet(
            peak_idxs=peak_idxs, t_data=self.t_data, signal=signal
        )

    def detect_emg_breaths(
        self,
        threshold: int = 0,
        prominence_factor: float = 0.5,
        min_peak_width_s: int | None = None,
        peak_set_name: str = "breaths",
        start_idx: int = 0,
        end_idx: int | None = None,
        overwrite: bool = True,
        signal_io: tuple[str, str] = ("env", "baseline"),
    ) -> None:
        """Detect breaths as peaks in the EMG envelope.

        Uses ``postprocessing.event_detection.detect_emg_breaths``
        on ``self[signal_io[0]][start_idx:end_idx]``. The peaks are stored
        as a PeaksSet on the envelope.

        If no baseline is available, a zero baseline is used (with a warning).

        Parameters
        ----------
        threshold : int, optional
            Minimum peak height of the envelope. Default is 0.
        prominence_factor : float, optional
            Minimum prominence, as a multiple of the sum of the 75th and
            50th percentiles of the envelope above baseline. Default is
            0.5.
        min_peak_width_s : int | None, optional
            Minimum peak width in samples. Default is
            None, which uses ``fs // 5`` (0.2 s).
        peak_set_name : str, optional
            Name of the PeaksSet. Default is ``"breaths"``.
        start_idx : int, optional
            First sample to search. Default is 0.
        end_idx : int | None, optional
            End of the search (exclusive). Default is None, the end of the
            signal.
        overwrite : bool, optional
            If True, replace an existing PeaksSet. Default is True.
        signal_io : tuple[str, str], optional
            Names of the envelope and baseline signals. Default is
            ``("env", "baseline")``.

        Raises
        ------
        ValueError
            If the envelope is missing or the indices are out of range.
        """
        if signal_io[0] not in self._y_data:
            msg = f"Envelope ({signal_io[0]}) not yet defined."
            raise ValueError(msg)

        signal = np.asarray(self[signal_io[0]])
        y_baseline = (
            np.asarray(self[signal_io[1]])
            if signal_io[1] in self._y_data
            else np.zeros(signal.shape)
        )
        if signal_io[1] not in self._y_data:
            msg = (
                f"Baseline ({signal_io[1]}) not yet defined. "
                "Peak detection relative to zero."
            )
            warnings.warn(msg)

        if (end_idx is not None and end_idx > len(signal)) or start_idx > len(
            signal
        ):
            msg = "Index out of range."
            raise ValueError(msg)

        end_idx = end_idx or len(signal)
        if end_idx < start_idx:
            msg = "End index smaller than start index."
            raise ValueError(msg)

        min_peak_width_s = int(min_peak_width_s or self.param["fs"] // 5)

        peak_idxs = evt.detect_emg_breaths(
            signal[start_idx:end_idx],
            y_baseline[start_idx:end_idx],
            threshold=threshold,
            prominence_factor=prominence_factor,
            min_peak_width_s=min_peak_width_s,
        )
        peak_idxs = np.asarray(peak_idxs) + start_idx
        self.set_peaks(
            peak_idxs=peak_idxs,
            signal=signal,
            peak_set_name=peak_set_name,
            overwrite=overwrite,
        )

    def link_peak_set(
        self,
        peak_set_name: str,
        t_reference_peaks: NDArray[np.float64],
        linked_peak_set_name: str | None = None,
        tolerance_s: float | None = None,
    ) -> None:
        """Link peaks in a PeaksSet to reference peak timings.

        For each reference time in the provided `t_reference_peaks` array of
        reference peak timings, the function selects the nearest peak in the
        ``self.peaks[peak_set_name]`` peakset.

        The selected peaks, including quality results, are stored as a new
        PeaksSet.

        See :func:`resurfemg.postprocessing.event_detection.find_linked_peaks`
        for details on the linking algorithm.


        Parameters
        ----------
        peak_set_name : str
            Name of the PeaksSet to select from.
        t_reference_peaks : NDArray[np.float64]
            Reference peak times in seconds, e.g. from another channel.
        linked_peak_set_name : str | None, optional
            Name of the new PeaksSet. Default is None, which uses
            ``peak_set_name + "_linked"``.
        tolerance_s : float | None, optional
            Maximum time difference in seconds. Default is None, no limit.

        Raises
        ------
        KeyError
            If ``peak_set_name`` does not exist.
        """
        if peak_set_name not in self.peaks:
            msg = "Non-existent PeaksSet key"
            raise KeyError(msg)

        peak_set = self.peaks[peak_set_name]
        linked_peak_set_name = (
            linked_peak_set_name or peak_set_name + "_linked"
        )
        t_peakset_peaks = peak_set["peak_idx"] / self.param["fs"]
        link_peak_nrs = evt.find_linked_peaks(
            t_reference_peaks, t_peakset_peaks, tolerance_s=tolerance_s
        )

        self.peaks[linked_peak_set_name] = PeaksSet(
            peak_set.signal, peak_set.t_data, peak_idxs=None
        )
        for attr in ["peak_df", "quality_values_df", "quality_outcomes_df"]:
            setattr(
                self.peaks[linked_peak_set_name],
                attr,
                getattr(peak_set, attr)
                .loc[link_peak_nrs]
                .reset_index(drop=True),
            )

    def calculate_time_products(
        self,
        peak_set_name: str,
        include_aub: bool = True,
        aub_window_s: int | None = None,
        aub_reference_signal: np.ndarray
        | tuple[np.ndarray, np.ndarray]
        | None = None,
        parameter_name: str | None = None,
        signal_io: tuple[str, ...] = ("baseline",),
    ) -> None:
        """Compute the time product of each peak in a PeaksSet.

        The time product is the area between the PeaksSet signal and the
        baseline from each start to end index (see
        :func:`resurfemg.postprocessing.features.time_product`).

        The results are stored under the column ``parameter_name`` in the
        ``peak_df`` DataFrame of the PeaksSet specified by ``peak_set_name``:
        `self.peaks[peak_set_name].peak_df[parameter_name]`.
        ``parameter_name`` defaults to ``"time_product"``.

        If ``include_aub`` is True, the area under the baseline is added and
        also stored in the ``AUB`` and ``aub_y_ref`` columns.

        Requires ``start_idx`` and ``end_idx`` columns, which can be added with
        :meth:`PeaksSet.detect_on_offset`.


        Parameters
        ----------
        peak_set_name : str
            Name of the PeaksSet.
        include_aub : bool, optional
            If True, add the area under the baseline. Default is True.
        aub_window_s : int | None, optional
            Samples on each side of the peak to search for the AUB
            reference level. Default is None, which uses
            ``5 * fs``.
        aub_reference_signal : ArrayLike | None, optional
            Signal in which to search for the AUB reference level. Default
            is None, the PeaksSet signal.
        parameter_name : str | None, optional
            Name of the output column. Default is None,
            ``"time_product"``.
        signal_io : tuple[str, ...], optional
            First element: name of the baseline signal. Default is
            ``("baseline",)``. Without a baseline, zero is used, with a
            warning, unless ``include_aub`` is True.

        Raises
        ------
        KeyError
            If the PeaksSet does not exist.
        ValueError
            If start and end indices are missing, or the baseline is
            missing while ``include_aub`` is True.
        """
        peak_set = self._check_peak_set(self.peaks.get(peak_set_name))
        baseline: np.ndarray

        if signal_io[0] not in self._y_data:
            if include_aub:
                msg_0 = (
                    "Baseline is not yet defined, but is required to "
                    "calculate the area under the baseline."
                )
                raise ValueError(msg_0)
            msg = (
                "Baseline is not yet defined. Calculating the time product "
                "with reference to 0."
            )
            warnings.warn(msg)
            baseline = np.zeros(peak_set.signal.shape)
        else:
            baseline = np.asarray(self[signal_io[0]])

        if (
            "start_idx" not in peak_set.peak_df
            or "end_idx" not in peak_set.peak_df
        ):
            msg_1 = "PeakSet does not contain start_idx and end_idx columns."
            raise ValueError(msg_1)

        time_products = feat.time_product(
            signal=peak_set.signal,
            fs=self.param["fs"],
            start_idxs=peak_set["start_idx"],
            end_idxs=peak_set["end_idx"],
            baseline=baseline,
        )

        if include_aub:
            aub_window_s = int(aub_window_s or 5 * self.param["fs"])
            aub_reference_signal = np.asarray(
                peak_set.signal
                if aub_reference_signal is None
                else aub_reference_signal
            )
            aub, y_refs = feat.area_under_baseline(
                signal=peak_set.signal,
                fs=self.param["fs"],
                start_idxs=peak_set["start_idx"],
                peak_idxs=peak_set["peak_idx"],
                end_idxs=peak_set["end_idx"],
                aub_window_s=aub_window_s,
                baseline=baseline,
                ref_signal=aub_reference_signal,
            )
            peak_set.peak_df["AUB"] = aub
            peak_set.peak_df["aub_y_ref"] = y_refs
            time_products += aub

        peak_set.peak_df[parameter_name or "time_product"] = time_products

    def test_emg_quality(
        self,
        peak_set_name: str,
        cutoff: dict[str, float] | Literal["tolerant", "strict"] | None = None,
        skip_tests: list[str] | None = None,
        parameter_names: dict[str, str] | None = None,
        verbose: bool = True,
    ) -> None:
        """Test the quality of detected EMG peaks.

        Runs ``data_classes_quality_assessment.test_emg_quality`` in
        :mod:`resurfemg.helper_functions`, following Warnaar et al. (2024);
        see the function's documentation for the tests, their requirements
        and the cut-off keys.

        Results are stored in the PeaksSet's ``quality_values_df`` and
        ``quality_outcomes_df``, and its ``valid`` column is updated.

        Parameters
        ----------
        peak_set_name : str
            Name of the PeaksSet to test.
        cutoff : dict[str, float] | {"tolerant", "strict"} | None, optional
            Cut-off values: a preset name or a dict, see
            the function above. Default is None, the tolerant preset.
        skip_tests : list[str] | None, optional
            Names of tests to skip. Default is None, run all.
        parameter_names : dict[str, str] | None, optional
            Custom names for the ECG PeaksSet, baseline signal and time
            product column. Default is None, the default names.
        verbose : bool, optional
            If True, print the test values and outcomes. Default is True.
        """
        data_qa.test_emg_quality(
            self, peak_set_name, cutoff, skip_tests, parameter_names, verbose
        )

    def test_pocc_quality(
        self,
        peak_set_name: str,
        cutoff: dict[str, float] | Literal["tolerant", "strict"] | None = None,
        skip_tests: list[str] | None = None,
        parameter_names: dict[str, str] | None = None,
        verbose: bool = True,
    ) -> None:
        """Test the quality of detected occlusion manoeuvres (Poccs).

        Runs ``data_classes_quality_assessment.test_pocc_quality`` in
        :mod:`resurfemg.helper_functions`, following Warnaar et al. (2024),
        on a Pocc PeaksSet in this ventilator pressure channel
        for details on the tests and their requirements.

        See the documentation for the function for the tests, their
        requirements and the cut-off keys.

        Results are stored in the PeaksSet's ``quality_values_df`` and
        ``quality_outcomes_df``, and its ``valid`` column is updated.

        Parameters
        ----------
        peak_set_name : str
            Name of the Pocc PeaksSet to test.
        cutoff : dict[str, float] | {"tolerant", "strict"} | None, optional
            Cut-off values: a preset name or a dict, see
            the function above. Default is None, the tolerant preset.
        skip_tests : list[str] | None, optional
            Names of tests to skip. Default is None, run all.
        parameter_names : dict[str, str] | None, optional
            Custom names for the ventilator breath PeaksSet and the time
            product column. Default is None, the default names.
        verbose : bool, optional
            If True, print the test values and outcomes. Default is True.
        """
        data_qa.test_pocc_quality(
            self, peak_set_name, cutoff, skip_tests, parameter_names, verbose
        )

    def test_linked_peak_sets(
        self,
        peak_set_name: str,
        linked_timeseries: TimeSeries,
        linked_peak_set_name: str,
        parameter_names: dict[str, str] | None = None,
        cutoff: dict[str, float] | Literal["tolerant", "strict"] | None = None,
        skip_tests: list[str] | None = None,
        verbose: bool = True,
    ) -> None:
        """Test a PeaksSet against a linked PeaksSet in another channel.

        Runs ``data_classes_quality_assessment.test_linked_peak_sets`` in
        :mod:`resurfemg.helper_functions`. The following checks are performed:

        - check the number of detected peaks against the respiratory rate of
        the linked channel
        - check the timing of each peak against the linked peak at the same
        position.

        Results are stored in the native PeaksSet's ``quality_values_df``
        and ``quality_outcomes_df``, and its ``valid`` column is updated.

        Parameters
        ----------
        peak_set_name : str
            Name of the PeaksSet to test.
        linked_timeseries : TimeSeries
            TimeSeries holding the linked PeaksSet.
        linked_peak_set_name : str
            Name of the linked PeaksSet in ``linked_timeseries.peaks``.
        parameter_names : dict[str, str] | None, optional
            Custom name for ``"rr"``, the respiratory rate in
            ``linked_timeseries.param``. Default is None, ``"rr"``.
        cutoff : dict[str, float] | {"tolerant", "strict"} | None, optional
            Cut-off values: a preset name or a dict, see
            the function above. Default is None, the tolerant preset.
        skip_tests : list[str] | None, optional
            Names of tests to skip. Default is None, run all.
        verbose : bool, optional
            If True, print the test values and outcomes. Default is True.
        """
        data_qa.test_linked_peak_sets(
            self,
            peak_set_name,
            linked_timeseries,
            linked_peak_set_name,
            parameter_names,
            cutoff,
            skip_tests,
            verbose,
        )

    def plot_full(
        self,
        axes: Axes | None = None,
        signal_io: tuple[str | None, ...] = (None,),
        colors: list[str] | None = None,
        baseline_bool: bool = True,
        plot_ci: bool = False,
        **kwargs,
    ) -> None:
        """Plot a signal over the full recording.

        By default the most advanced signal type
        (envelope > clean > filt > raw) is plotted in the provided colours.

        Parameters
        ----------
        axes : Axes | None, optional
            Axes to plot on. Default is None, a new figure.
        signal_io : tuple[str | None, ...], optional
            First element: name of the signal to plot. Default is
            ``(None,)``, the most processed signal available
            (``"env"`` > ``"clean"`` > ``"filt"`` > ``"raw"``).
        colors : list[str] | None, optional
            Colours of the signal and the baseline. Default is None,
            Matplotlib's tab colours.
        baseline_bool : bool, optional
            If True, also plot ``self["baseline"]``. Default is True.
        plot_ci : bool, optional
            If True, also plot ``self["env_ci"]``. Default is False.
        **kwargs
            Deprecated: ``signal_type``, the signal name.
        """
        # TODO: create custom error/warning classes to avoid repetition
        if "signal_type" in kwargs:
            msg = (
                "The 'signal_type' argument is deprecated. Use 'signal_io'"
                " instead: signal_io = (`input_name`,)."
            )
            warnings.warn(
                msg,
                FutureWarning,
            )
            signal_io = (str(kwargs.get("signal_type", "env")), "env")
        axis = axes if axes is not None else plt.subplots()[1]
        colors = (
            colors
            if colors is not None
            else ["tab:blue", "tab:orange", "tab:red", "tab:cyan", "tab:green"]
            # TODO: make the colors a constant in the class
        )

        y_data = self.signal_type_data(signal_type=signal_io[0])
        axis.grid(True)
        axis.plot(self.t_data, y_data, color=colors[0])
        axis.set_ylabel(self.label + " (" + self.y_units + ")")

        baseline = self._y_data.get("baseline")
        env_ci = self._y_data.get("env_ci")
        if (
            baseline_bool is True
            and baseline is not None
            and np.any(~np.isnan(baseline), axis=0)
        ):
            axis.plot(self.t_data, baseline, color=colors[1])
        if plot_ci and env_ci is not None:
            axis.fill_between(
                self.t_data,
                env_ci[0],
                env_ci[1],
                color=colors[0],
                alpha=0.5,
            )

    def plot_markers(
        self,
        peak_set_name: str,
        axes: Axes | NDArray[np.object_] | None = None,
        valid_only: bool = False,
        colors: str | list[str] | None = None,
        markers: str | list[str] | None = None,
    ) -> None:
        """Plot markers at the peaks and their start and end indices.

        Start and end markers are plotted only if the PeaksSet has
        ``start_idx`` and ``end_idx`` columns.

        Parameters
        ----------
        peak_set_name : str
            Name of the PeaksSet.
        axes : Axes | NDArray[np.object_] | None, optional
            One Axes, or one Axes per peak. With one Axes,
            all markers are plotted on it; with one per peak, each peak's
            markers go on its own Axes, e.g. from :meth:`plot_peaks`.
        valid_only : bool, optional
            If True, plot only peaks marked valid. Default is False.
        colors : str | list[str] | None, optional
            Colours of the peak, start and end markers; with fewer than
            three, the last one is repeated. Default is None, red.
        markers : str | list[str] | None, optional
            Marker styles, repeated like ``colors``. Default is None,
            ``"*"``.

        Raises
        ------
        KeyError
            If the PeaksSet does not exist.
        """

        def _get_color_marker(
            values: str | list[str] | None, default: str
        ) -> list[str]:
            if values is None:
                values = [default]
            elif isinstance(values, str):
                values = [values]
            return (values + [values[-1]] * 2)[:3]

        def _get_xy(
            column: str,
        ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
            if column not in peak_set.peak_df.columns:
                empty = np.array([], dtype=np.float64)
                return empty, empty.copy()

            idx = np.asarray(
                peak_set[column], dtype=np.intp
            )  # integer indices
            mask = np.asarray(valid, dtype=bool)  # boolean mask
            t = np.asarray(peak_set.t_data, dtype=np.float64)[idx][mask]
            y = np.asarray(peak_set.signal, dtype=np.float64)[idx][mask]
            return t, y

        if peak_set_name not in self.peaks:
            msg = "Non-existent PeaksSet key"
            raise KeyError(msg)

        peak_set = self.peaks[peak_set_name]
        valid = (
            peak_set["valid"]
            if valid_only and "valid" in peak_set.peak_df.columns
            else np.ones(len(peak_set["peak_idx"]), dtype=bool)
        )

        x_vals_peak, y_vals_peak = _get_xy("peak_idx")
        x_vals_start, y_vals_start = _get_xy("start_idx")
        x_vals_end, y_vals_end = _get_xy("end_idx")

        peak_color, start_color, end_color = _get_color_marker(
            colors, "tab:red"
        )
        peak_marker, start_marker, end_marker = _get_color_marker(markers, "*")
        axes_arr = np.atleast_1d(cast("Any", axes))
        if len(axes_arr) == 1 and len(x_vals_peak) > 1:
            axes_arr[0].plot(
                x_vals_peak,
                y_vals_peak,
                marker=peak_marker,
                color=peak_color,
                linestyle="None",
            )
            if x_vals_start is not None:
                axes_arr[0].plot(
                    x_vals_start,
                    y_vals_start,
                    marker=start_marker,
                    color=start_color,
                    linestyle="None",
                )
            if x_vals_end is not None:
                axes_arr[0].plot(
                    x_vals_end,
                    y_vals_end,
                    marker=end_marker,
                    color=end_color,
                    linestyle="None",
                )

        elif len(axes_arr) == len(peak_set["peak_idx"]):
            for axis, x_peak, y_peak, x_start, y_start, x_end, y_end in zip(
                axes_arr,
                x_vals_peak,
                y_vals_peak,
                x_vals_start,
                y_vals_start,
                x_vals_end,
                y_vals_end,
                strict=True,
            ):
                axis.plot(
                    x_peak,
                    y_peak,
                    marker=peak_marker,
                    color=peak_color,
                    linestyle="None",
                )
                if x_start is not None:
                    axis.plot(
                        x_start,
                        y_start,
                        marker=start_marker,
                        color=start_color,
                        linestyle="None",
                    )
                if x_end is not None:
                    axis.plot(
                        x_end,
                        y_end,
                        marker=end_marker,
                        color=end_color,
                        linestyle="None",
                    )

    def plot_peaks(
        self,
        peak_set_name: str,
        axes: Axes | NDArray[np.object_] | None = None,
        signal_io: tuple[str | None, ...] = (None,),
        margin_s: int | None = None,
        valid_only: bool = False,
        colors: list[str] | None = None,
        baseline_bool: bool = True,
        plot_ci: bool = False,
        **kwargs,
    ) -> None:
        """Plot each peak, from start to end index, on its own Axes.

        By default the most advanced signal type is plotted in the provided
        colours (envelope > clean > filt > raw).

        Requires ``start_idx`` and ``end_idx`` columns in the PeaksSet.

        Parameters
        ----------
        peak_set_name : str
            Name of the PeaksSet.
        axes : Axes | NDArray[np.object_] | None, optional
            One Axes per peak. Default is None, a new figure with one
            column per peak.
        signal_io : tuple[str | None, ...], optional
            First element: name of the signal to plot. Default is
            ``(None,)``, the PeaksSet signal.
        margin_s : int | None, optional
            Samples to show before and after each peak.
            Default is None, which uses ``fs // 2`` (0.5 s).
        valid_only : bool, optional
            If True, plot only peaks marked valid. Default is False.
        colors : list[str] | None, optional
            Colours of the signal and the baseline. Default is None,
            Matplotlib's tab colours.
        baseline_bool : bool, optional
            If True, also plot ``self["baseline"]``. Default is True.
        plot_ci : bool, optional
            If True, also plot ``self["env_ci"]``. Default is False.
        **kwargs
            Deprecated: ``signal_type``, the signal name.

        Raises
        ------
        KeyError
            If the PeaksSet does not exist.
        """
        if "signal_type" in kwargs:
            msg = (
                "The 'signal_type' argument is deprecated. Use 'signal_io'"
                " instead: signal_io = (`input_name`,)."
            )
            warnings.warn(
                msg,
                FutureWarning,
            )
            signal_io = (str(kwargs.get("signal_type", "env")),)
        peak_set = self._check_peak_set(self.peaks.get(peak_set_name))

        start_idxs, end_idxs = peak_set["start_idx"], peak_set["end_idx"]
        if valid_only and "valid" in peak_set.peak_df.columns:
            valid = int(peak_set["valid"])
            start_idxs, end_idxs = start_idxs[valid], end_idxs[valid]

        if axes is None:
            _, axes = plt.subplots(nrows=1, ncols=len(start_idxs), sharey=True)
        axes = np.asarray(np.atleast_1d(cast("Any", axes)), dtype=object)
        colors = (
            colors
            if colors is not None
            else ["tab:blue", "tab:orange", "tab:red", "tab:cyan", "tab:green"]
        )
        y_data = (
            peak_set.signal
            if signal_io[0] is None
            else self.signal_type_data(signal_type=signal_io[0])
        )
        m_s = margin_s if margin_s is not None else self.param["fs"] // 2
        ci = self._y_data.get("env_ci")
        baseline = self._y_data.get("baseline")
        for axis, x_start, x_end in zip(
            axes, start_idxs, end_idxs, strict=True
        ):
            s_start, s_end = max(0, x_start - m_s), max(0, x_end + m_s)
            axis.grid(True)
            axis.plot(
                self.t_data[s_start:s_end],
                y_data[s_start:s_end],
                color=colors[0],
            )
            if (
                baseline_bool
                and baseline is not None
                and np.any(~np.isnan(baseline), axis=0)
            ):
                axis.plot(
                    self.t_data[s_start:s_end],
                    baseline[s_start:s_end],
                    color=colors[1],
                )
            if plot_ci and ci is not None:
                axis.fill_between(
                    self.t_data[s_start:s_end],
                    ci[0][s_start:s_end],
                    ci[1][s_start:s_end],
                    color=colors[0],
                    alpha=0.5,
                )

        axes[0].set_ylabel(f"{self.label} ({self.y_units})")

    def plot_curve_fits(
        self,
        peak_set_name: str,
        axes: Axes | NDArray[np.object_] | None = None,
        valid_only: bool = False,
        colors: list[str] | None = None,
    ) -> None:
        """Plot the fitted bell curves of the peaks.

        Requires the ``bell_*`` columns stored by :meth:`test_emg_quality`
        (the ``curve_fit`` test).

        Parameters
        ----------
        peak_set_name : str
            Name of the PeaksSet.
        axes : Axes | NDArray[np.object_] | None, optional
            One Axes, or one Axes per peak.
        valid_only : bool, optional
            If True, plot only peaks marked valid. Default is False.
        colors : list[str] | None, optional
            The first colour is used for the curves. Default is None,
            green.

        Raises
        ------
        KeyError
            If the PeaksSet does not exist or lacks the fit parameters.
        """
        peak_set = self._check_peak_set(self.peaks.get(peak_set_name))

        axes = np.asarray(np.atleast_1d(cast("Any", axes)), dtype=object)
        required_params = ["y_min", "a", "b", "c"]
        missing_params = [
            param
            for param in required_params
            if f"bell_{param}" not in peak_set.peak_df.columns
        ]
        if missing_params:
            msg = (
                f"Missing parameters in PeaksSet: {', '.join(missing_params)}"
            )
            raise KeyError(msg)

        plot_peak_df = (
            peak_set.peak_df.loc[peak_set.peak_df["valid"]]
            if valid_only and "valid" in peak_set.peak_df.columns
            else peak_set.peak_df
        )
        color = (
            colors[0] if isinstance(colors, list) and colors else "tab:green"
        )

        for axis, (_, row) in zip(axes, plot_peak_df.iterrows(), strict=True):
            y_bell = mo.bell_curve(
                peak_set.t_data[row.start_idx : row.end_idx],
                a=row.bell_a,
                b=row.bell_b,
                c=row.bell_c,
            )
            axis.plot(
                peak_set.t_data[row.start_idx : row.end_idx],
                row.bell_y_min + y_bell,
                color=color,
            )

        if len(axes) > 1:
            for _, (axis, (_, row)) in enumerate(
                zip(axes, plot_peak_df.iterrows(), strict=True)
            ):
                y_bell = mo.bell_curve(
                    peak_set.t_data[row.start_idx : row.end_idx],
                    a=row.bell_a,
                    b=row.bell_b,
                    c=row.bell_c,
                )
                axis.plot(
                    peak_set.t_data[row.start_idx : row.end_idx],
                    row.bell_y_min + y_bell,
                    color=color,
                )
        else:
            for _, row in plot_peak_df.iterrows():
                y_bell = mo.bell_curve(
                    peak_set.t_data[row.start_idx : row.end_idx],
                    a=row.bell_a,
                    b=row.bell_b,
                    c=row.bell_c,
                )
                axes[0].plot(
                    peak_set.t_data[row.start_idx : row.end_idx],
                    row.bell_y_min + y_bell,
                    color=color,
                )

    def plot_aub(
        self,
        peak_set_name: str,
        axes: Axes | np.ndarray | None,
        signal_io: tuple[str, ...] | None = None,
        valid_only: bool = False,
        colors: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Outline the area under the baseline (AUB) of each peak.

        Draws the AUB reference level from start to end index, and vertical
        lines from the signal to that level. Requires the ``aub_y_ref``
        column stored by :meth:`calculate_time_products`.

        Parameters
        ----------
        peak_set_name : str
            Name of the PeaksSet.
        axes : Axes | NDArray[np.object_]
            One Axes, or one Axes per peak.
        signal_io : tuple[str | None, ...] | None, optional
            First element: name of the signal the vertical lines start
            from; None uses the PeaksSet signal. Required unless the
            deprecated ``signal_type`` is given.
        valid_only : bool, optional
            If True, plot only peaks marked valid. Default is False.
        colors : list[str] | None, optional
            The first colour is used. Default is None, cyan.
        **kwargs
            Deprecated: ``signal_type``, the signal name.

        Raises
        ------
        KeyError
            If the PeaksSet does not exist or the AUB was not computed.
        ValueError
            If ``signal_io`` is not given.
        """
        if "signal_type" in kwargs:
            msg = (
                "The 'signal_type' argument is deprecated. Use 'signal_io'"
                " instead: signal_io = (`input_name`,)."
            )
            warnings.warn(
                msg,
                FutureWarning,
            )
            signal_io = (str(kwargs.get("signal_type", "env")),)
        elif signal_io is None:
            msg = "Signal type not provided. Use signal_io."
            raise ValueError(msg)
        peak_set = self._check_peak_set(self.peaks.get(peak_set_name))

        axes = np.asarray(np.atleast_1d(cast("Any", axes)))

        if "aub_y_ref" not in peak_set.peak_df.columns:
            msg = (
                "aub_y_ref not included in PeaksSet: the area under the "
                "baseline has not been evaluated yet."
            )
            raise KeyError(msg)

        y_data = (
            peak_set.signal
            if signal_io[0] is None
            else self.signal_type_data(signal_type=signal_io[0])
        )

        plot_peak_df = (
            peak_set.peak_df.loc[peak_set.peak_df["valid"]]
            if valid_only and "valid" in peak_set.peak_df.columns
            else peak_set.peak_df
        )

        color = (
            colors
            if isinstance(colors, str)
            else colors[0]
            if isinstance(colors, list) and colors
            else "tab:cyan"
        )

        if len(axes) > 1:
            for _, (axis, (_, row)) in enumerate(
                zip(axes, plot_peak_df.iterrows(), strict=True)
            ):
                axis.plot(
                    peak_set.t_data[[row.start_idx, row.end_idx]],
                    [row.aub_y_ref, row.aub_y_ref],
                    color=color,
                )
                axis.plot(
                    peak_set.t_data[[row.start_idx, row.start_idx]],
                    [y_data[row.start_idx], row.aub_y_ref],
                    color=color,
                )
                axis.plot(
                    peak_set.t_data[[row.end_idx, row.end_idx]],
                    [y_data[row.end_idx], row.aub_y_ref],
                    color=color,
                )
        else:
            for _, row in plot_peak_df.iterrows():
                axes[0].plot(
                    peak_set.t_data[[row.start_idx, row.end_idx]],
                    [row.aub_y_ref, row.aub_y_ref],
                    color=color,
                )
                axes[0].plot(
                    peak_set.t_data[[row.start_idx, row.start_idx]],
                    [y_data[row.start_idx], row.aub_y_ref],
                    color=color,
                )
                axes[0].plot(
                    peak_set.t_data[[row.end_idx, row.end_idx]],
                    [y_data[row.end_idx], row.aub_y_ref],
                    color=color,
                )

    def _check_peak_set(self, peak_set: PeaksSet | None) -> PeaksSet:
        """Return ``peak_set`` if it is a non-empty PeaksSet.

        Parameters
        ----------
        peak_set : PeaksSet | None
            Result of ``self.peaks.get(name)``.

        Returns
        -------
        PeaksSet
            The same PeaksSet.

        Raises
        ------
        KeyError
            If ``peak_set`` is None (the name does not exist).
        TypeError
            If ``peak_set`` is not a PeaksSet.
        Warning
            If the PeaksSet has no peaks (raised as an exception).
        """
        if peak_set is None:
            msg = "Non-existent PeaksSet key"
            raise KeyError(msg)
        if not isinstance(peak_set, PeaksSet):
            msg = "Object under provided key is not a PeaksSet"
            raise TypeError(msg)
        if peak_set.peak_df.empty:
            msg = "PeaksSet is empty"
            raise Warning(msg)
        return peak_set


def get_args(function_name: str) -> Mapping[str, Parameter]:
    """Return the parameters of a TimeSeries method, by name."""
    function = getattr(TimeSeries, function_name)
    return inspect.signature(function).parameters


def get_returns(function_name: str) -> Any:  # noqa: ANN401
    """Return the return annotation of a TimeSeries method, by name."""
    function = getattr(TimeSeries, function_name)
    return inspect.signature(function).return_annotation


def get_docstring(function_name: str) -> str | None:
    """Return the docstring of a TimeSeries method, by name."""
    function = getattr(TimeSeries, function_name)
    return function.__doc__


class TimeSeriesGroup:
    """Data class to store, process, and plot time series data.

    TimeSeriesGroup is a collection of TimeSeries objects, each representing
    the data for a single channel.
    The TimeSeries objects in a TimeSeriesGroup can be indexed by index number
    or channel label (``group[0]``, ``group["EMGdi"]``).

    The TimeSeries methods in TimeSeriesGroup._available_methods can be run on
    a subset of the channels by passing the channel indices or labels, or on
    all channels by default.

    Parameters
    ----------
    y_raw : ArrayLike
        Raw signals, 1-D or 2-D. A 2-D array is oriented so that the
        shorter dimension is channels.
    t_data : ArrayLike | None, optional
        Time axis in seconds. Default is None, which builds it from
        ``fs``.
    fs : int | None, optional
        Sampling rate in Hz. Default is None, which derives it from
        ``t_data``.
    labels : list[str] | None, optional
        One label per channel. Default is None, no labels.
    units : list[str] | None, optional
        One unit per channel. Default is None, ``"N/A"``.

    Attributes
    ----------
    channels : list[TimeSeries]
        One TimeSeries per channel.
    param : dict[str, int]
        ``"fs"``, ``"n_samp"`` and ``"n_channel"``.
    labels : list[str | None]
        Channel labels.
    y_units : list[str]
        Channel units.

    Raises
    ------
    ValueError
        If the data has more than 2 dimensions, neither ``t_data`` nor
        ``fs`` is given, or ``labels`` or ``units`` has the wrong length.
    """

    _available_methods: ClassVar[list[str]] = [
        "envelope",
        "baseline",
        "plot_full",
        "plot_peaks",
        "plot_markers",
        "set_peaks",
    ]

    @staticmethod
    def _resolve_dims(
        y_raw: ArrayLike,
    ) -> tuple[NDArray[np.float64], int, int]:
        """Orient the raw data as ``(n_channel, n_samp)``.

        Parameters
        ----------
        y_raw : ArrayLike
            1-D or 2-D raw data.

        Returns
        -------
        arr : NDArray[np.float64]
            Reshaped data array with shape (n_channel, n_samp).
        n_samp : int
            Number of samples in the data.
        n_channel : int
            Number of channels in the data.

        """
        arr = np.array(y_raw, dtype=np.float64)
        data_shape = list(arr.shape)
        if len(data_shape) == 1:
            n_samp, n_channel = len(arr), 1
            arr = arr.reshape((1, n_samp))
        elif len(data_shape) == 2:  # noqa: PLR2004
            n_samp = data_shape[int(np.argmax(data_shape))]
            n_channel = data_shape[int(np.argmin(data_shape))]
            arr = arr if np.argmin(data_shape) == 0 else arr.T
        else:
            msg = "Invalid data dimensions"
            raise ValueError(msg)
        return arr, n_samp, n_channel

    @staticmethod
    def _resolve_time(
        t_data: ArrayLike | None, fs: int | None, n_samp: int
    ) -> tuple[NDArray[np.float64], int]:
        """Resolve the provided time axis and sampling rate.

        Parameters
        ----------
        t_data : ArrayLike or None
            The time axis data. If None, it will be generated from the sampling
            rate and number of samples.
        fs : int or None
            The sampling rate in Hz. If None, it will be inferred from the
            time axis data.
        n_samp : int
            The number of samples in the data.

        Returns
        -------
        t_arr : NDArray[np.float64]
            The resolved time axis data.
        fs : int
            The resolved sampling rate.

        """
        if t_data is None and fs is None:
            msg = (
                "Either time data (t_data) or sampling rate (fs) must be "
                "provided."
            )
            raise ValueError(msg)
        if t_data is not None:
            t_arr = np.asarray(t_data, dtype=np.float64)
            if t_arr.ndim > 1:
                msg = "Invalid time data dimensions"
                raise ValueError(msg)
            if fs is None:
                fs = int(1 / (t_arr[1:] - t_arr[:-1]))
            return t_arr, fs
        if fs is None:
            msg = "Sampling rate (fs) must be provided when t_data is None."
            raise ValueError(msg)
        return np.arange(n_samp) / float(fs), fs

    @staticmethod
    def _resolve_labels_units(
        labels: list[str] | None, units: list[str] | None, n_channel: int
    ) -> tuple[list, list]:
        """Resolve the labels and units for the provided channels.

        Parameters
        ----------
        labels : list[str] | None
            The labels for the channels.
            If None, default labels will be generated.
        units : list[str] | None
            The units for the channels.
            If None, default units will be generated.
        n_channel : int
            The number of channels.

        Returns
        -------
        out_labels : list
            The resolved labels for the channels.
        out_units : list
            The resolved units for the channels.

        """
        if labels is None:
            out_labels = n_channel * [None]
        elif len(labels) != n_channel:
            msg = (
                "Number of labels does not match the number of data channels."
            )
            raise ValueError(msg)
        else:
            out_labels = labels
        if units is None:
            out_units = n_channel * ["N/A"]
        elif len(units) != n_channel:
            msg = "Number of units does not match the number of data channels."
            raise ValueError(msg)
        else:
            out_units = units
        return out_labels, out_units

    def _resolve_channels(
        self,
        channels: CHANNEL_TYPE,
        *,
        default: list | None = None,
    ) -> list:
        """Normalize a channel specifier into a list of validated keys.

        Parameters
        ----------
        channels : int | str | list | NDArray | None
            A single channel key (int or str), a list/array of
            keys, or None. When None, ``default`` is used; if ``default``
            is also None, all channels are selected.
        default : list | None, optional
            Channel keys to fall back to when ``channels`` is None.

        Returns
        -------
        list
            Validated channel keys.

        Raises
        ------
        ValueError
            If ``channels`` has an unsupported type or contains a key that
            is not a valid channel.
        """
        keys: list[int | str]
        if channels is None:
            if default is None:
                # all channels are valid by construction; skip per-key checks
                return list(range(self.param["n_channel"]))
            keys = list(default)
        elif isinstance(channels, np.integer):
            keys = [int(channels)]
        elif isinstance(channels, (int, str)):
            keys = [channels]
        elif isinstance(channels, np.ndarray):
            keys = channels.tolist()
        elif isinstance(channels, list):
            keys = list(channels)
        else:
            msg = "channels must be an int, str, list, array, or None"
            raise ValueError(msg)
        key = ""
        try:
            for key in keys:
                self[key]
        except (KeyError, IndexError) as e:
            msg = f"{key!r} is not a valid channel."
            raise ValueError(msg) from e
        return keys

    if TYPE_CHECKING:
        # @functools.wraps(TimeSeries.envelope)
        def envelope(
            self,
            *,
            channel_idxs: list[int] | NDArray[np.integer] | None = None,
            env_window: int | None = None,
            env_type: str | None = None,
            signal_io: tuple[str, str] = ("clean", "env"),
            ci_alpha: float | None = None,
            **kwargs,
        ) -> None:
            """Run :meth:`TimeSeries.envelope` per selected channel.

            ``channel_idxs`` selects channels by index (all if None); the
            other arguments are passed on unchanged.
            """

        def baseline(
            self,
            *,
            channel_idxs: list[int] | np.ndarray | None = None,
            percentile: int = 33,
            window_s: int | None = None,
            step_s: int | None = None,
            base_method: str = "default",
            signal_io: tuple[str | None, str] = (None, "baseline"),
            augm_percentile: int = 25,
            ma_window: int | None = None,
            perc_window: int | None = None,
            **kwargs,
        ) -> None:
            """Calculate the baseline of the indicated channels.

            Run :meth:`TimeSeries.baseline` per selected channel.

            ``channel_idxs`` selects channels by index (all if None); the
            other arguments are passed on unchanged.
            """

        ...

        def plot_full(
            self,
            *,
            channel_idxs: list[int] | np.ndarray | None = None,
            axes: Axes | np.ndarray | None = None,
            signal_io: tuple[str | None, ...] = (None,),
            colors: list[str] | None = None,
            baseline_bool: bool = True,
            plot_ci: bool = False,
            **kwargs,
        ) -> None:
            """Plot the indicated channels in the provided axes.

            Run :meth:`TimeSeries.plot_full` per selected channel.

            ``channel_idxs`` selects channels by index (all if None); the
            other arguments are passed on unchanged.
            """

        ...

        def plot_peaks(
            self,
            *,
            channel_idxs: list[int] | np.ndarray | None = None,
            peak_set_name: str,
            axes: Axes | np.ndarray | None = None,
            signal_io: tuple[str | None, ...] = (None,),
            margin_s: int | None = None,
            valid_only: bool = False,
            colors: list[str] | None = None,
            baseline_bool: bool = True,
            plot_ci: bool = False,
            **kwargs,
        ) -> None:
            """Plot peak windows for the indicated channels.

            Run :meth:`TimeSeries.plot_peaks` per selected channel.

            ``channel_idxs`` selects channels by index (all if None); the
            other arguments are passed on unchanged.
            """

        ...

        def plot_markers(
            self,
            *,
            channel_idxs: list[int] | np.ndarray | None = None,
            peak_set_name: str,
            axes: Axes | np.ndarray | None = None,
            valid_only: bool = False,
            colors: str | list[str] | None = None,
            markers: str | list[str] | None = None,
        ) -> None:
            """Plot peak markers for the indicated channels.

            Run :meth:`TimeSeries.plot_markers` per selected channel.

            ``channel_idxs`` selects channels by index (all if None); the
            other arguments are passed on unchanged.
            """

        ...

        def set_peaks(
            self,
            *,
            channel_idxs: list[int] | np.ndarray | None = None,
            peak_idxs: np.ndarray,
            signal: np.ndarray | None,
            peak_set_name: str,
            overwrite: bool = True,
        ) -> None:
            """Store a PeaksSet on the indicated channels.

            Run :meth:`TimeSeries.set_peaks` per selected channel.

            ``channel_idxs`` selects channels by index (all if None); the
            other arguments are passed on unchanged.
            """

        ...

    def __init__(
        self,
        y_raw: np.ndarray,
        t_data: np.ndarray | None = None,
        fs: int | None = None,
        labels: list[str] | None = None,
        units: list[str] | None = None,
    ) -> None:
        """Split the data into one TimeSeries per channel.

        See the class docstring for parameters and raised exceptions.
        """
        self.channels = []
        self.fs: int
        y_raw, n_samp, n_channel = self._resolve_dims(y_raw)
        t_data, self.fs = self._resolve_time(t_data, fs, n_samp)
        self.param = {"fs": self.fs, "n_samp": n_samp, "n_channel": n_channel}
        self.labels, self.y_units = self._resolve_labels_units(
            labels, units, n_channel
        )
        for idx in range(n_channel):
            self.channels.append(
                TimeSeries(
                    y_raw=y_raw[idx, :],
                    t_data=t_data,
                    fs=self.fs,
                    label=self.labels[idx],
                    units=self.y_units[idx],
                )
            )

    @classmethod
    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        for method_name in cls._available_methods:
            if method_name not in cls.__dict__:
                source: Callable[..., Any] | None = getattr(
                    TimeSeries, method_name, None
                )
                if source is None:
                    msg = (
                        f"Method {method_name} not found in TimeSeries class."
                    )
                    raise AttributeError(msg)

                @functools.wraps(source)
                def make_wrapper(
                    name: str, src: Callable[..., Any] | None
                ) -> Callable[..., None]:
                    def wrapper(
                        self: TimeSeriesGroup,
                        *,
                        channel_idxs: list[int] | np.ndarray | None = None,
                        **kw,
                    ) -> None:
                        return self._run_wrapper(
                            name, channel_idxs=channel_idxs, **kw
                        )

                    if src is not None:
                        functools.update_wrapper(wrapper, src)
                        sig = inspect.signature(src)
                        params = list(sig.parameters.values())
                        channel_idxs_param = inspect.Parameter(
                            "channel_idxs",
                            inspect.Parameter.KEYWORD_ONLY,
                            default=None,
                        )
                        kwarg_index = next(
                            (
                                idx
                                for idx, param in enumerate(params)
                                if param.kind is inspect.Parameter.VAR_KEYWORD
                            ),
                            len(params),
                        )
                        params.insert(
                            kwarg_index,
                            channel_idxs_param,
                        )
                        wrapper.__signature__ = sig.replace(  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]
                            parameters=params
                        )
                    return wrapper

                setattr(cls, method_name, make_wrapper(method_name, source))

    def __getitem__(self, key: int | np.integer | str) -> TimeSeries:
        """Return a channel by index or label.

        Parameters
        ----------
        key : int | np.integer | str
            Channel index, or channel label.

        Returns
        -------
        TimeSeries
            The channel.

        Raises
        ------
        KeyError
            If no channel has the label.
        IndexError
            If the index is out of range.
        ValueError
            If ``key`` is not an int or str.
        """
        if isinstance(key, (int, np.integer)):
            return self.channels[int(key)]
        if isinstance(key, str):
            for channel in self.channels:
                if channel.label == key:
                    return channel
            msg = "Channel not found"
            raise KeyError(msg)
        msg = "Invalid key type"
        raise ValueError(msg)

    def __iter__(self):
        return iter(self.channels)

    def to_numpy(
        self,
        channel_idxs: int | np.ndarray | None = None,
        signal_io: tuple = (None,),
    ) -> np.ndarray:
        """Stack one signal of the selected channels into an array.

        The output is a 2D array with the shape (n_channels, n_samples).
        The signal type is determined by the signal_io parameter.
        If signal_io is (None,), the most advanced signal type is used
        (envelope > clean > filt > raw).


        Parameters
        ----------
        channel_idxs : int | NDArray | None, optional
            Channel indices. Default is None, all channels.
        signal_io : tuple, optional
            First element: name of the signal, see
            :meth:`TimeSeries.signal_type_data`. Default is ``(None,)``,
            the most processed signal of each channel.

        Returns
        -------
        NDArray
            Array of shape ``(n_channels, n_samples)``.
        """
        if channel_idxs is None:
            channel_idxs = np.arange(self.param["n_channel"])
        elif isinstance(channel_idxs, int):
            channel_idxs = np.array([channel_idxs])
        return np.array(
            [
                self.channels[idx].signal_type_data(signal_io[0])
                for idx in np.asarray(channel_idxs)
            ]
        )

    @staticmethod
    def _check_plot_kwargs(
        method: str, channel_idxs: np.ndarray, kwargs: dict
    ) -> None:
        """Check, and if missing create, the axes for a ``plot_*`` method.

        Creates one row of axes per channel if ``kwargs`` has no ``axes``,
        and updates ``kwargs`` in place.

        Parameters
        ----------
        method : str
            Name of the plot method.
        channel_idxs : np.ndarray
            Selected channel indices.
        kwargs : dict
            Keyword arguments for the plot method.

        Raises
        ------
        ValueError
            If there are fewer axes rows than channels, or a peak plot has
            no ``peak_set_name``.
        """
        if "axes" not in kwargs:
            _, kwargs["axes"] = plt.subplots(
                nrows=len(channel_idxs), ncols=1, figsize=(10, 6), sharex=True
            )

        if method == "plot_full":
            kwargs["axes"] = np.atleast_1d(kwargs["axes"])
            if len(channel_idxs) > len(kwargs["axes"]):
                msg = (
                    "Provided axes have not enough rows for all channels to "
                    "plot."
                )
                raise ValueError(msg)
            if len(channel_idxs) < len(kwargs["axes"]):
                warnings.warn("More axes provided than channels to plot.")

        elif method in ["plot_peaks", "plot_markers"]:
            kwargs["axes"] = np.atleast_2d(kwargs["axes"])
            if max(kwargs["axes"].shape) < len(channel_idxs):
                msg = (
                    "Provided axes have not enough rows for all channels to "
                    "plot."
                )
                raise ValueError(msg)
            if "peak_set_name" not in kwargs:
                msg = "No peak_set_name provided."
                raise ValueError(msg)

    def _check_channel_idxs(
        self, channel_idxs: list[int] | np.ndarray | None
    ) -> np.ndarray:
        return np.asarray(self._resolve_channels(channel_idxs))

    def _run_wrapper(
        self,
        method: str,
        channel_idxs: list[int] | np.ndarray | None = None,
        **kwargs,
    ) -> None:
        if method not in self._available_methods:
            msg = "Invalid method"
            raise ValueError(msg)
        channel_idxs = self._check_channel_idxs(channel_idxs)

        # only plot checks remain here
        if method.startswith("plot_"):
            self._check_plot_kwargs(method, channel_idxs, kwargs)
        elif isinstance(self, EmgDataGroup):
            if method in ["gating", "wavelet_denoising"]:
                self._check_ecg_future_warning(channel_idxs, kwargs)
            elif method == "get_ecg_peaks":
                self._resolve_ecg_source(kwargs)

        _kwargs = kwargs.copy()
        for idx, channel_idx in enumerate(channel_idxs):
            if method.startswith("plot_"):
                if method in ["plot_peaks", "plot_markers"]:
                    _kwargs["axes"] = kwargs["axes"][idx, :]
                else:
                    _kwargs["axes"] = kwargs["axes"][idx]
            getattr(self.channels[channel_idx], method)(**_kwargs)

    def run(
        self,
        method: str,
        channel_idxs: list[int] | np.ndarray | None = None,
        **kwargs,
    ) -> None:
        """Run a TimeSeries method on the selected channels (deprecated).

        Use ``group.<method>(channel_idxs=..., **kwargs)`` instead.

        Parameters
        ----------
        method : str
            Name of a method in ``_available_methods``.
        channel_idxs : list[int] | np.ndarray | None, optional
            Channel indices. Default is None, all channels.
        **kwargs
            Arguments passed on to the method.

        Raises
        ------
        ValueError
            If ``method`` is not available.
        """
        msg = (
            f"The TimeSeriesGroup.run({method!r}) syntax is deprecated. Call "
            "the method directly on the TimeSeriesGroup object instead, "
            f"e.g. group.{method}(channel_idxs=..., **kwargs)."
        )
        warnings.warn(
            msg,
            FutureWarning,
        )
        if method not in self._available_methods:
            msg = "Invalid method"
            raise ValueError(msg)
        return self._run_wrapper(method, channel_idxs=channel_idxs, **kwargs)


class EmgDataGroup(TimeSeriesGroup):
    """Store and process multichannel EMG data.

    Adds the EMG methods ``filter_emg``, ``get_ecg_peaks``, ``gating``,
    ``wavelet_denoising`` and ``detect_emg_breaths`` to
    :class:`TimeSeriesGroup`.

    The EMG methods are callable per channel like the other group methods; see
    :class:`TimeSeriesGroup` for details.


    When running ECG elimination methods (:meth:`gating`,
    :meth:`wavelet_denoising`) without providing an ECG channel, the ECG signal
    is auto-detected from the labels that were set on :class:`EmgDataGroup`
    during initialization, or manually set with the :meth:`set_ecg_idx` method
    If no ECG channel is available, the raw signal per TimeSeries object is
    used to detect the QRS peaks.

    Parameters
    ----------
    y_raw, t_data, fs, labels, units
        See :class:`TimeSeriesGroup`.

    Attributes
    ----------
    ecg_idx : int | None
        Index of the ECG channel, or None.
    """

    _available_methods: ClassVar[list[str]] = [
        *TimeSeriesGroup._available_methods,  # noqa: SLF001
        "filter_emg",
        "get_ecg_peaks",
        "gating",
        "wavelet_denoising",
        "detect_emg_breaths",
    ]

    def __init__(
        self,
        y_raw: np.ndarray,
        t_data: np.ndarray | None = None,
        fs: int | None = None,
        labels: list[str] | None = None,
        units: list[str] | None = None,
    ):
        super().__init__(
            y_raw, t_data=t_data, fs=fs, labels=labels, units=units
        )

        labels_lc = (
            [label.lower() for label in labels] if labels is not None else []
        )
        if "ecg" in labels_lc:
            self.ecg_idx = labels_lc.index("ecg")
            logger.warning("Auto-detected ECG channel from labels.")
        else:
            msg = (
                "No ECG channel detected. Set the ECG channel index with "
                "EmgDataGroup.set_ecg_idx()."
            )
            logger.warning(msg)
            self.ecg_idx = None

    if TYPE_CHECKING:

        def filter_emg(
            self,
            channel_idxs: list[int] | np.ndarray | None = None,
            *,
            signal_io: tuple[str, str] = ("raw", "filt"),
            hp_cf: float = 20.0,
            lp_cf: float = 500.0,
            order: int = 3,
            **kwargs,
        ) -> None:
            """Apply EMG band-pass filtering to the indicated channels.

            Run :meth:`TimeSeries.filter_emg` per selected channel.

            ``channel_idxs`` selects channels by index (all if None); the
            other arguments are passed on unchanged.
            """

        ...

        def get_ecg_peaks(
            self,
            channel_idxs: list[int] | np.ndarray | None = None,
            *,
            ecg_raw: np.ndarray | None = None,
            bp_filter: bool = True,
            overwrite: bool = True,
            name: str = "ecg",
        ) -> None:
            """Detect and store ECG peaks for the indicated channels.

            Run :meth:`TimeSeries.get_ecg_peaks` per selected channel.

            ``channel_idxs`` selects channels by index (all if None); the
            other arguments are passed on unchanged.
            """

        ...

        def gating(
            self,
            channel_idxs: list[int] | np.ndarray | None = None,
            *,
            signal_io: tuple[str, str] = ("filt", "clean"),
            ecg_peakset_name: str = "ecg",
            gate_width_samples: int | None = None,
            fill_method: int = 3,
            **kwargs,
        ) -> None:
            """Remove ECG artefacts from the indicated channels using gating.

            Run :meth:`TimeSeries.gating` per selected channel.

            ``channel_idxs`` selects channels by index (all if None); the
            other arguments are passed on unchanged.
            """

        ...

        def wavelet_denoising(
            self,
            channel_idxs: list[int] | np.ndarray | None = None,
            *,
            signal_io: tuple[str, str] = ("filt", "clean"),
            ecg_peakset_name: str = "ecg",
            n: int | None = None,
            fixed_threshold: float | None = None,
            **kwargs,
        ) -> None:
            """Remove ECG artefacts from the indicated channels with wavelets.

            Run :meth:`TimeSeries.wavelet_denoising` per selected channel.

            ``channel_idxs`` selects channels by index (all if None); the
            other arguments are passed on unchanged.
            """

        ...

        def detect_emg_breaths(  # noqa: PLR0913
            self,
            channel_idxs: list[int] | np.ndarray | None = None,
            *,
            threshold: int = 0,
            prominence_factor: float = 0.5,
            min_peak_width_s: int | None = None,
            peak_set_name: str = "breaths",
            start_idx: int = 0,
            end_idx: int | None = None,
            overwrite: bool = True,
            signal_io: tuple[tuple[str | None, str], ...] = (
                ("env", "baseline"),
            ),
            min_peak_distance_s: int | None = None,
        ) -> None:
            """Detect EMG breaths in the indicated channels.

            Run :meth:`TimeSeries.detect_emg_breaths` per selected channel.

            ``channel_idxs`` selects channels by index (all if None); the
            other arguments are passed on unchanged.
            """

        ...

    def set_ecg_idx(self, ecg_idx: int | str) -> None:
        """Set the channel used as ECG source.

        Parameters
        ----------
        ecg_idx : int | str
            Channel index, or channel label (case-sensitive).

        Raises
        ------
        ValueError
            If the label is not found.
        """
        if isinstance(ecg_idx, int):
            self.ecg_idx = ecg_idx
        elif isinstance(ecg_idx, str):
            self.ecg_idx = self.labels.index(ecg_idx)

    def _check_ecg_future_warning(
        self, channel_idxs: list[int] | np.ndarray | None, kwargs: dict
    ) -> None:
        """Handle deprecated ECG arguments of gating and wavelet denoising.

        If ECG peaks are missing or deprecated ECG arguments are given,
        warns and detects or sets the ECG peaks first. ``kwargs`` is
        updated in place.

        Parameters
        ----------
        channel_idxs : list[int] | np.ndarray | None
            Selected channel indices.
        kwargs : dict
            Keyword arguments of the ECG removal method.
        """
        if all(
            kwargs.get("ecg_peakset_name", "ecg") not in channel.peaks
            for channel in self.channels
        ) or any(
            key in kwargs
            for key in ["ecg_peak_idxs", "ecg_raw", "bp_filter", "overwrite"]
        ):
            msg = (
                'The kwargs "ecg_peak_idxs", "ecg_raw", "bp_filter" and '
                '"overwrite" will be removed from the gating and wavelet '
                "denoising methods in a future version of ReSurfEMG."
            )
            warnings.warn(
                msg,
                FutureWarning,
            )
            ecg_kwargs = {
                "channel_idxs": channel_idxs,
                "overwrite": kwargs.pop("overwrite", False),
            }
            if "ecg_peak_idxs" in kwargs:
                ecg_kwargs["ecg_peak_idxs"] = kwargs.pop("ecg_peak_idxs")
                self._run_wrapper("set_peaks", **ecg_kwargs)
            else:
                ecg_kwargs = {
                    "ecg_raw": kwargs.pop("ecg_raw", None),
                    "bp_filter": kwargs.pop("bp_filter", True),
                }
                self._run_wrapper("get_ecg_peaks", **ecg_kwargs)

    def _resolve_ecg_source(self, kwargs: dict) -> dict:
        """Choose the ECG source for peak detection.

        Uses ``kwargs["ecg_raw"]`` if given, else the ECG channel's raw
        signal if one is set, else each channel's own raw signal.

        Parameters
        ----------
        kwargs : dict
            Keyword arguments of ``get_ecg_peaks``, updated in place.

        Returns
        -------
        dict
            The updated ``kwargs``.
        """
        if kwargs.get("ecg_raw") is not None:
            logger.warning("Provided raw ECG used for ECG peak detection.")
        elif self.ecg_idx is not None:
            kwargs["ecg_raw"] = self[self.ecg_idx]["raw"]
            logger.warning("Set ECG channel used for ECG peak detection.")
        else:
            logger.warning("Channel raw signals used for ECG peak detection.")
        return kwargs

    def filter(
        self,
        channel_idxs: list[int] | np.ndarray | None = None,
        *,
        signal_io: tuple[str, str] = ("raw", "filt"),
        hp_cf: float = 20.0,
        lp_cf: float = 500.0,
        order: int = 3,
        **kwargs,
    ) -> None:
        """Band-pass filter the selected channels.

        Shorthand for ``filter_emg``; see :meth:`TimeSeries.filter_emg`.

        Parameters
        ----------
        channel_idxs : list[int] | np.ndarray | None, optional
            Channel indices. Default is None, all channels.
        signal_io : tuple[str, str], optional
            Names of the input and output signals. Default is
            ``("raw", "filt")``.
        hp_cf : float, optional
            Lower cut-off frequency in Hz. Default is 20.
        lp_cf : float, optional
            Upper cut-off frequency in Hz. Default is 500.
        order : int, optional
            Butterworth filter order. Default is 3.
        **kwargs
            Passed on to :meth:`TimeSeries.filter_emg`.
        """
        return self._run_wrapper(
            "filter_emg",
            channel_idxs=channel_idxs,
            signal_io=signal_io,
            hp_cf=hp_cf,
            lp_cf=lp_cf,
            order=order,
            **kwargs,
        )


class VentilatorDataGroup(TimeSeriesGroup):
    """Store and process ventilator data.

    Pressure, flow and volume channels are detected from the labels
    (exact, case-sensitive): ``"Paw"``, ``"Pvent"`` or ``"P"`` for
    pressure; ``"F"``, ``"Flow"`` or ``"Fvent"`` for flow; ``"V"`` or
    ``"Vvent"`` for volume.

    If pressure and volume are found, PEEP is estimated with :meth:`find_peep`.

    Parameters
    ----------
    y_raw, t_data, fs, labels, units
        See :class:`TimeSeriesGroup`.

    Attributes
    ----------
    p_vent_idx, f_idx, v_vent_idx : int | None
        Indices of the pressure, flow and volume channels, or None.
    peep : float | None
        Estimated PEEP, or None.
    """

    def __init__(
        self,
        y_raw: np.ndarray,
        t_data: np.ndarray | None = None,
        fs: int | None = None,
        labels: list[str] | None = None,
        units: list[str] | None = None,
    ) -> None:
        super().__init__(
            y_raw, t_data=t_data, fs=fs, labels=labels, units=units
        )

        if labels is None:
            labels = []

        self.p_vent_idx: int | None = next(
            (
                labels.index(label)
                for label in ["Paw", "Pvent", "P"]
                if label in labels
            ),
            None,
        )
        self.f_idx: int | None = next(
            (
                labels.index(label)
                for label in ["F", "Flow", "Fvent"]
                if label in labels
            ),
            None,
        )
        self.v_vent_idx: int | None = next(
            (
                labels.index(label)
                for label in ["V", "Vvent"]
                if label in labels
            ),
            None,
        )

        if self.p_vent_idx is not None:
            logger.warning("Auto-detected Pvent channel from labels.")
        if self.f_idx is not None:
            logger.warning("Auto-detected Flow channel from labels.")
        if self.v_vent_idx is not None:
            logger.warning("Auto-detected Volume channel from labels.")

        if self.p_vent_idx is not None and self.v_vent_idx is not None:
            self.find_peep(self.p_vent_idx, self.v_vent_idx)
        else:
            self.peep = None

    def find_peep(
        self, pressure_idx: int | None, volume_idx: int | None
    ) -> None:
        """Estimate PEEP and store it in ``self.peep``.

        PEEP is the median pressure at end-expiration, i.e. at the local
        minima of the volume, rounded to the nearest integer.

        Parameters
        ----------
        pressure_idx : int | None
            Index of the pressure channel. None uses ``self.p_vent_idx``.
        volume_idx : int | None
            Index of the volume channel. None uses ``self.v_vent_idx``.

        Raises
        ------
        ValueError
            If the pressure or volume channel is not defined.
        """
        pressure_idx = pressure_idx or self.p_vent_idx
        if pressure_idx is None:
            msg = "pressure_idx and self.p_vent_idx not defined"
            raise ValueError(msg)

        volume_idx = volume_idx or self.v_vent_idx
        if volume_idx is None:
            msg = "volume_idx and self.v_vent_idx not defined"
            raise ValueError(msg)

        v_ee_pks, _ = scipy.signal.find_peaks(
            -(cast("np.ndarray", self.channels[volume_idx]["raw"]))
        )
        self.peep = np.round(
            np.median(self.channels[pressure_idx]["raw"][v_ee_pks])
        )

    def find_occluded_breaths(
        self,
        pressure_idx: int | None = None,
        peep: float | None = None,
        overwrite: bool = True,
        **kwargs,
    ) -> None:
        """Detect end-expiratory occlusion manoeuvres (Poccs).

        Uses ``event_detection.find_occluded_breaths`` and stores the
        result as the ``"Pocc"`` PeaksSet of the pressure channel.

        Parameters
        ----------
        pressure_idx : int | None, optional
            Index of the pressure channel. Default is None,
            ``self.p_vent_idx``.
        peep : float | None, optional
            PEEP. Default is None, ``self.peep``.
        overwrite : bool, optional
            If True, replace an existing ``"Pocc"`` PeaksSet. Default is
            True.
        **kwargs
            Passed on to ``find_occluded_breaths``, e.g. ``start_idx``,
            ``end_idx`` or ``prominence_factor``.

        Raises
        ------
        ValueError
            If the pressure channel or PEEP is not defined.
        """
        pressure_idx = pressure_idx or self.p_vent_idx
        if pressure_idx is None:
            msg = "pressure_idx and self.p_vent_idx are not defined."
            raise ValueError(msg)

        kwargs["p_vent"] = self.channels[pressure_idx]["raw"]
        kwargs["fs"] = self.param["fs"]

        kwargs["peep"] = peep or self.peep
        if kwargs["peep"] is None:
            msg = "PEEP is not defined."
            raise ValueError(msg)

        peak_idxs = evt.find_occluded_breaths(**kwargs)
        peak_idxs = peak_idxs + kwargs["start_idx"]
        self.channels[pressure_idx].set_peaks(
            signal=cast("np.ndarray", self.channels[pressure_idx]["raw"]),
            peak_idxs=peak_idxs,
            peak_set_name="Pocc",
            overwrite=overwrite,
        )

    def find_ventilator_peaks(
        self,
        channel_io: tuple[str | int, str | int | list] | None = None,
        overwrite: bool = False,
        peak_set_name: str = "ventilator_breaths",
        **kwargs,
    ) -> None:
        """Detect ventilator breaths in one channel and store them.

        Uses ``event_detection.detect_ventilator_breath`` on one channel
        and stores the peaks, with that channel's signal, as a PeaksSet in
        one or more channels.

        Parameters
        ----------
        channel_io : tuple[str | int, str | int | list] | None, optional
            Input channel, and the channel(s) to store the peaks in.
            Default is None: input is the volume channel, else the pressure
            channel, else channel 0; output is the pressure and volume
            channels.
        overwrite : bool, optional
            If True, replace an existing PeaksSet. Default is False.
        peak_set_name : str, optional
            Name of the PeaksSet. Default is ``"ventilator_breaths"``.
        **kwargs
            Passed on to ``detect_ventilator_breath``: ``start_idx``
            (default 0), ``end_idx`` (default the last sample),
            ``width_s`` in samples (default ``fs // 4``), ``threshold``,
            ``prominence``, ``threshold_new`` and ``prominence_new``.

        Raises
        ------
        TypeError
            If the input channel is not an int or str.
        ValueError
            If a channel is not valid.
        """
        channel_key_i = (
            channel_io[0]
            if channel_io is not None and channel_io[0] is not None
            else (self.v_vent_idx or self.p_vent_idx or 0)
        )
        if not isinstance(channel_key_i, (int, str)):
            msg = "channel_io[0] must be int or str"
            raise TypeError(msg)
        try:
            signal_raw = self[channel_key_i]["raw"]
        except KeyError as e:
            msg = "channel_io[0] is not a valid channel."
            raise ValueError(msg) from e

        if channel_io is None:
            default_o = [
                idx
                for idx in (self.p_vent_idx, self.v_vent_idx)
                if idx is not None
            ]
            channel_keys_o = self._resolve_channels(None, default=default_o)
        else:
            try:
                channel_keys_o = self._resolve_channels(channel_io[1])
            except ValueError as e:
                msg_0 = "channel_io[1] contains an invalid channel."
                raise ValueError(msg_0) from e

        kwargs["start_idx"] = kwargs.setdefault("start_idx", 0)
        kwargs["end_idx"] = kwargs.setdefault("end_idx", len(signal_raw) - 1)
        kwargs["width_s"] = kwargs.setdefault("width_s", self.param["fs"] // 4)

        # Detect peaks
        peak_idxs = evt.detect_ventilator_breath(
            np.asarray(signal_raw),
            start_idx=kwargs["start_idx"],
            end_idx=kwargs["end_idx"],
            width_s=kwargs["width_s"],
            threshold=kwargs.get("threshold"),
            prominence=kwargs.get("prominence"),
            threshold_new=kwargs.get("threshold_new"),
            prominence_new=kwargs.get("prominence_new"),
        )

        # Store peaks in the same signal
        for _channel_key in channel_keys_o:
            self.channels[_channel_key].set_peaks(
                signal=signal_raw,
                peak_idxs=peak_idxs,
                peak_set_name=peak_set_name,
                overwrite=overwrite,
            )
