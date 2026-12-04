"""Data class for storing and processing detected peaks.

Copyright 2022 Netherlands eScience Center and University of Twente.
Licensed under the Apache License, version 2.0. See LICENSE for details.

Provides ``PeaksSet``, which keeps a signal, its time axis and a table
of peaks, and runs on/offset detection and peak quality tests on them.
"""

from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from resurfemg.postprocessing.event_detection import (
    onoffpeak_baseline_crossing,
    onoffpeak_slope_extrapolation,
)


class PeaksSet:
    """Store a signal with its detected peaks and their quality tests.

    Peaks are kept in ``peak_df``, one row per peak. Quality tests add
    columns to two companion tables with the same rows:
    ``quality_values_df`` for the measured test values and
    ``quality_outcomes_df`` for the pass/fail outcomes. A peak is
    valid if it passes all tests; :meth:`sanitize` removes invalid
    peaks from all three tables.

    Indexing with a column name returns that column as an array, e.g.
    ``peaks["peak_idx"]``.

    Parameters
    ----------
    signal : ArrayLike
        1-D signal, convertible to a float array.
    t_data : ArrayLike
        Time axis of ``signal``, convertible to a float array.
    peak_idxs : NDArray[np.integer] | list[int] | None, optional
        Sample indices of the peaks in ``signal``, as a 1-D array or
        a list. Default is None, no peaks.

    Attributes
    ----------
    signal : NDArray[np.float64]
        1-D signal.
    t_data : NDArray[np.float64]
        Time axis of ``signal``.
    peak_df : pd.DataFrame
        One row per peak. Always has ``peak_idx``; ``start_idx``,
        ``end_idx`` and ``valid`` are added by :meth:`detect_on_offset`.
    quality_values_df : pd.DataFrame
        One row per peak: ``peak_idx`` plus one column per quality
        test value, see :meth:`update_test_outcomes`.
    quality_outcomes_df : pd.DataFrame
        One row per peak: ``peak_idx`` plus one boolean column per
        quality test, see :meth:`evaluate_validity`.
    time_products : None
        Initialized to None.

    Raises
    ------
    TypeError
        If ``signal`` or ``t_data`` cannot be converted to a float
        array.
    ValueError
        If ``peak_idxs`` is not a 1-D NumPy array or a list.
    """

    def __init__(
        self,
        signal: ArrayLike,
        t_data: ArrayLike,
        peak_idxs: ArrayLike | None = None,
    ) -> None:
        """Store the signal and initialize the peak tables.

        See the class docstring for parameters and raised exceptions.
        """
        try:
            self.signal = np.asarray(signal, dtype=np.float64)
        except (TypeError, ValueError) as e:
            msg = f"Invalid signal type: 'signal_type'. Error: {e}"
            raise TypeError(msg) from e

        try:
            self.t_data = np.asarray(t_data, dtype=np.float64)
        except (TypeError, ValueError) as e:
            msg = f"Invalid t_data type: 't_data'. Error: {e}"
            raise TypeError(msg) from e

        if peak_idxs is None:
            peak_idxs = np.array([])
        elif (
            isinstance(peak_idxs, np.ndarray)
            and len(np.array(peak_idxs).shape) == 1
        ):
            pass
        elif isinstance(peak_idxs, list):
            peak_idxs = np.array(peak_idxs)
        else:
            msg = "Invalid peak indices: 'peak_s'."
            raise ValueError(msg)

        self.peak_df = pd.DataFrame(data=peak_idxs, columns=["peak_idx"])
        self.quality_values_df = pd.DataFrame(
            data=peak_idxs, columns=["peak_idx"]
        )
        self.quality_outcomes_df = pd.DataFrame(
            data=peak_idxs, columns=["peak_idx"]
        )
        self.time_product: NDArray[np.float64] | None = None

    def __len__(self) -> int:
        """Return the number of peaks."""
        return len(self.peak_df)

    def __getitem__(self, key: str) -> NDArray[Any]:
        """Return a column of ``peak_df`` as an array."""
        return self.peak_df[key].to_numpy()

    def __str__(self) -> str:
        """Return ``peak_df`` as a string."""
        return str(self.peak_df)

    def keys(self) -> pd.Index:
        """Return the column names of ``peak_df``."""
        return self.peak_df.keys()

    def detect_on_offset(
        self,
        baseline: NDArray[np.float64] | None = None,
        method: Literal[
            "default", "baseline_crossing", "slope_extrapolation"
        ] = "default",
        fs: int | None = None,
        slope_window_s: int | None = None,
    ) -> None:
        """Detect the start and end of each peak.

        Adds ``start_idx``, ``end_idx`` and ``valid`` to ``peak_df`` and
        a ``baseline_detection`` column to ``quality_outcomes_df``, then
        updates peak validity with :meth:`evaluate_validity`. See
        :mod:`resurfemg.postprocessing.event_detection` for the
        detection algorithms.

        Parameters
        ----------
        baseline : NDArray[np.float64] | None, optional
            Baseline of ``signal``, same shape. Defaults to zero. Only
            used by ``"baseline_crossing"``.
        method : str, optional
            Detection method: ``"baseline_crossing"``,
            ``"slope_extrapolation"``, or ``"default"`` (same as
            ``"baseline_crossing"``). Default is ``"default"``.
        fs : int | None, optional
            Sampling rate in Hz. Required for ``"slope_extrapolation"``.
        slope_window_s : int | None, optional
            Window for the slope fit, used by ``"slope_extrapolation"``.
            Defaults to ``fs // 5``, i.e. 0.2 s expressed in samples.

        Raises
        ------
        ValueError
            If ``method`` is ``"slope_extrapolation"`` and ``fs`` is None.
        KeyError
            If ``method`` is not recognized.
        """
        if baseline is None:
            baseline = np.zeros(self.signal.shape)

        peak_idxs = self.peak_df["peak_idx"].to_numpy()

        if method in {"default", "baseline_crossing"}:
            (start_idxs, end_idxs, _, _, valid_list) = (
                onoffpeak_baseline_crossing(self.signal, baseline, peak_idxs)
            )

        elif method == "slope_extrapolation":
            if fs is None:
                msg = "Sampling rate is not defined."
                raise ValueError(msg)

            if slope_window_s is None:
                # TODO Insert valid default slope window
                slope_window_s = fs // 5

            (start_idxs, end_idxs, _, _, valid_list) = (
                onoffpeak_slope_extrapolation(
                    self.signal, fs, peak_idxs, slope_window_s
                )
            )
        else:
            msg = "Detection algorithm does not exist."
            raise KeyError(msg)

        self.peak_df["start_idx"] = start_idxs
        self.peak_df["end_idx"] = end_idxs
        self.peak_df["valid"] = valid_list
        quality_outcomes_df = self.quality_outcomes_df
        quality_outcomes_df["baseline_detection"] = valid_list

        self.evaluate_validity(quality_outcomes_df)

    def update_test_outcomes(self, tests_df_new: pd.DataFrame) -> None:
        """Add or update quality test values in ``quality_values_df``.

        Despite the name, this updates the test values, not the
        pass/fail outcomes; use :meth:`evaluate_validity` for those.
        Columns in ``tests_df_new`` replace columns with the same name;
        other columns are added. Rows are matched by index.

        Parameters
        ----------
        tests_df_new : pd.DataFrame
            One row per peak, in the same order as ``peak_df``, with one
            column per test value. May include ``peak_idx``, which must
            then match the existing one.

        Raises
        ------
        ValueError
            If the ``peak_idx`` values do not match, or
            ``tests_df_new`` has fewer rows than there are peaks.
        """
        if self.quality_values_df is not None:
            df_old = self.quality_values_df
            pre_existing_keys = list(
                set(tests_df_new.keys()) & set(df_old.keys())
            )
            df_old = df_old.drop(columns=pre_existing_keys)
            tests_df_merge = df_old.merge(
                tests_df_new, left_index=True, right_index=True
            )
            if not self.quality_values_df["peak_idx"].equals(
                tests_df_merge["peak_idx"]
            ):
                msg = "Mismatched 'peak_idx' between old and new dataframes."
                raise ValueError(msg)
            self.quality_values_df = tests_df_merge
        else:
            self.quality_values_df = tests_df_new

    def evaluate_validity(self, tests_df_new: pd.DataFrame) -> None:
        """Add test outcomes and update which peaks are valid.

        Merges ``tests_df_new`` into ``quality_outcomes_df`` the same way
        :meth:`update_test_outcomes` does for values, then sets
        ``peak_df["valid"]`` to True for peaks that pass all tests.

        Parameters
        ----------
        tests_df_new : pd.DataFrame
            One row per peak, in the same order as ``peak_df``, with a
            ``peak_idx`` column and one boolean column per test.

        Raises
        ------
        ValueError
            If ``tests_df_new`` has no ``peak_idx`` column, or the
            ``peak_idx`` values do not match.
        """
        if self.quality_outcomes_df is not None:
            df_old = self.quality_outcomes_df
            pre_existing_keys = list(
                set(tests_df_new.keys()) & set(df_old.keys())
            )
            df_old = df_old.drop(columns=pre_existing_keys)
            tests_df_merge = df_old.merge(
                tests_df_new, left_index=True, right_index=True
            )
            if not self.quality_outcomes_df["peak_idx"].equals(
                tests_df_merge["peak_idx"]
            ):
                msg = "Mismatched 'peak_idx' between old and new dataframes."
                raise ValueError(msg)
            self.quality_outcomes_df = tests_df_merge
        else:
            self.quality_outcomes_df = tests_df_new

        test_keys = list(tests_df_new.keys())
        test_keys.pop(test_keys.index("peak_idx"))
        passed_tests = np.all(
            tests_df_new.loc[:, test_keys].to_numpy(), axis=1
        )
        self.peak_df["valid"] = passed_tests

    def sanitize(self) -> None:
        """Remove invalid peaks from all peak tables.

        Drops rows where ``peak_df["valid"]`` is False from ``peak_df``,
        ``quality_values_df`` and ``quality_outcomes_df``, and resets
        their indices.

        Raises
        ------
        KeyError
            If ``peak_df`` has no ``valid`` column yet, i.e. before
            :meth:`detect_on_offset` or :meth:`evaluate_validity`.
        """
        valid_idxs = self.peak_df["valid"].to_numpy()
        self.peak_df = self.peak_df.loc[valid_idxs].reset_index(drop=True)
        self.quality_outcomes_df = self.quality_outcomes_df.loc[
            valid_idxs
        ].reset_index(drop=True)
        self.quality_values_df = self.quality_values_df.loc[
            valid_idxs
        ].reset_index(drop=True)
