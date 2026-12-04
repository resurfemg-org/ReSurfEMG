"""Copyright 2022 Netherlands eScience Center and University of Twente
Licensed under the Apache License, version 2.0. See LICENSE for details.

This file contains functions for math operations to support the functions in
ReSurfEMG
"""  # noqa: D205

import os
from collections.abc import Generator
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray


class Range(NamedTuple):
    """Utility class for working with ranges (intervals).

    Attributes
    ----------
    start : int
        Start of the range
    end : int
        End of the range

    """

    start: int
    end: int

    def intersects(self, other: "Range") -> bool:
        """Check if this range intersects another range.

        Returns `True` if this range intersects `other` range.


        Parameters
        ----------
        other : resurfemg.helper_functions.Range
            Another range to compare this one to


        Returns
        -------
        intersects : bool
            `True` if this range intersects another range

        """
        return (
            ((self.end >= other.end) and (self.start < other.end))
            or ((self.end >= other.start) and (self.start < other.start))
            or ((self.end < other.end) and (self.start >= other.start))
        )

    def precedes(self, other: "Range") -> bool:
        """Check if this range precedes another range.

        Returns `True` if this range precedes `other` range.

        Parameters
        ----------
        other : resurfemg.helper_functions.Range
            Another range to compare this one to


        Returns
        -------
        precedes : bool
            True` if this range strictly precedes another range

        """
        return self.end < other.start

    def to_slice(self) -> slice:
        """Convert this range to a :class:`slice`.

        Returns
        -------
        slice : slice
            A slice with its start set to this range's start and end set
            to this range's end

        """
        return slice(*map(int, self))  # maps whole tuple set


def zero_one_for_jumps_base(array: ArrayLike, cut_off: float) -> list:
    """Make an array binary (0, 1) based on a cut-off value.

    This function takes an array and makes it binary (0, 1) based
    on a cut-off value.


    Parameters
    ----------
    array : ArrayLike
        An array
    cut_off : float
        The number defining a cut-off line for binarization


    Returns
    -------
    array_list: list
        Binarized list that can be turned into array

    """
    array_list = []
    for i in np.asarray(array):
        if i < cut_off:  # noqa: SIM108
            j = 0
        else:
            j = 1
        array_list.append(j)
    return array_list


def slices_slider(
    array_sample: ArrayLike, slice_len: int
) -> Generator[NDArray[np.float64], None, None]:
    """Produce continuous sequential slices of an array.

    This function produces continuous sequential slices over an
    array of a certain length.  The inputs are the following -
    `array_sample`, the signal and `slice_len` - the
    window which you wish to slide with. The function yields, does
    not return these slices.


    Parameters
    ----------
    array_sample : ArrayLike
        array containing the signal
    slice_len : int
        the length of window on the array


    Yelds
    -----
    NDArray[np.float64]
        Sequential slices of an array

    """
    array_sample = np.asarray(array_sample)
    for i in range(len(array_sample) - slice_len + 1):
        yield array_sample[i : i + slice_len]


def slices_jump_slider(
    array_sample: ArrayLike, slice_len: int, jump: int
) -> Generator[NDArray[np.float64], None, None]:
    """Produce sequential slices of an array separated by a jump.

    This function produces continuous sequential slices over an
    array of a certain length spaced out by a 'jump'.
    The function yields, does not return these slices.


    Parameters
    ----------
    array_sample : ArrayLike
        array containing the signal
    slice_len : int
        the length of window on the array
    jump : int
        the amount by which the window is moved at iteration


    Yelds
    -----
    NDArray[np.float64]
        Sequential slices of an array separated by a jump

    """
    array_sample = np.asarray(array_sample)
    for i in range(len(array_sample) - (slice_len)):
        yield array_sample[(jump * i) : ((jump * i) + slice_len)]


def ranges_of(array: ArrayLike) -> tuple:
    """Compute the ranges of a binary array.

    This function is made to work with :class:`Range` class objects, such
    that is selects ranges and returns tuples of boundaries.


    Parameters
    ----------
    array : ArrayLike
        Input array


    Returns
    -------
    range_return : tuple
        tuple of ranges
    """
    array = np.asarray(array)
    marks = np.logical_xor(array[1:], array[:-1])
    boundaries = np.hstack(
        (np.zeros(1), np.where(marks != 0)[0], np.zeros(1) + len(array) - 1)
    )
    if not array[0]:
        boundaries = boundaries[1:]
    if len(boundaries) % 2 != 0:
        boundaries = boundaries[:-1]
    return tuple(
        Range(*boundaries[i : i + 2]) for i in range(0, len(boundaries), 2)
    )


def intersections(left: list[Range], right: list[Range]) -> list[Range]:
    """Compute the intersection of two lists of ranges.

    This function works over two arrays, `left` and
    `right`, and allows a picking based on intersections. It
    only takes ranges on the left that intersect ranges on the right.


    Parameters
    ----------
    left : List[Range]
        List of ranges
    right : List[Range]
        List of ranges


    Returns
    -------
    result: List[Range]
        Ranges from the left that intersect ranges from the right.

    """
    i, j = 0, 0
    result = []
    while i < len(left) and j < len(right):
        lelt, relt = left[i], right[j]
        if lelt.intersects(relt):
            result.append(lelt)
            i += 1
        elif relt.precedes(lelt):
            j += 1
        elif lelt.precedes(relt):
            i += 1
    return result


def raw_overlap_percent(signal1: ArrayLike, signal2: ArrayLike) -> float:
    """Compute the raw overlap percentage between two binary signals.

    This function takes two binary 0 or 1 signal arrays and gives
    the percentage of overlap.

    Parameters
    ----------
    signal1 : ArrayLike
        Binary signal 1
    signal2 : ArrayLike
        Binary signal 2


    Returns
    -------
    _raw_overlap_percent: float
        Raw overlap percent

    """
    signal1 = np.asarray(signal1)
    signal2 = np.asarray(signal2)
    if len(signal1) != len(signal2):
        print("Warning: length of arrays is not matched")
        longer_signal_len = np.max([len(signal1), len(signal2)])
    else:
        longer_signal_len = len(signal1)

    return sum(signal1.astype(int) & signal2.astype(int)) / longer_signal_len


def merge(left: list, right: list) -> list:
    """Merge two lists based linear order.

    Parameters
    ----------
    left : List
        First list
    right : List
        Second list


    Returns
    -------
    output : list
        Merged lists

    """
    # Initialize an empty list output that will be populated
    # with sorted elements.
    # Initialize two variables i and j which are used pointers when
    # iterating through the lists.
    output = []
    i = j = 0

    # Executes the while loop if both pointers i and j are less than
    # the length of the left and right lists
    while i < len(left) and j < len(right):
        # Compare the elements at every position of both
        # lists during each iteration
        if left[i] < right[j]:
            # output is populated with the lesser value
            output.append(left[i])
            # 10. Move pointer to the right
            i += 1
        else:
            output.append(right[j])
            j += 1
    # The remnant elements are picked from the current
    # pointer value to the end of the respective list
    output.extend(left[i:])
    output.extend(right[j:])

    return output


def scale_arrays(
    array: ArrayLike, maximum: float, minimum: float
) -> NDArray[np.float64]:
    """Scale arrays to a maximum and minimum value.

    This function will scale all arrays along the vertical axis to have an
    absolute maximum value of the maximum parameter.


    Parameters
    ----------
    array : ArrayLike
        Original signal array with any number iflayers
    maximum : float
        the absolute maximum below which the new array exists
    minimum : float
        the absolute maximum below which the new array exists


    Returns
    -------
    reformed: NDArray[np.float64]
        a new array with absolute max of maximum

    """
    array = np.asarray(array)
    return np.interp(array, (array.min(), array.max()), (maximum, minimum))


def delay_embedding(
    data: ArrayLike, emb_dim: int, lag: int = 1
) -> NDArray[np.float64]:
    """Perform a time-delay embedding of a time series.

    The following code is adapted from openly licensed code written by
    Christopher Schölzel in his package nolds (NOnLinear measures for Dynamical
    Systems).It performs a time-delay embedding of a time series.


    Parameters
    ----------
    data : ArrayLike
        array-like
    emb_dim : int
        the embedded dimension
    lag : int
        the lag between elements in the embedded vectors

    Returns
    -------
    matrix_vectors: NDArray[np.float64]
        the embedded vectors

    """
    data = np.asarray(data)
    min_len = (emb_dim - 1) * lag + 1
    if len(data) < min_len:
        msg = (
            "cannot embed data of length {} with embedding dimension {} "
            "and lag {}, minimum required length is {}"
        )
        raise ValueError(msg.format(len(data), emb_dim, lag, min_len))
    m = len(data) - min_len + 1
    indices = np.repeat([np.arange(emb_dim) * lag], m, axis=0)
    indices += np.arange(m).reshape((m, 1))
    return data[indices]


def save_preprocessed(array: ArrayLike, out_fname: str, force: bool) -> None:
    """Save preprocessed arrays to a file.

    This function is written to be called by the cli module.
    It stores arrays in a directory.


    Parameters
    ----------
    array : ArrayLike
        array to be stored
    out_fname : str
        output file name
    force : bool
        force writing the file

    """
    if not force:  # noqa: SIM102
        if os.path.isfile(out_fname):  # noqa: PTH113
            return
    try:  # noqa: SIM105
        os.makedirs(os.path.dirname(out_fname))  # noqa: PTH103, PTH120
    except FileExistsError:
        pass
    np.save(out_fname, array, allow_pickle=False)


def derivative(
    signal: ArrayLike, fs: int, window_s: int | None = None
) -> NDArray[np.float64]:
    """Calculate the first derivative of a signal.

    This function calculates the first derivative of a signal. If
    window_s is given, the signal is smoothed before derivative calculation.


    Parameters
    ----------
    signal : ArrayLike
        The input signal for which to calculate the derivative.
    fs : int
        sampling rate
    window_s : int
        centralised averaging window length in samples

    Returns
    -------
    dsignal_dt: NDArray[np.float64]
        The 1st derivative of the signal length len(signal)-1.

    """
    signal = np.asarray(signal)
    if window_s is not None:
        # Moving average over signal
        signal_series = pd.Series(signal)
        signal_moving_average = (
            signal_series.rolling(window=window_s, center=True)
            .mean()
            .to_numpy(dtype=np.float64)
        )
        dsignal_dt = (
            signal_moving_average[1:] - signal_moving_average[:-1]
        ) * fs
    else:
        dsignal_dt = (signal[1:] - signal[:-1]) * fs

    return dsignal_dt


def bell_curve(
    x: ArrayLike, a: float, b: float, c: float
) -> NDArray[np.float64]:
    """Fit a bell curve to the samples of `x`.

    This function calculates a bell curve on the samples of `x`, shifted by
    b, amplified by a for a standard amplitude of 1.


    Parameters
    ----------
    x : ArrayLike
        x values to calculate the bell_curve for
    a : float
        amplitude of the bell-curve
    b : float
        time shift of the bell-curve along the x-axis.
    c : float
        steepness factor of bell-curve.


    Returns
    -------
    bell_curve : NDArray[np.float64]
        The bell curve values for the samples of `x`.

    """
    return a * np.exp(-((np.asarray(x) - b) ** 2) / c**2)


def running_smoother(array: ArrayLike) -> NDArray[np.float64]:
    """Apply a running average smoother to an array.

    This is the smoother to use in time calculations.


    Parameters
    ----------
    array : ArrayLike
        array to be smoothed


    Returns
    -------
    smoothed_array : NDArray[np.float64]
        The smoothed array.

    """
    array = np.asarray(array)
    n_samples = len(array) // 10
    new_list = np.convolve(abs(array), np.ones(n_samples), "valid") / n_samples
    zeros = np.zeros(n_samples - 1)
    return np.asarray(np.hstack((new_list, zeros)))


def get_dict_key_where_value(dictionary: dict, value: Any) -> Any:  # noqa: ANN401
    """Return the key of a dictionary where the value matches the input value.

    This function returns the key of a dictionary where the value matches
    the input value.

    Parameters
    ----------
    dictionary : dictionary: dict
        dictionary to search
    value : any
        value to search for

    Returns
    -------
    key: any
        key: key where value is found

    """
    for key, val in dictionary.items():
        if val == value:
            return key
    return None
