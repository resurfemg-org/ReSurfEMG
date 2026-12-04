"""Copyright 2022 Netherlands eScience Center and University of Twente
Licensed under the Apache License, version 2.0. See LICENSE for details.

This file contains standardized functions to work with various EMG file types
from various hardware/software combinations, and convert them down to
an array that can be further processed with other modules.
"""  # noqa: D205

import platform
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from numpy.typing import NDArray

from resurfemg.data_connector.tmsisdk_lite import Poly5Reader

PATH_LIKE = str | Path


def _load_by_extension(
    file_path: PATH_LIKE, verbose: bool, **kwargs
) -> tuple[pd.DataFrame, dict, str]:
    """Load a file with the loader that matches its extension.

    The extension is matched case-insensitively. Any extension starting
    with ``adi`` is handled as an ADInstruments file. Supported:
    ``.poly5``, ``.mat``, ``.csv``, ``.npy``, ``.adi*`` and ``.txt``
    (Biopac/FluxMed export).

    Parameters
    ----------
    file_path : Path | str
        Path to the file to load.
    verbose : bool
        If True, print progress messages.
    **kwargs
        Loader-specific options, passed on where relevant:

        - key_name (str): variable name to read from a ``.mat`` file.
        - force_col_reading (bool): load ``.csv`` files even if they
          look row-oriented. Default is False.
        - record_idx (int): record to load from ``.adi*`` files.
          Default is 0.
        - channel_idxs (list[int]): channels to load from ``.adi*``
          files.
        - resample_channels (dict[int, int]): channel index to target
          sampling rate for ``.adi*`` files.

    Returns
    -------
    data_df : pd.DataFrame
        Loaded data, one column per channel.
    metadata : dict
        Metadata from the loader, plus ``file_name`` (str),
        ``file_dir`` (Path) and ``file_extension`` (str, original
        case).
    file_ext : str
        Normalized extension used to pick the loader, lowercase and
        ``"adi"`` for any ``.adi*`` file.

    Raises
    ------
    UserWarning
        If no loader exists for the extension (raised as an exception,
        not emitted as a warning).
    """
    file_path = Path(file_path)
    file_name = file_path.name
    file_dir = file_path.parent
    file_extension = file_name.split(".")[-1]
    file_ext = file_extension.lower()
    if file_extension.lower().startswith("adi"):
        file_ext = "adi"
    loaders = {
        "poly5": load_poly5,
        "mat": lambda fp, v: load_mat(fp, kwargs.get("key_name", ""), v),
        "csv": lambda fp, v: load_csv(
            fp, kwargs.get("force_col_reading", False), v
        ),
        "npy": load_npy,
        "adi": lambda fp, v: load_adicht(
            fp,
            record_idx=kwargs.get("record_idx", 0),
            channel_idxs=kwargs.get("channel_idxs"),
            resample_channels=kwargs.get("resample_channels"),
            verbose=v,
        ),
        "txt": load_biopac_txt,
    }

    if verbose:
        print(f"Detected .{file_ext}")
    if file_ext in loaders:
        data_df, metadata = loaders[file_ext](str(file_path), verbose)
    else:
        msg = f"No methods available for file extension {file_extension}."
        raise UserWarning(msg)

    metadata["file_name"] = file_name
    metadata["file_dir"] = file_dir
    metadata["file_extension"] = file_extension

    return data_df, metadata, file_ext


def _validate_channel_labels(
    data_df: pd.DataFrame, labels: list | None, verbose: bool = True
) -> pd.DataFrame:
    """Rename the DataFrame columns to the given channel labels.

    Labels are applied only if ``labels`` is a list with one entry per
    column. Otherwise ``data_df`` is returned unchanged, without a
    warning. The columns are renamed in place.

    Parameters
    ----------
    data_df : pd.DataFrame
        Loaded data, one column per channel.
    labels : list | None
        New channel names, in column order.
    verbose : bool, optional
        If True, print the old and new column names. Default is True.

    Returns
    -------
    pd.DataFrame
        ``data_df`` with renamed columns.

    Raises
    ------
    TypeError
        If any label is not a string.
    UserWarning
        If the labels are not unique (raised as an exception, not
        emitted as a warning).
    """
    if isinstance(labels, list) and len(labels) == data_df.shape[1]:
        if not all(isinstance(channel, str) for channel in labels):
            msg = "All channel names should be str"
            raise TypeError(msg)
        if len(labels) != len(set(labels)):
            msg = "Channel names should be unique"
            raise UserWarning(msg)
        if verbose:
            print(
                "Renamed channels:",
                *zip(data_df.columns, labels, strict=False),
                "...",
            )
        data_df.columns = labels
    return data_df


def load_file(
    file_path: PATH_LIKE, verbose: bool = True, **kwargs
) -> tuple[NDArray[np.float64], pd.DataFrame, dict]:
    """Load data from a given file path as a numpy array.

    This function loads a file from a given path and returns the data as a
    numpy array.

    The loader is chosen by file extension: ``.poly5``, ``.mat``,
    ``.csv``, ``.npy``, ``.adi*`` (ADInstruments) or ``.txt``
    (Biopac/FluxMed export). Channels can be renamed with ``labels``
    and, except for ``.adi*`` files, selected with ``channel_idxs``.
    A warning is printed if ``fs``, ``labels`` or ``units`` could not
    be read from the file.

    Parameters
    ----------
    file_path : Path or str
        Path to the file to be loaded.
    verbose : bool, optional, default=True
        If True, print verbose output. Defaults to True.
    **kwargs
        Additional keyword arguments for specific file loaders:
        - key_name (str): variable name to read from a ``.mat`` file.
          Required for ``.mat``.
        - force_col_reading (bool): load ``.csv`` files even if they
          look row-oriented. Default is False.
        - record_idx (int): record to load from ``.adi*`` files.
          Default is 0.
        - channel_idxs (list[int]): channels to keep. Defaults to all
          channels.
        - resample_channels (dict[int, int]): channel index to target
          sampling rate, for ``.adi*`` files.
        - labels (list[str]): new channel names, one per column.
          Ignored if the length does not match.

    Returns
    -------
    np_data : NDArray[np.float64]
        Data with shape ``(n_channels, n_samples)``.
    data_df : pd.DataFrame
        Data with one column per channel.
    metadata : dict
        Metadata of the loaded data. Depending on the file type it can
        contain ``fs``, ``labels``, ``units`` and ``channel_idxs``, and
        always contains ``file_name``, ``file_dir`` and
        ``file_extension``.

    Raises
    ------
    TypeError
        If ``file_path`` is not a Path or str, or ``channel_idxs``
        contains invalid indices.
    UserWarning
        If the file extension is not supported (raised as an
        exception).
    """

    def _select_specific_channels(
        data_df: pd.DataFrame, metadata: dict, verbose: bool
    ) -> pd.DataFrame:
        """Keep only the channels in the ``channel_idxs`` kwarg.

        If ``channel_idxs`` is not given, all channels are kept. The
        ``labels`` and ``units`` entries of ``metadata`` are reduced to
        the selected channels, and ``metadata["channel_idxs"]`` is set.
        ``metadata`` is updated in place.

        Parameters
        ----------
        data_df : pd.DataFrame
            Loaded data, one column per channel.
        metadata : dict
            Metadata of the loaded data, updated in place.
        verbose : bool
            If True, print the selected channel indices.

        Raises
        ------
        TypeError
            If an index is not an int or is out of range.
        """
        channel_idxs = list(
            kwargs.get("channel_idxs", list(range(data_df.shape[1])))
        )

        if not all(
            isinstance(idx, int) and 0 <= idx < data_df.shape[1]
            for idx in channel_idxs
        ):
            msg = "channel_idxs should be a list of ints"
            raise TypeError(msg)
        data_df = data_df.iloc[:, channel_idxs]
        metadata["channel_idxs"] = channel_idxs
        for item in ["labels", "units"]:
            if item in metadata:
                metadata[item] = [metadata[item][idx] for idx in channel_idxs]
        if verbose:
            print("Selected channels:", channel_idxs)
        return data_df

    if not (isinstance(file_path, PATH_LIKE)):
        msg = "file_path should be a Path or a str."
        raise TypeError(msg)

    file_path = Path(file_path)

    # 1. Load File types: .poly5, .mat, .csv,

    data_df, metadata, file_ext = _load_by_extension(
        file_path, verbose, **kwargs
    )
    labels = kwargs.get("labels")
    data_df = _validate_channel_labels(data_df, labels, verbose)
    # 2. Select specific channels
    if not file_ext.startswith("adi"):
        data_df = _select_specific_channels(data_df, metadata, verbose)

    # 3. Convert remaining float channels to numpy array
    np_data = np.flipud(np.rot90(data_df.to_numpy(), axes=(0, 1)))

    for item in ["fs", "labels", "units"]:
        if item not in metadata:
            print(f"Warning: Metadata {item} not found. Set it manually.")

    return np_data, data_df, metadata


def load_poly5(
    file_path: PATH_LIKE, verbose: bool = True
) -> tuple[pd.DataFrame, dict]:
    """Load a .Poly5 file as a pandas DataFrame and extract metadata.

    This function loads a .Poly5 file and returns the data as a pandas
    DataFrame. The function also returns metadata such as the sampling rate,
    loaded channels, and units.

    Parameters
    ----------
    file_path : Path | str
        Path to the .Poly5 file to be loaded.
    verbose : bool, optional, default = True
        If True, print verbose output. Defaults to True.

    Returns
    -------
    data_df : pandas.DataFrame
        The loaded data as a pandas DataFrame.
    metadata : dict
        Metadata of the loaded data.

    """
    if verbose:
        print("Loading .Poly5 ...")
    poly5_data = Poly5Reader(file_path, verbose=verbose)
    if verbose:
        print("Loaded .Poly5, extracting data ...")
    n_samples = poly5_data.num_samples
    loaded_data = poly5_data.samples[:, :n_samples]
    metadata = {
        "fs": poly5_data.sample_rate,
        "labels": poly5_data.ch_names,
        "units": poly5_data.ch_unit_names,
    }
    data_df = pd.DataFrame(loaded_data.T, columns=pd.Index(metadata["labels"]))
    if verbose:
        print("Loading data completed")

    return data_df, metadata


def load_mat(
    file_path: PATH_LIKE, key_name: str, verbose: bool = True
) -> tuple[pd.DataFrame, dict]:
    """Load a .mat file as a pandas DataFrame and extract metadata.

    This function loads a .mat file and returns the data as a pandas
    DataFrame. The function also returns metadata such as the sampling rate,
    loaded channels, and units.

    Parameters
    ----------
    file_path : Path or str
        Path to the file to be loaded
    key_name : str
        Key name for .mat files
    verbose : bool, optional, default = True
        Print verbose output (Default value = True)


    Returns
    -------
    data_df : pandas.DataFrame
        The loaded data as a pandas DataFrame.
    metadata : dict
        Metadata of the loaded data.

    """
    if verbose:
        print("Loading .mat ...")
    mat_dict = sio.loadmat(file_path, mdict=None, appendmat=False)
    if verbose:
        print("Loaded .mat, extracting data ...")
    if isinstance(key_name, str):
        loaded_data = mat_dict[key_name]
        if loaded_data.shape[0] > loaded_data.shape[1]:
            loaded_data = np.rot90(loaded_data)
            if verbose:
                print("Transposed loaded data.")
        data_df = pd.DataFrame(loaded_data.T)
        print("Loading data completed")
    else:
        msg = "No key_name provided."
        raise TypeError(msg)

    return data_df, {}


def _has_header(file_path: PATH_LIKE, nrows: int = 20) -> bool:
    """Guess whether a CSV file starts with a header row.

    Reads the first ``nrows`` rows twice, once with the first row as
    data and once as a header. If the column dtypes differ, the first
    row is assumed to be a header (e.g. text above numeric columns).

    Parameters
    ----------
    file_path : Path | str
        Path to the CSV file.
    nrows : int, optional
        Number of rows to inspect. Default is 20.

    Returns
    -------
    bool
        True if the first row looks like a header.
    """
    df = pd.read_csv(file_path, header=None, nrows=nrows)
    df_header = pd.read_csv(file_path, nrows=nrows)
    return tuple(df.dtypes) != tuple(df_header.dtypes)


def _chech_row_wise(file_path: PATH_LIKE, nrows: int = 20) -> bool:
    """Guess whether a CSV file is column-oriented.

    Despite the name, this returns True for column-oriented files (one
    sample per line) and False for row-oriented files (one channel per
    line). A line is counted as long if it has more characters than the
    file has lines. The file is considered row-oriented if more than
    ``nrows // 2`` of the first lines are long, or if every line is.

    Parameters
    ----------
    file_path : Path | str
        Path to the CSV file.
    nrows : int, optional
        Number of lines to inspect. Default is 20.

    Returns
    -------
    bool
        True if the file looks column-oriented, False if it looks
        row-oriented.
    """
    file_path = Path(file_path)
    with file_path.open("r") as f:
        n_lines = sum(1 for _ in f)

    with file_path.open("r") as f:
        col_lg_row = 0
        for i, line in enumerate(f):
            if len(line) > n_lines:
                col_lg_row += 1
            if i > nrows or col_lg_row > nrows:
                break
        return not (col_lg_row > nrows // 2 or col_lg_row == n_lines)


def load_csv(
    file_path: PATH_LIKE, force_col_reading: bool, verbose: bool = True
) -> tuple[pd.DataFrame, dict]:
    """Load a .csv file as a pandas DataFrame and extract metadata.

    This function loads a .csv file and returns the data as a pandas
    DataFrame. The function also returns metadata such as the loaded channels.

    Parameters
    ----------
    file_path : Path or str
        Path to the file to be loaded
    force_col_reading : bool
        Force column reading for row based .csv files
    verbose : bool, optional, default = True
        Print verbose output (Default value = True)

    Returns
    -------
    data_df : pandas.DataFrame
        The loaded data as a pandas DataFrame.
    metadata : dict
        Metadata of the loaded data.
    """
    file_path = Path(file_path)
    if verbose:
        print("Loading .csv ...")
    row_wise = _chech_row_wise(file_path, nrows=20)
    if (row_wise is False) and (force_col_reading is not True):
        msg = (
            "The provided .csv is row based. This could yield "
            "significant loading durations. If you want to "
            "proceed, set force_col_reading=True"
        )
        raise UserWarning(msg)

    metadata = {}
    if row_wise and _has_header(file_path):
        data_df = pd.read_csv(file_path)
        if verbose:
            print("Loaded .csv, extracting data ...")
        metadata["labels"] = data_df.columns.values
    else:
        if verbose:
            print("Loaded .csv, extracting data ...")
        csv_data = pd.read_csv(file_path, header=None)
        data_df = pd.DataFrame(csv_data.to_numpy())
    print("Loading data completed")

    return data_df, metadata


def load_npy(
    file_path: PATH_LIKE, verbose: bool = True
) -> tuple[pd.DataFrame, dict]:
    """Load a .npy file and returns the data as a numpy array.

    Parameters
    ----------
    file_path : Path or str
        Path to the file to be loaded
    verbose : bool, optional
        Print verbose output (Default value = True)

    Returns
    -------
    data_df : pandas.DataFrame
        The loaded data as a pandas DataFrame.
    metadata : dict
        Metadata of the loaded data.

    """
    print("Loaded .npy, extracting data ...")
    np_data = np.load(file_path)
    if np_data.shape[0] > np_data.shape[1]:
        np_data = np.rot90(np_data)
        if verbose:
            print("Transposed loaded data.")
    data_df = pd.DataFrame(np_data)
    metadata = {}

    return data_df, metadata


def load_adicht(
    file_path: PATH_LIKE,
    record_idx: int,
    channel_idxs: list[int] | None = None,
    resample_channels: dict[int, int] | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Load a .adicht file and returns the data as a numpy array.

    Parameters
    ----------
    file_path : Path or str
        Path to the file to be loaded
    record_idx : int
        Index of the record to be loaded
    channel_idxs : list[int], optional
        List of channel indices to be loaded. Defaults to all channels.
    resample_channels : dict[int, int], optional
        Dictionary mapping channel indices to their new sampling rates.
        If None, no resampling is performed. Defaults to None.
    verbose : bool, optional, default = True
        Print verbose output (Default value = True)

    Returns
    -------
    data_df : pandas.DataFrame
        The loaded data as a pandas DataFrame.
    metadata : dict
        The extracted metadata.
    """
    if platform.system() != "Windows":
        msg = "AdichtReader only availabe on Windows."
        raise UserWarning(msg)
        return pd.DataFrame(), {}
    from resurfemg.data_connector.adicht_reader import AdichtReader  # noqa: PLC0415

    if verbose:
        print("Loading .adicht ...")

    # Extract the data
    if verbose:
        print("Loaded .adicht, extracting data ...")
    adicht_data = AdichtReader(str(file_path))
    if verbose:
        adicht_data.print_metadata()
    adi_meta = adicht_data.generate_metadata()
    if channel_idxs is None:
        channel_idxs = list(adicht_data.channel_map.keys())
    fs_sel = [adi_meta[idx]["fs"][0] for idx in channel_idxs]
    if len(set(fs_sel)) > 1:
        warnings.warn(
            """\nMultiple sampling rates detected, which cannot be parsed into
            one numpy array. Please specify the channel_idxs to select a
            subset of channels with the same sampling rate or resample
            channels with the resample_channels argument.\n"""
        )
        max_fs = max(fs_sel)
        channel_idxs = [i for i, fs in enumerate(fs_sel) if fs == max_fs]

    data_df, fs_emg = adicht_data.extract_data(
        channel_idxs=channel_idxs,
        record_idx=record_idx,
        resample_channels=resample_channels,
    )
    metadata = {
        "fs": fs_emg,
        "channel_idxs": channel_idxs,
        "labels": adicht_data.get_labels(channel_idxs),
        "units": adicht_data.get_units(channel_idxs, record_idx),
        "record_id": record_idx,
    }
    if verbose:
        print("Loading data completed")

    return data_df, metadata


def poly5unpad(to_be_read: PATH_LIKE) -> NDArray[np.float64]:
    """Convert a Poly5 read into an array without padding.

    This padding is a quirk in the python Poly5 interface that pads with
    zeros on the end.

    Parameters
    ----------
    to_be_read : Path or str
        Filename of python read Poly5

    Returns
    -------
    read_samples : NDArray[np.float64]
        Unpadded array

    """
    read_object = Poly5Reader(str(to_be_read))
    sample_number = read_object.num_samples
    return read_object.samples[:, :sample_number]


def load_biopac_txt(
    path: str,
    verbose: bool = True,  # noqa: ARG001
) -> tuple[pd.DataFrame, dict]:
    """Load a Biopac/AcqKnowledge tab-delimited ``.txt`` export.

    The header looks like::
        Paw_EMG.gtl
        0.5 msec/sample
        3 channels
        Paw - TSD104A - Blood Pressure, DA100C
        cmH2O
        EMGdi - EMG100C
        mV
        EMGps - EMG100C
        mV
        CH1<TAB>CH2<TAB>CH3
        3571881<TAB>3571887<TAB>3571887
        <numeric data rows...>

    i.e. a title line, a ``msec/sample`` sampling-interval line, a
    ``N channels`` line, then two lines per channel (label, unit), a ``CHn``
    column header, a per-channel sample-count row, and finally the samples.
    Returns the same ``(array, dataframe, metadata)``-shaped dict as
    :meth:`ReSurfEMG.load`, with ``array`` channel-major
    ``(n_channels, n_samples)`` and ``metadata["fs"]`` populated.

    Fluxmed header:
        FluxView - FluxMed acquisition system
        Signal file
        Serial Number	:
        SW version:	1.35h-OX-CO2	File version:	1.15
        Sampling rate:	256 Hz
        Time	Flow	Volume	Paw	Pes	Ptpulm	Pga	Ptdiaf	CO2
        Sec	l/min	ml	cmH2O	cmH2O	cmH2O	cmH2O	cmH2O	mmHg
            <numeric data rows...>

    """
    with Path.open(Path(path), encoding="utf-8", errors="replace") as handle:
        header: list[str] = [handle.readline().rstrip("\n") for _ in range(7)]

    recording_name = header[0].strip()
    if "EMG" in recording_name:
        time_delta, time_unit = (
            float(header[1].split()[0]),
            header[1].split()[1],
        )
        fs = (
            1000.0 / time_delta
            if time_unit.lower() == "msec/sample"
            else 1.0 / time_delta
        )
        n_channels = int(header[2].split()[0])

        labels: list[str] = []
        units: list[str] = []
        with Path.open(
            Path(path), encoding="utf-8", errors="replace"
        ) as handle:
            for _ in range(3):
                handle.readline()
            for _ in range(n_channels):
                label_line = handle.readline().rstrip("\n")
                unit_line = handle.readline().rstrip("\n")
                # "Paw - TSD104A - Blood Pressure, DA100C" -> "Paw"
                labels.append(label_line.split(" - ")[0].strip())
                units.append(unit_line.strip())
            column_header = [
                name.strip()
                for name in handle.readline().rstrip("\n").split("\t")
            ]
        skiprows = 3 + 2 * n_channels + 2
        decimal = "."
        first_column = column_header[0] if column_header else ""
        has_time_column = bool(
            first_column
        ) and not first_column.upper().startswith("CH")
        first_channel_column = 1 if has_time_column else 0
    else:
        fs = float(header[4].split()[2])
        n_channels = len(header[5].split())
        column_header = labels = [
            name.strip() for name in header[5].split()
        ]  # first column is time
        units = [name.strip() for name in header[6].split()]
        decimal = ","
        skiprows = 7
        first_channel_column = 0
        has_time_column = False
        first_column = 0

    # 3 title/rate/channel lines + 2 lines per channel + column-header row
    # + per-channel sample-count row precede the numeric samples.
    dataframe = pd.read_csv(
        path,
        sep="\t",
        skiprows=skiprows,
        names=labels,
        usecols=range(first_channel_column, first_channel_column + n_channels),
        engine="c",
        decimal=decimal,
    )

    metadata = {
        "fs": fs,
        "labels": labels,
        "units": units,
        "file_name": Path(path).name,
        "file_dir": str(Path(path).parent),
        "file_extension": "txt",
        "recording_name": recording_name,
    }
    if has_time_column:
        metadata["skipped_time_column"] = first_column
    return dataframe, metadata


def matlab5_jkmn_to_array(file_name: PATH_LIKE) -> NDArray[np.float64]:
    """LEGACY FUNCTION.

    This file reads matlab5 files as produced in the Jonkman laboratory, on the
    Biopac system and returns arrays in the format and shape our the ReSurfEMG
    functions work on.

    Parameters
    ----------
    file_name : Path | str
        Filename of matlab5 files

    Returns
    -------
    read_samples : NDArray[np.float64]
        Arrayed data

    """
    file = sio.loadmat(str(file_name), mdict=None, appendmat=False)
    arrayed = np.rot90(file["data_emg"])
    output_copy = arrayed.copy()
    arrayed[4] = output_copy[0]
    arrayed[3] = output_copy[1]
    arrayed[1] = output_copy[3]
    arrayed[0] = output_copy[4]
    return arrayed


def csv_from_jkmn_to_array(file_name: PATH_LIKE) -> NDArray[np.float64]:
    """LEGACY FUNCTION.

    This file reads csv files as produced in the Jonkman laboratory, on the
    Biopac system and returns arrays in the format and shape our the ReSurfEMG
    functions work on.

    Parameters
    ----------
    file_name : Path | str
        Filename of csv files

    Returns
    -------
    arrayed : NDArray[np.float64]
        Arrayed data

    """
    file = pd.read_csv(file_name)
    new_df = (
        file.T.reset_index()
        .T.reset_index(drop=True)
        .set_axis([f"lead.{i + 1}" for i in range(file.shape[1])], axis=1)
    )
    arrayed = np.rot90(new_df)
    return np.flipud(arrayed)


def poly_dvrman(file_name: PATH_LIKE) -> NDArray[np.float64]:
    """LEGACY FUNCTION.

    This is a function to read in Duiverman type Poly5 files, which has 18
    layers/pseudo-leads, and return an array of the twelve  unprocessed leads
    for further pre-processing. The leads eliminated were RMS calculated on
    other leads (leads 6-12). The expected organization returned is from leads
    0-5 EMG data, then the following leads
    # 6 Paw: airway pressure (not always recorded)
    # 7 Pes: esophageal pressure (not always recorded)
    # 8 Pga: gastric pressure (not always recorded)
    # 9 RR: respiratory rate I guess (very unreliable)
    # 10 HR: heart rate
    # 11 Tach: number of breath (not reliable).

    Parameters
    ----------
    file_name : Path | str
        Filename of Poly5 Duiverman type file

    Returns
    -------
    data_samples : NDArray[np.float64]
        Arrayed data

    """
    data_samples = Poly5Reader(file_name)
    return np.vstack([data_samples.samples[:6], data_samples.samples[12:]])


def dvrmn_csv_to_array(file_name: PATH_LIKE) -> NDArray[np.float64]:
    """LEGACY FUNCTION.

    Transform an already preprocessed csv from the Duiverman lab into an EMG
    in the format our other functions can work on it. Note that some
    preprocessing steps are already applied so pipelines may need adjusting.

    Parameters
    ----------
    file_name : Path | str
        Filename of csv file

    Returns
    -------
    arrayed : NDArray[np.float64]
        Arrayed data

    """
    file = pd.read_csv(file_name)
    new_df = file.drop(["Events", "Time"], axis=1)
    arrayed = np.rot90(new_df)
    return np.flipud(arrayed)


def dvrmn_csv_freq_find(file_name: PATH_LIKE) -> int:
    """LEGACY FUNCTION.

    Extract the sampling rate of a Duiverman type csv of EMG. Note
    this data may be resampled down by a factor of 10.

    Parameters
    ----------
    file_name : Path | str
        Filename of csv file

    Returns
    -------
    sampling_frequency : int
        Detected sampling frequency

    """
    file = pd.read_csv(file_name)
    sample_points = len(file)
    time_string = file["Time"][sample_points - 1]
    seconds = float(time_string[5:10])
    minutes = float(time_string[2:4])
    hours = int(time_string[0:1])
    sum_time = (hours * 3600) + (minutes * 60) + seconds
    return round(sample_points / sum_time)
