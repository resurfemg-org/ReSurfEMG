"""Class for loading timeseries data from an ADInstruments device.

The class AdichtReader is designed to load EMG data from an ADInstruments
device using the .adicht file format (LabChart) and prepares it for use in
ReSurfEMG. The foundation of the AdichtReader class is the repository
'adinstruments_sdk_python' by Jim Hokanson, available at:
https://github.com/JimHokanson/adinstruments_sdk_python.

An example of how to use this class is provided in the main block of this file.
This example executes only if the script is run directly by the Python
interpreter and not when imported as a module.

The underlying SDK is Windows-only, so this module can be imported on any
platform but AdichtReader can only be instantiated on Windows.
"""  # noqa: CPY001

import platform
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from prettytable import PrettyTable

from resurfemg.helper_functions.math_operations import get_dict_key_where_value

if platform.system() == "Windows":
    import adi

    if TYPE_CHECKING:
        from adi.read import File as AdiFile


class AdichtReader:
    """Load timeseries data from an ADInstruments LabChart file.

    Class for loading timeseries data from an ADInstruments device using
    the .adicht/.adidat/.adibin file formats (LabChart, BIOPAC) and prepare it
    for use in ReSurfEMG.

    Based on the 'adinstruments_sdk_python' repository by Jim Hokanson,
    available at: https://github.com/JimHokanson/adinstruments_sdk_python.
    Channels and records can be selected either by index (position in
    the file, starting at 0) or by ID (the identifier assigned by the
    SDK). Methods that accept both take one or the other, not both.

    Parameters
    ----------
    file_path : str
        Path to the ADInstruments file.

    Attributes
    ----------
    file_path : str
        Path to the loaded file.
    adicht_data : adi.read.File
        SDK reader object for the file.
    channel_map : dict[int, int]
        Maps channel index to channel ID.
    record_map : dict[int, int]
        Maps record index to record ID.
    metadata : list[dict[str, Any]]
        Per-channel metadata. Only set after :meth:`generate_metadata`
        or :meth:`print_metadata` has been called.
    metadata_table : PrettyTable
        Printable table of the metadata. Only set after
        :meth:`generate_metadata` or :meth:`print_metadata` has been called.

    Raises
    ------
    ImportError
        If not running on Windows.
    FileNotFoundError
        If ``file_path`` does not exist.
    ValueError
        If ``file_path`` is not a file.
    RuntimeError
        If the SDK fails to read the file.
    """

    def __init__(self, file_path: str) -> None:
        """Validate the file path and load the file.

        See the class docstring for parameters and raised exceptions.
        """
        if platform.system() != "Windows":
            msg = "AdichtReader is only available on Windows."
            raise ImportError(msg)
        self.file_path = file_path
        self.metadata: list[
            dict[str, Any]
        ]  # List of metadata dicts per channel
        self.metadata_table: (
            PrettyTable  # PrettyTable object for displaying metadata
        )
        self.channel_map: dict[
            int, int
        ]  # Dictionary mapping channel names to IDs
        self.adicht_data: AdiFile  # pyright: ignore[reportPossiblyUnboundVariable] # Reader object for the file
        self.record_map: dict[int, int]  # Dictionary mapping record idx to IDs

        self._validate_file_path()
        self._initialize_reader()
        self._initialize_channel_map()
        self._initialize_record_map()

    def _validate_file_path(self) -> None:
        """Check that ``self.file_path`` exists and is a file.

        Raises
        ------
        FileNotFoundError
            If the path does not exist.
        ValueError
            If the path exists but is not a file.
        """
        if not Path(self.file_path).exists():
            msg = f"The file '{self.file_path}' was not found."
            raise FileNotFoundError(msg)
        if not Path(self.file_path).is_file():
            msg = f"The path '{self.file_path}' does not refer to a file."
            raise ValueError(msg)

    def _initialize_reader(self) -> None:
        """Load the file with the SDK into ``self.adicht_data``.

        Raises
        ------
        RuntimeError
            If the SDK fails to read the file.
        """
        try:
            self.adicht_data = adi.read_file(self.file_path)  # pyright: ignore[reportPossiblyUnboundVariable]
        except Exception as e:
            msg = f"Error loading the file: {e}"
            raise RuntimeError(msg) from e

    def _initialize_channel_map(self) -> None:
        """Build ``self.channel_map``, mapping channel index to ID."""
        self.channel_map = {
            i: channel.id
            for i, channel in enumerate(self.adicht_data.channels)
        }

    def _initialize_record_map(self) -> None:
        """Build ``self.record_map``, mapping record index to ID."""
        self.record_map = {
            i: record.id for i, record in enumerate(self.adicht_data.records)
        }

    def __repr__(self) -> str:
        return f"<AdichtReader(file_path={self.file_path})>"

    def generate_metadata(self) -> list[dict[str, Any]]:
        """Build per-channel metadata and store it on the instance.

        Collects ID, name, record count, and per-record sample counts,
        sampling rates, time steps and units for every channel in the
        ADInstruments file. The result is stored in ``self.metadata``
        and, as a printable table, in ``self.metadata_table``.

        Returns
        -------
        list[dict[str, Any]]
            One dict per channel, in file order, with keys:

            - ``idx`` : int, position in ``adicht_data.channels``
            - ``id`` : int, channel ID
            - ``name`` : str, channel name
            - ``records`` : int, number of records
            - ``samples`` : list[int], samples per record
            - ``fs`` : list[float], sampling rate per record (Hz)
            - ``time_step`` : list[float], sample interval per record (s)
            - ``units`` : list[str], units per record
        """
        table = PrettyTable()
        table.field_names = [
            "idx",
            "Channel ID",
            "Name",
            "Records",
            "Samples",
            "Sampling Rate (Hz)",
            "timestep (s)",
            "Units",
        ]
        table.align["Name"] = "l"

        channel_info: list[dict[str, Any]] = []
        for idx, channel in enumerate(self.adicht_data.channels):
            info = {
                "idx": idx,
                "id": channel.id,
                "name": channel.name,
                "records": channel.n_records,
                "samples": channel.n_samples,
                "fs": channel.fs,
                "time_step": channel.dt,
                "units": channel.units,
            }
            channel_info.append(info)
            table.add_row(
                [
                    idx,
                    channel.id,
                    channel.name,
                    channel.n_records,
                    ", ".join(map(str, channel.n_samples)),
                    ", ".join(map(str, channel.fs)),
                    ", ".join(map(str, channel.dt)),
                    channel.units,
                ]
            )
        self.metadata = channel_info
        self.metadata_table = table
        return channel_info

    def print_metadata(self) -> None:
        """Print a table of channel metadata for the ADInstruments file.

        Regenerates the metadata with :meth:`generate_metadata` (which
        also updates ``self.metadata`` and ``self.metadata_table``)
        and prints the table to stdout. Values that vary per record are
        shown comma-separated.
        """
        _ = self.generate_metadata()
        print("Available channels and metadata:")
        print(self.metadata_table)

    def get_labels(
        self,
        channel_idxs: list[int] | None = None,
        channel_ids: list[int] | None = None,
    ) -> list[str]:
        """Return the names of the given channels.

        Channels are selected by index (``channel_idxs``) or by ID
        (``channel_ids``). One of the two must be given.

        Parameters
        ----------
        channel_idxs : list[int] | None, optional
            Indices of the channels to query.
        channel_ids : list[int] | None, optional
            IDs of the channels to query. Alternative to ``channel_idxs``.

        Returns
        -------
        list[str]
            Channel name for each channel, in the same order as the requested
            channels.

        Raises
        ------
        ValueError
            If neither ``channel_idxs`` nor ``channel_ids`` is given.
        """
        _channel_idxs = self._get_channel_idx(
            channel_ids=channel_ids,
            channel_idxs=channel_idxs,
        )
        return [self.adicht_data.channels[idx].name for idx in _channel_idxs]

    def _get_channel_idx(
        self,
        channel_ids: list[int] | None = None,
        channel_idxs: list[int] | None = None,
    ) -> list[int]:
        """Resolve a channel selection to a list of channel indices.

        If ``channel_idxs`` is given it is returned unchanged. If
        ``channel_ids`` is given, each ID is looked up in
        ``self.channel_map``; IDs with no matching channel are dropped.

        Parameters
        ----------
        channel_ids : list[int] | None, optional
            Channel IDs to convert to indices.
        channel_idxs : list[int] | None, optional
            Channel indices, returned as-is.

        Returns
        -------
        list[int]
            Channel indices. Empty if both arguments are given.

        Raises
        ------
        ValueError
            If neither argument is given.
        """
        if channel_ids is not None and channel_idxs is None:
            return [
                int(key)
                for _id in channel_ids
                if (key := get_dict_key_where_value(self.channel_map, _id))
                is not None
            ]
        if channel_ids is None and channel_idxs is not None:
            return channel_idxs
        if channel_ids is None and channel_idxs is None:
            msg = "Either channel_id or channel_idx must be set."
            raise ValueError(msg)
        return []

    def _get_record_idx(
        self,
        record_id: int | None = None,
        record_idx: int | None = None,
    ) -> int:
        """Resolve a record selection to a record index.

        If ``record_idx`` is given it is returned unchanged. If
        ``record_id`` is given, it is looked up in ``self.record_map``.

        Parameters
        ----------
        record_id : int | None, optional
            Record ID to convert to an index.
        record_idx : int | None, optional
            Record index, returned as-is.

        Returns
        -------
        int
            Record index. ``0`` if both arguments are given.

        Raises
        ------
        ValueError
            If neither argument is given.
        """
        if record_id is not None and record_idx is None:
            return get_dict_key_where_value(self.record_map, record_id)
        if record_id is None and record_idx is not None:
            return record_idx
        if record_id is None and record_idx is None:
            msg = "Either record_id or record_idx must be set."
            raise ValueError(msg)
        return 0

    def get_units(
        self,
        channel_idxs: list[int] | None = None,
        record_idx: int | None = None,
        channel_ids: list[int] | None = None,
        record_id: int | None = None,
    ) -> list[str]:
        """Return the measurement units of the given channels in one record.

        Channels are selected by index (``channel_idxs``) or by ID
        (``channel_ids``), and the record by index (``record_idx``) or
        by ID (``record_id``). One selector of each pair must be given.

        Parameters
        ----------
        channel_idxs : list[int] | None, optional
            Indices of the channels to query.
        record_idx : int | None, optional
            Index of the record to query.
        channel_ids : list[int] | None, optional
            IDs of the channels to query. Alternative to
            ``channel_idxs``.
        record_id : int | None, optional
            ID of the record to query. Alternative to ``record_idx``.

        Returns
        -------
        list[str]
            Unit string for each channel (e.g. ``"mV"``, ``"cmH2O"``),
            in the same order as the requested channels.

        Raises
        ------
        ValueError
            If no channel selector or no record selector is given.
        """
        _channel_idxs = self._get_channel_idx(
            channel_ids=channel_ids,
            channel_idxs=channel_idxs,
        )
        _record_idx = self._get_record_idx(
            record_id=record_id, record_idx=record_idx
        )
        return [
            self.adicht_data.channels[idx].units[_record_idx]
            for idx in _channel_idxs
        ]

    def resample_channel(
        self,
        fs_target: int,
        channel_idx: list[int] | int | None = None,
        record_idx: int | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """Resample one channel of one record to a target sampling rate.

        The channel is selected by index (``channel_idx``) or by ID
        (``channel_id`` kwarg), and the record by index (``record_idx``)
        or by ID (``record_id`` kwarg). Its signal is linearly
        interpolated onto a uniform time grid at ``fs_target``.

        Parameters
        ----------
        fs_target : int
            Target sampling rate in Hz.
        channel_idx : list[int] | int | None, optional
            Index of the channel to resample. If a list is given, only
            the first channel is used. Ignored if ``channel_id`` is
            passed in ``kwargs``.
        record_idx : int | None, optional
            Index of the record to resample. Ignored if ``record_id``
            is passed in ``kwargs``.
        **kwargs
            Alternative selectors by ID instead of index:

            - channel_id (int, optional): ID of the channel to resample.
            - record_id (int, optional): ID of the record to resample.

        Returns
        -------
        pd.DataFrame
            Single-column DataFrame named after the channel, indexed by
            a ``TimedeltaIndex`` (time from record start) with spacing
            ``1 / fs_target`` seconds.

        Raises
        ------
        ValueError
            If no channel or record selector is given, or if the the resolved
            channel is not in ``self.channel_map``.
        UserWarning
            If ``fs_target`` equals the channel's original sampling rate
            (raised as an exception, not emitted as a warning).

        Notes
        -----
        The output length is ``int(n_samples * fs_target / fs_original)``,
        so it is truncated, not rounded. Values between original samples
        are filled by linear interpolation; no anti-aliasing filter is
        applied before downsampling.
        """
        _channel_idx = self._get_channel_idx(
            channel_ids=kwargs.get("channel_id"),
            channel_idxs=cast("list[int] | None", channel_idx),
        )[0]
        _record_idx = self._get_record_idx(
            record_id=kwargs.get("record_id"),
            record_idx=record_idx,
        )
        # Check that the channel exists
        if _channel_idx not in self.channel_map:
            msg = f"Channel ID '{_channel_idx}' is invalid."
            raise ValueError(msg)

        # Load the channel and check its original sampling rate
        _channel = self.adicht_data.channels[_channel_idx]
        if fs_target == 1 / _channel.dt[_record_idx]:
            msg = "target_rate equals current_rate"
            raise UserWarning(msg)

        # Load the record into a DataFrame with a time index
        df = pd.DataFrame(
            {_channel.name: _channel.get_data(self.record_map[_record_idx])}
        )
        df.index = pd.to_timedelta(
            df.index * _channel.dt[_record_idx], unit="s"
        )

        # Sample interval at the target rate
        dt_target_timedelta = pd.to_timedelta(1 / fs_target, unit="s")

        fs_original = _channel.fs[_record_idx]
        n_samples_target = int(
            _channel.n_samples[_record_idx] * (fs_target / fs_original)
        )

        # Create an empty DataFrame with target sample rate
        timedelta_index = pd.to_timedelta(
            np.arange(n_samples_target) * dt_target_timedelta.value
        )
        empty_df = pd.DataFrame(
            index=timedelta_index, columns=pd.Index([_channel.name])
        )
        empty_df[_channel.name] = np.nan

        # Merge both grids, interpolate, and keep the target grid
        df_combined = empty_df.combine_first(df)
        df_combined = df_combined.interpolate(method="linear")
        return df_combined.resample(dt_target_timedelta).interpolate(
            method="linear"
        )

    def extract_data(
        self,
        channel_idxs: list[int] | None = None,
        record_idx: int | None = None,
        resample_channels: dict[int, int] | None = None,
        **kwargs,
    ) -> tuple[pd.DataFrame, int]:
        """Extract data from the given channels of one record.

        Channels are selected by index (``channel_idxs``) or by ID
        (``channel_ids`` kwarg), and the record by index (``record_idx``)
        or by ID (``record_id`` kwarg). Channels listed in
        ``resample_channels`` are linearly resampled with
        :meth:`resample_channel` before being combined.

        All output channels must end up at the same sampling rate. At
        least one selected channel must not be resampled: its native
        rate and time step define the output time index. Resampling
        every channel to a new rate is therefore not supported.

        Parameters
        ----------
        channel_idxs : list[int] | None, optional
            Indices of the channels to extract.
        record_idx : int | None, optional
            Index of the record to extract.
        resample_channels : dict[int, int] | None, optional
            Maps channel index to target sampling rate in Hz, e.g.
            ``{1: 2000, 3: 2000}`` resamples channels 1 and 3 to 2 kHz.
            Channels not listed keep their native rate.
        **kwargs
            Alternative selectors by ID instead of index:

            - channel_ids (list[int], optional): IDs of the channels to
                extract.
            - record_id (int, optional): ID of the record to extract.

        Returns
        -------
        df : pd.DataFrame
            DataFrame with one column per channel, named after the channel,
            indexed by a ``TimedeltaIndex`` (time from record start).
        fs_out : int
            Sampling rate of the output in Hz, taken from the first
            non-resampled channel.

        Raises
        ------
        ValueError
            If no channel or record selector is given, if a channel index is
            invalid, or if the output channels have different sampling rates.
        """
        _channel_idxs = self._get_channel_idx(
            channel_ids=kwargs.get("channel_ids"),
            channel_idxs=channel_idxs,
        )
        _record_idx = self._get_record_idx(
            record_id=kwargs.get("record_id"),
            record_idx=record_idx,
        )

        fs_out = []
        data_dict = {}
        non_resampled_channels = []
        for idx in _channel_idxs:
            if idx not in self.channel_map:
                msg = f"Channel idx '{idx}' is invalid."
                raise ValueError(msg)

            if resample_channels and idx in resample_channels:
                resampled_df = self.resample_channel(
                    resample_channels[idx], idx, _record_idx
                )

                for column in resampled_df.columns:
                    data_dict[column] = resampled_df[column].values
                fs_out.append(resample_channels[idx])
            else:
                np_data = self.adicht_data.channels[idx].get_data(
                    self.record_map[_record_idx]
                )
                channel_name = self.adicht_data.channels[idx].name
                data_dict[channel_name] = np_data
                non_resampled_channels.append(idx)
                fs_out.append(self.adicht_data.channels[idx].fs[_record_idx])

        if len(set(fs_out)) > 1:
            msg = "Output channels have different sampling rates."
            raise ValueError(msg)

        df = pd.DataFrame(data_dict)
        # Use a non-resampled channel to define the output time index
        leader_channel = self.adicht_data.channels[non_resampled_channels[0]]
        df.index = pd.to_timedelta(
            df.index * leader_channel.dt[_record_idx], unit="s"
        )

        return df, int(leader_channel.fs[_record_idx])
