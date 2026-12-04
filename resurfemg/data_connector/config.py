"""Configure ReSurfEMG data paths and check data integrity.

Copyright 2022 Netherlands eScience Center and Twente University.
Licensed under the Apache License, version 2.0. See LICENSE for details.

Provides the ``Config`` class, which reads data directory paths from a
``config.json`` file instead of hard-coding them, plus helpers to locate
the project root and to hash files for integrity checks.
"""

import hashlib
import json
import logging
import os
import textwrap
from importlib.resources import files
from pathlib import Path
from typing import ClassVar

import pandas as pd

logger = logging.getLogger(__name__)
CURRENT_DIR = Path.cwd()
BUF_SIZE = 65536


def convert_to_os_path(
    path: str,
) -> str:
    """Replace the alternative path separator with the OS separator.

    Legacy helper; prefer ``pathlib.Path`` in new code. On Windows this
    turns forward slashes into backslashes. On POSIX systems, which have
    no alternative separator, the path is returned unchanged.

    Parameters
    ----------
    path : str
        Path to convert.

    Returns
    -------
    str
        Path using only ``os.sep`` as separator.
    """
    return path.replace(os.sep if os.altsep is None else os.altsep, os.sep)


def find_project_root(
    current_dir: Path | str = CURRENT_DIR,
    marker_file: str | None = None,
    prefer_build_markers: bool = True,
) -> Path | None:
    """Walk upward from `current_dir` to find a plausible Python project root.

    Each directory from ``current_dir`` up to the filesystem root is
    checked for marker files:

    - Build markers: ``pyproject.toml``, ``setup.cfg``, ``setup.py``,
      ``poetry.lock``, ``Pipfile``, ``requirements.txt``, ``tox.ini``.
    - VCS marker: ``.git``.

    With ``prefer_build_markers=True``, the nearest directory with any
    build marker is returned; if none is found, the nearest directory
    with ``.git`` is used instead. With ``prefer_build_markers=False``,
    build markers are ignored and only ``.git`` is used.

    If ``marker_file`` is given, only that file is searched for and
    ``prefer_build_markers`` is ignored.

    Parameters
    ----------
    current_dir : Path | str, optional
        Directory to start from. Defaults to the working directory at
        the time this module was imported.
    marker_file : str | None, optional
        Name of a specific file that marks the root.
    prefer_build_markers : bool, optional
        Whether to search for build markers before falling back to
        ``.git``. Default is True.

    Returns
    -------
    candidate_by_priority : Path | None
        The absolute path of the project root, or None if no marker was
        found. If ``marker_file`` was given and not found, a message
        is also printed.

    """
    if isinstance(current_dir, str):
        current_dir = Path(current_dir)
    start = current_dir.resolve()
    if marker_file is not None:
        build_markers = {marker_file}
        vcs_markers = set()
        prefer_build_markers = True
    else:
        build_markers = {
            "pyproject.toml",
            "setup.cfg",
            "setup.py",
            "poetry.lock",
            "Pipfile",
            "requirements.txt",
            "tox.ini",
        }
        vcs_markers = {".git"}

    candidate_by_priority = None

    for current in [start, *start.parents]:
        items = set()
        if current.exists():
            items = {p.name for p in current.iterdir()}

        # Build-markers = Check intersection between items and build markers
        if prefer_build_markers and items & build_markers:
            return current

        # Record .git as a candidate (don't return immediately if preferring
        # build markers)
        if marker_file is None and items & vcs_markers:
            candidate_by_priority = candidate_by_priority or current

    # If we didn't find a build marker, use .git candidate
    if candidate_by_priority:
        return candidate_by_priority
    if marker_file is not None:
        print(f"Marker file '{marker_file}' not found in any parent directory")
    return None


class Config:
    """Configuration class for ResurfEMG data paths.

    A configuration class for ResurfEMG data paths, allowing to specify
    paths in a JSON file instead of hardcoding them within the code.

    A typical workflow would be:
    1. Create a Config object, which loads the configuration file (config.json)
        from the provided location or from default locations:
        config = Config(verbose=True)
    2. Extract a configured directory using the get_directory method:
        base_path = config.get_directory('root_data').

    If no location is specified it will try to load the configuration file from
    the default locations in the following order:
    1. ./config.json                 (current working directory)
    2. PROJECT_ROOT/config.json      (project root directory, if located)
    3. ~/.resurfemg/config.json      (user config in Windows)
    4. /etc/resurfemg/config.json    (system-wide config in Linux or OSX)

    If 'configure' is set to True, a new configuration file will be created
    at the first available location in the above list.
    If 'force' is set to True, any existing configuration file will be
    overwritten.

    For details on how to set up the configuration file, see:
    >>> print(config.usage())
        instructions on where to create a config file.
    >>> print(config.config_file_help())
        details on the config file structure.
    -----------------------------------------------------------------------

    Parameters
    ----------
    location : Path | str | None, optional
        Path to the config file. If None, the default locations above
        are searched.
    configure : bool, optional
        If True, create a new ``config.json`` from the bundled example
        before loading it. It is written to ``location`` if given,
        otherwise to the project root, otherwise to the current
        working directory. Default is False.
    verbose : bool, optional
        If True, print the resolved configuration. Default is False.
    force : bool, optional
        If True, overwrite an existing ``config.json`` when
        ``configure`` is True, and create ``root_data`` if it does not
        exist. Default is False.

    Attributes
    ----------
    repo_root : Path | None
        Project root found by :func:`find_project_root`.
    default_locations : tuple[Path, ...]
        Locations searched for ``config.json``, in order.
    default_layout : dict[str, str]
        Default directory templates, see :meth:`get_default_layout`.
    relative_paths : list[str]
        Names of directories given relative to ``root_data`` (starting
        with ``.``) in the config file.
    missing_paths : list[str]
        Names of default directories absent from the config file and
        filled in from ``default_layout``.
    required_directories : list[str]
        Directories that must be in the config file and must exist.

    Raises
    ------
    ValueError
        If no config file is found, or if it lacks a required directory
        or contains an invalid path.
    FileExistsError
        If ``configure`` is True, ``config.json`` already exists, and
        ``force`` is False.
    FileNotFoundError
        If ``root_data`` does not exist and ``force`` is False.
    NotADirectoryError
        If ``root_data`` points to a file.

    Examples
    --------
    >>> config = Config(verbose=True)
    >>> base_path = config.get_directory("root_data")
    """

    required_directories: ClassVar[list[str]] = ["root_data"]

    def __init__(
        self,
        location: Path | str | None = None,
        configure: bool = False,
        verbose: bool = False,
        force: bool = False,
    ) -> None:
        """Load, resolve and validate the configuration.

        See the class docstring for parameters and raised exceptions.
        """
        self._raw: dict[str, str]
        self._loaded: dict[str, Path]
        self.repo_root: Path | None = find_project_root()
        self.relative_paths: list[str] = []
        self.missing_paths: list[str] = []
        self.default_layout: dict[str, str] = self.get_default_layout()
        self.default_locations: tuple[Path, ...] = ()

        if isinstance(location, str):
            location = Path(location)
        if configure:
            location = self.setup_config(location=location, force=force)
        _path = self.load(location, verbose=verbose)
        self.parse_paths(_path)
        if configure:
            print(f"Created config. See and edit it at:\n {_path}\n")
        if verbose or configure:
            print("The following name-path combinations are configured:")
            self.print_config()
        self.validate(_path, force=force)

    def usage(self) -> str:
        """Provide usage instructions for configuring paths.

        Provide feedback if the paths are not configured or not configured
        correctly. It contains instructions on how to configure the paths.

        Lists the default search locations and explains how to create
        the file, automatically with ``Config(configure=True)`` or by
        hand. Also included in the error raised when no config file is
        found.

        Returns
        -------
        str
            Instructions on how to configure the paths.

        """
        return textwrap.dedent(
            """
            At initialization, the Config class looks for a configuration
            file named "config.json" at 'location' (if specified), or
            in one of the following locations (in search order):

            {}

            A "config.json" can be created automatically by running:

                ```
                config = Config(configure=True)
                ```

            This will create a "config.json" file in the first available of:
            - 'location', if provided
            - the project root, if found
            - the current working directory

            Alternatively, you can create a "config.json" file manually at any
            of above listed locations.

            For more information on how to set up the "config.json" file,
            please refer to the following help section:
                ```
                Config.config_file_help()
                ```
            """
        ).format("\n".join(str(path) for path in self.default_locations))

    def config_file_help(self) -> str:
        """Provide help on how to set up the configuration file.

        Explains the required ``root_data`` entry, the optional default
        directories, and how to override them. Also included in the
        error raised when ``root_data`` is missing from the file.

        Returns
        -------
        str
            Instructions on how to set up the configuration file.

        """
        return textwrap.dedent(
            """
            The contents of "config.json" should specify at least the
            "root_data" directory:

            {{
                "root_data": "{}"
            }}

            The directory layout is expected to be based on the "root_data"
            directory with subdirectories for different types of data.
            "root_data" is required to exist. The default directories
            "patient_data", "simulated_data", "preprocessed_data",
            "output_data", and "test_data" are optional to be included in the
            config.json file. If missing, they will be added to the returned
            config relative to "root_data".

            You can override any individual directory (or subdirectory) by
            specifying it in the config.json file.
            """
        ).format("/path/to/storage")

    def get_default_layout(self) -> dict[str, str]:
        """Return the default directory layout and set search locations.

        Values are path templates where ``{}`` is replaced by the
        resolved ``root_data`` in :meth:`parse_paths`. If the project
        root contains a ``test_data`` directory, ``test_data`` points
        there as an absolute path instead.

        Also sets ``self.default_locations``, which depends on whether
        a project root was found.

        Returns
        -------
        dict[str, str]
            Maps directory name to its default path template.
        """
        if self.repo_root is not None:
            # In the ResurfEMG project, the test data is stored in ./test_data
            test_path = self.repo_root / "test_data"
            test_data_path = (
                str(test_path) if test_path.is_dir() else "{}/test_data"
            )
            self.default_locations = (
                Path.cwd() / "config.json",
                self.repo_root / "config.json",
                Path.home() / ".resurfemg" / "config.json",
                Path("/etc/resurfemg/config.json"),
            )
        else:
            test_data_path = "{}/test_data"
            self.default_locations = (
                Path.cwd() / "config.json",
                Path.home() / ".resurfemg" / "config.json",
                Path("/etc/resurfemg/config.json"),
            )
        return {
            "root_data": "{}/not_pushed",
            "test_data": test_data_path,
            "patient_data": "{}/patient_data",
            "simulated_data": "{}/simulated",
            "preprocessed_data": "{}/preprocessed",
            "output_data": "{}/output",
        }

    def load(
        self, location: Path | str | None = None, verbose: bool = False
    ) -> Path:
        """Find and read the configuration file.

        Reads ``location`` if given, otherwise the first existing file
        in ``self.default_locations`` (see the class docstring for the
        order). The raw contents are stored in ``self._raw``.

        Parameters
        ----------
        location : Path | str | None, optional
            Path to the config file. If None, the default locations
            are searched.
        verbose : bool, optional
            If True, log the path of the loaded file at INFO level.
            Default is False.

        Returns
        -------
        Path
            Path of the loaded config file.

        Raises
        ------
        ValueError
            If no config file is found. The message lists the paths
            tried and the output of :meth:`usage`.
        json.JSONDecodeError
            If the config file is not valid JSON.
        """
        locations = (
            [Path(location)]
            if location is not None
            else self.default_locations
        )
        _failed_paths = []
        for _path in locations:
            try:
                with _path.open() as f:
                    self._raw = json.load(f)
            except FileNotFoundError:
                _failed_paths.append(_path)
                continue
            if verbose:
                logger.info("Loaded config file from:\n%s", _path)
            break
        else:
            msg = (
                "Config file not found in any of the following locations:\n"
                + "\n".join(str(p) for p in _failed_paths)
                + "\n\n"
                + self.usage()
            )
            raise ValueError(msg)
        return _path

    def parse_paths(self, _path: Path) -> None:
        """Resolve the paths in the loaded configuration.

        Fills ``self._loaded``, mapping directory names to paths:

        - A relative ``root_data`` is resolved against the directory
          containing the config file.
        - ``{}`` in a value is replaced by the resolved ``root_data``.
        - Values starting with ``.`` are resolved against ``root_data``.
        - Other values are used as given.
        - Default directories missing from the config file are filled
          in from ``self.default_layout``.

        Also updates ``self.relative_paths`` and ``self.missing_paths``.

        Parameters
        ----------
        _path : Path
            Path of the loaded config file.

        Raises
        ------
        ValueError
            If a required directory is missing, or a path is empty or
            not a string.
        """
        # Check if user specified all required directories.
        for directory in self.required_directories:
            if directory not in self._raw:
                msg = (
                    f'Missing required directory "{directory}" in config file.'
                    f"\nThe config file was loaded from:\n {_path}\n"
                    + self.config_file_help()
                )
                raise ValueError(msg)

        # Convert all paths to OS readable paths.
        root = Path(self._raw["root_data"])
        if not root.is_absolute():
            root = (Path(_path).resolve().parent / root).resolve()
        self.missing_paths = sorted(set(self.default_layout) - set(self._raw))
        self.relative_paths = []
        self._loaded = {"root_data": root}
        # User values override the defaults; defaults back-fill the rest.
        # Default values are "{}/..." templates or an absolute test_data path.
        for key, value in {**self.default_layout, **self._raw}.items():
            if key == "root_data":
                continue
            if not isinstance(value, str) or not value:
                msg = f'Invalid path for "{key}" in config file: {value!r}'
                raise ValueError(msg)
            if "{}" in value:
                value = value.format(root)  # noqa: PLW2901
            if value.startswith("."):
                self._loaded[key] = (root / value).resolve()
                self.relative_paths.append(key)
            else:
                self._loaded[key] = Path(value)

    def validate(self, _path: Path, force: bool = False) -> None:
        """Check that the required directories exist.

        Parameters
        ----------
        _path : Path
            Path of the loaded config file, used in error messages.
        force : bool, optional
            If True, create missing required directories instead of
            raising. Default is False.

        Raises
        ------
        FileNotFoundError
            If a required directory does not exist and ``force`` is
            False.
        NotADirectoryError
            If a required directory points to a file.
        """
        for req_dir in self.required_directories:
            dir_path = self._loaded[req_dir]
            if dir_path.is_dir():
                continue
            if dir_path.exists():
                msg = (
                    f'Required directory "{req_dir}" points to a file, not a '
                    f"directory:\n {dir_path}\n"
                    f"Edit the config file at:\n {_path}\n"
                )
                raise NotADirectoryError(msg)
            if force:
                dir_path.mkdir(parents=True, exist_ok=True)
                print(
                    f"Created required directory at:\n {req_dir}: {dir_path}\n"
                )
                continue
            msg = " ".join(
                [
                    f"Required directory '{req_dir}' specified in ",
                    "the config file does not exist. ",
                    "Create it yourself or re-run with `force=True` to create",
                    f"it at:\n {dir_path}\nAlternatively,",
                    f"edit the config file at:\n {_path}\n",
                ]
            )
            raise FileNotFoundError(
                "\n".join(
                    textwrap.fill(line, width=79) for line in msg.splitlines()
                )
            )

    def print_config(self) -> None:
        """Print a table of configured directory names and paths.

        Entries are marked with ``*`` if given relative to ``root_data``
        in the config file, and ``+`` if missing from the file and filled
        in from the default layout.
        """
        print(79 * "-")
        print(f"  {'Name': <15}\t{'Path': <50}")
        print(79 * "-")
        print(f"  {'root_data': <15}\t{self._loaded['root_data']!s: <50}")
        print(79 * "-")
        for key, path_value in self._loaded.items():
            value = str(path_value)
            if key != "root_data":
                if key in self.missing_paths:
                    _rel_flag = "+ "
                else:
                    _rel_flag = "* " if key in self.relative_paths else "  "
                print(_rel_flag + f"{key: <15}" + f"\t{value: <50}")
        print(79 * "-")
        if len(self.relative_paths) > 0:
            print("* Path is defined relative to root_data.")
        if self.missing_paths is not None and len(self.missing_paths) > 0:
            print(
                "+ Default entry is not defined and has been set"
                " according to default path."
            )

    def get_directory(
        self, directory: str, value: Path | None = None
    ) -> Path | None:
        """Return the path of a configured directory.

        Parameters
        ----------
        directory : str
            Name of the directory, e.g. ``"root_data"``.
        value : Path | None, optional
            Fallback returned if ``directory`` is not configured.

        Returns
        -------
        Path | None
            The configured path, or ``value`` if ``directory`` is not
            configured. In that case the configured directories are
            also printed.
        """
        if directory in self._loaded:
            return self._loaded[directory]
        print(
            f'Directory "{directory}" not found in config.\n'
            "The following directories are configured:"
        )
        self.print_config()
        return value

    def get_config(self) -> dict[str, Path]:
        """Return all configured directories.

        Returns
        -------
        dict[str, Path]
            Maps directory name to resolved path. This is the internal
            dict, not a copy, so changes to it affect the config.
        """
        return self._loaded

    def setup_config(
        self, location: Path | None = None, force: bool = False
    ) -> Path:
        """Create ``config.json`` and return its path.

        The file is created from the bundled example (see
        :meth:`create_config_from_example`) in the first of:

        1. ``location``, if given: its parent directory if it names a
           ``config.json`` file, otherwise ``location`` itself
        2. the project root, if found
        3. the current working directory

        Parameters
        ----------
        location : Path | None, optional
            Directory, or path to a ``config.json`` file, to create the
            config in.
        force : bool, optional
            If True, overwrite an existing ``config.json``. Default is
            False.

        Returns
        -------
        Path
            Path of the created ``config.json``.

        Raises
        ------
        FileExistsError
            If ``config.json`` already exists and ``force`` is False.
        """
        if location is not None:
            location = location.resolve()
            base_path = (
                location.parent if location.name == "config.json" else location
            )
        elif self.repo_root is not None:
            base_path = self.repo_root
        else:
            base_path = Path.cwd()

        self.create_config_from_example(base_path, force=force)
        return base_path / "config.json"

    def create_config_from_example(
        self, location: Path, force: bool = False
    ) -> None:
        """Write ``config.json`` from the bundled example file.

        Copies ``resurfemg/data_connector/config_example.json`` to
        ``location / "config.json"``. A relative ``root_data`` in the
        example is converted to an absolute path, resolved against
        ``location``.

        Parameters
        ----------
        location : Path
            Directory to write ``config.json`` to.
        force : bool, optional
            If True, overwrite an existing ``config.json``. Default is
            False.

        Raises
        ------
        FileExistsError
            If ``config.json`` already exists and ``force`` is False.
        """
        example_path = files("resurfemg").joinpath(
            "data_connector/config_example.json"
        )
        config_path = location / "config.json"
        if config_path.is_file() and not force:
            msg = (
                f"Config file already exists at {config_path}."
                " Use `force=True` to overwrite."
            )
            raise FileExistsError(msg)
        example = json.loads(example_path.read_text(encoding="utf-8"))
        # Adjust root_path to an absolute path
        root = Path(example["root_data"])
        if not root.is_absolute():
            example["root_data"] = str((config_path.parent / root).resolve())
        config_path.write_text(json.dumps(example, indent=4), encoding="utf-8")


def hash_it_up_right_all(
    origin_directory: Path | str, file_extension: str
) -> pd.DataFrame:
    """Compute the SHA-256 hash of each file in a directory.

    Use the hashes to check that files are not corrupted or to detect
    whether they have changed. Only files directly in
    ``origin_directory`` are hashed, not subdirectories.

    Parameters
    ----------
    origin_directory : Path | str
        Directory containing the files to hash.
    file_extension : str
        Extension of the files to hash, including the dot, e.g.
        ``".csv"``. Matched as a filename suffix.

    Returns
    -------
    pd.DataFrame
        One row per file, with columns ``file_name`` (full path as
        str) and ``hash`` (hex digest). Row order is not guaranteed.
    """
    hash_list = []
    file_names = []
    non_suspects1 = Path(origin_directory).glob("*" + file_extension)

    for file in non_suspects1:
        sha256 = hashlib.sha256()
        with file.open("rb") as f:
            while True:
                data = f.read(BUF_SIZE)
                if not data:
                    break
                sha256.update(data)
        result = sha256.hexdigest()
        hash_list.append(result)
        file_names.append(str(file))

    df = pd.DataFrame(hash_list, pd.Index(file_names))
    df.columns = ["hash"]
    df = df.reset_index()
    return df.rename(columns={"index": "file_name"})
