"""Find data files and folders by pattern and directory layout.

Copyright 2022 Netherlands eScience Center and University of Twente.
Licensed under the Apache License, version 2.0. See LICENSE for details.

Both functions return a DataFrame with one column per folder level, so
data organised as e.g. ``patient/date/file`` can be tabulated.
"""

import glob
import os
import platform

import pandas as pd

DEFAULT_REGEX = "**"


def find_files(  # noqa: PLR0912
    base_path: str,
    file_name_regex: str | None = None,
    extension_regex: str | None = None,
    folder_levels: list[str] | str | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Find files by name pattern and folder depth.

    Searches ``base_path`` recursively for files matching
    ``<file_name_regex>.<extension_regex>``. Despite the parameter
    names, the patterns use glob syntax (``*``, ``?``, ``[abc]``), not
    regular expressions.

    If ``folder_levels`` is given, only files exactly that many folders
    below ``base_path`` are kept, and each folder level gets its own
    column. Files at other depths are left out, and listed if
    ``verbose`` is True.

    Parameters
    ----------
    base_path : str
        Directory to search.
    file_name_regex : str | None, optional
        Glob pattern for the file name without extension. Default is
        None, any name.
    extension_regex : str | None, optional
        Glob pattern for the extension, with or without a leading dot.
        Default is None, any extension. Files without an extension are
        never matched.
    folder_levels : list[str] | None, optional
        Names for the folder levels, e.g. ``["patient", "date"]``.
        Default is None, any depth.
    verbose : bool, optional
        If True, print the files left out because of their depth.
        Default is True.

    Returns
    -------
    pd.DataFrame
        One row per file. With ``folder_levels``, one column per level
        plus a ``files`` column with the file name; otherwise a single
        ``files`` column with the path relative to ``base_path``.

    Raises
    ------
    ValueError
        If ``base_path`` is not a directory, a pattern is not a string,
        or ``folder_levels`` is not a list or None.

    Examples
    --------
    Given this layout::

        data/
            p01/2024-01-10/rec1.poly5
            p01/2024-01-12/rec2.poly5
            p02/2024-02-03/rec1.poly5
            p02/2024-02-03/notes.txt

    Tabulate all ``.poly5`` files by patient and date:

    >>> find_files(
    ...     "data", extension_regex="poly5", folder_levels=["patient", "date"]
    ... )
      patient        date       files
    0     p01  2024-01-10  rec1.poly5
    1     p01  2024-01-12  rec2.poly5
    2     p02  2024-02-03  rec1.poly5

    Find files by name at any depth (paths use the OS separator):

    >>> find_files("data", file_name_regex="rec1")
                           files
    0  p01/2024-01-10/rec1.poly5
    1  p02/2024-02-03/rec1.poly5

    Row order follows the file system and may differ.
    """
    if not os.path.isdir(base_path):  # noqa: PTH112
        msg = "Specified base_path cannot be found."
        raise ValueError(msg)

    if file_name_regex is None:
        file_name_regex = "**"
    elif not isinstance(file_name_regex, str):
        msg = "file_name_regex should be a str."
        raise ValueError(msg)

    if extension_regex is None:
        extension_regex = "**"
    elif not isinstance(extension_regex, str):
        msg = "extension_regex should be a str."
        raise ValueError(msg)
    extension_regex = extension_regex.removeprefix(".")

    if isinstance(folder_levels, list):
        depth = len(folder_levels)
        folder_levels.append("files")
    elif folder_levels is None:
        depth = None
        folder_levels = ["files"]
    else:
        msg = "Provide either a list, or None as folder_levels."
        raise ValueError(msg)

    path_sep = "\\" if platform.system() == "Windows" else "/"

    data_pattern = os.path.join(  # noqa: PTH118
        base_path, "**" + path_sep + file_name_regex + "." + extension_regex
    )
    matching_files = glob.glob(data_pattern, recursive=True)  # noqa: PTH207
    files_structure = []
    for file_name in matching_files:
        files_structure.append(  # noqa: PERF401
            file_name.replace(base_path + path_sep, "").split(path_sep)
        )

    matching_files_structure = []
    non_matching_files_structure = []
    for file in files_structure:
        if depth is None:
            matching_files_structure.append(path_sep.join(file))
        elif (isinstance(file, str) and (depth == 0)) or (
            isinstance(file, list) and (len(file) == depth + 1)
        ):
            matching_files_structure.append(file)
        else:
            non_matching_files_structure.append(file)

    files = pd.DataFrame(matching_files_structure, columns=folder_levels)
    if verbose is True and len(non_matching_files_structure) > 0:
        print(
            "These files did not match the provided depth:\n",
            (non_matching_files_structure),
        )
    return files


def find_folders(  # noqa: PLR0912
    base_path: str,
    folder_levels: list[str] | str | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Find subfolders at a given depth.

    If ``folder_levels`` is given, finds folders exactly that many
    levels below ``base_path``, with one column per level. Otherwise,
    finds only the immediate subfolders of ``base_path``.

    Parameters
    ----------
    base_path : str
        Directory to search.
    folder_levels : list[str] | None, optional
        Names for the folder levels, e.g. ``["patient", "date"]``.
        Default is None, which returns the immediate subfolders in a
        ``destination`` column.
    verbose : bool, optional
        If True, print paths that don't match the depth. Default is
        True.

    Returns
    -------
    pd.DataFrame
        One row per folder, with one column per level, or a single
        ``destination`` column.

    Raises
    ------
    ValueError
        If ``base_path`` is not a directory, or ``folder_levels`` is not
        a list or None.

    Examples
    --------
    Given this layout::

        data/
            p01/2024-01-10/
            p01/2024-01-12/
            p02/2024-02-03/

    List the recording sessions per patient:

    >>> find_folders("data", folder_levels=["patient", "date"])
      patient        date
    0     p01  2024-01-10
    1     p01  2024-01-12
    2     p02  2024-02-03

    List the immediate subfolders:

    >>> find_folders("data")
      destination
    0         p01
    1         p02

    Row order follows the file system and may differ.
    """
    if not os.path.isdir(base_path):  # noqa: PTH112
        msg = "Specified base_path cannot be found."
        raise ValueError(msg)

    if isinstance(folder_levels, list):
        depth = len(folder_levels)
    elif folder_levels is None:
        depth = None
        folder_levels = ["destination"]
    else:
        msg = "Provide either a list, or None as folder_levels."
        raise ValueError(msg)

    path_sep = "\\" if platform.system() == "Windows" else "/"

    if depth is None:
        data_pattern = os.path.join(base_path, "*" + path_sep)  # noqa: PTH118
    else:
        data_pattern = os.path.join(base_path, depth * ("*" + path_sep))  # noqa: PTH118
    matching_paths = glob.glob(data_pattern, recursive=False)  # noqa: PTH207

    path_structure = []
    for path_name in matching_paths:
        path_structure.append(  # noqa: PERF401
            path_name.replace(base_path + path_sep, "").split(path_sep)
        )

    matching_path_structure = []
    non_matching_path_structure = []
    for sub_path in path_structure:
        if depth is None:
            if isinstance(sub_path, str):
                matching_path_structure.append(path_sep.join(sub_path))
            elif isinstance(sub_path, list):
                matching_path_structure.append(sub_path[0])
        elif isinstance(sub_path, str) and (depth == 0):
            matching_path_structure.append(sub_path)
        elif isinstance(sub_path, list) and (len(sub_path) >= depth):
            matching_path_structure.append(sub_path[:depth])
        else:
            non_matching_path_structure.append(sub_path)

    folders = pd.DataFrame(matching_path_structure, columns=folder_levels)
    if verbose is True and len(non_matching_path_structure) > 0:
        print(
            "These paths did not match the provided depth:\n",
            (non_matching_path_structure),
        )
    return folders
