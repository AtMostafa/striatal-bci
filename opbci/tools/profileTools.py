import ast
import os
import re
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .. import params

# Textual booleans accepted in hand-edited cells (compared case-insensitively
# after stripping). Anything here is coerced to a real Python bool.
_TRUE_STRINGS = {"true", "t", "yes", "y"}
_FALSE_STRINGS = {"false", "f", "no", "n"}
TRIM_COLUMNS = ("start_s", "end_s")

# Strings that look like a plain int / float, used to coerce numeric-as-text
# cells. Deliberately strict so values like 'nan', 'inf', or '1_000' are left
# as strings rather than silently turning into surprising numbers.
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


class profile:
    def __init__(
        self,
        profile_path: str | Path = params.profilePath,
        data_path: str | Path = params.root,
        rds_path: str | Path = params.rds,
    ):
        """
        Initialise the profile object, load the Excel profile file and paths.

        Parameters
        ----------
        profile_path : str or Path
            Path to the profile Excel file (.xlsx).
        data_path : str or Path
            Local root directory where session folders are stored.
        rds_path : str or Path
            Remote/root directory (e.g. RDS mount) where session folders are stored.
        """
        self.profile_path = Path(profile_path)
        self.data_path = Path(data_path)
        self.rds_path = Path(rds_path)
        self.rds_profile_path = self.rds_path / "raw" / self.profile_path.name
        self.download_profile_from_rds()
        self.file = self.load_profile()

    # ---------------------
    # LOAD / SAVE PROFILE
    # ---------------------
    def download_profile_from_rds(self) -> None:
        """
        Download the profile Excel file from the RDS path to the local profile path.

        Overwrites the file if it already exists locally. If RDS is not available
        or the file doesn't exist there, silently skips the download.

        This is useful for syncing profiles from a remote server but doesn't fail
        if running locally without RDS mounted.
        """

        # Check if the file exists in RDS - if not, skip download (may be running locally)
        if not self.rds_profile_path.exists():
            return

        # Every call verifies against RDS, but the transfer only happens when the master has
        # actually changed. `shutil.copy2` preserves mtime, so a matching (mtime, size) pair
        # means the local mirror is byte-identical to the master.
        remote_stat = self.rds_profile_path.stat()
        if self.profile_path.exists():
            local_stat = self.profile_path.stat()
            if (local_stat.st_mtime_ns, local_stat.st_size) == (
                remote_stat.st_mtime_ns,
                remote_stat.st_size,
            ):
                return

        self.profile_path.parent.mkdir(parents=True, exist_ok=True)
        handle, temp_name = tempfile.mkstemp(
            dir=self.profile_path.parent,
            prefix=self.profile_path.name + ".",
            suffix=".tmp",
        )
        os.close(handle)
        temp_path = Path(temp_name)
        try:
            shutil.copy2(self.rds_profile_path, temp_path)
            os.replace(temp_path, self.profile_path)
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise

    def load_profile(self) -> dict:
        """
        Load the profile from an Excel workbook.

        Returns
        -------
        dict
            Profile dictionary with animal IDs as keys, each containing
            a "sessions" list of session data.
        """
        if not self.profile_path.exists():
            raise FileNotFoundError(f"Profile file not found: {self.profile_path}")

        sheets = pd.read_excel(self.profile_path, sheet_name=None)

        profile_dict = {}

        # Process each sheet (each animal)
        for animal_id, df in sheets.items():
            # Normalise column headers (drop stray whitespace, force to str) so a
            # header typed as " has_feedback" still maps to the expected key.
            df.columns = [str(c).strip() for c in df.columns]
            sessions = []

            # Convert each row to a session dict
            for _, row in df.iterrows():
                session = {}
                for col in df.columns:
                    val = row[col]

                    # Check for NaN/None more carefully to handle list values
                    try:
                        is_nan = pd.isna(val)
                    except (ValueError, TypeError):
                        is_nan = False

                    if is_nan:
                        continue

                    # hold_duration is a string repr of a list; parse it and
                    # always end up with a list (wrap bare scalars).
                    if col == "hold_duration":
                        val = self._parse_hold_duration(val)
                    else:
                        val = self._normalize_value(val)
                        # empty / whitespace-only cell -> treat as missing
                        if val is None:
                            continue

                    # Validate data type is of allowed types
                    self._validate_data_type(val, col, animal_id)

                    session[col] = val

                sessions.append(session)

            profile_dict[animal_id] = {"sessions": sessions}

        return profile_dict

    @staticmethod
    def _normalize_value(val):
        """Clean a single profile cell so hand-entered values get sensible types.

        The profile sheets are edited by hand, so the same logical value shows up
        in several forms. This unifies them:

        - numpy scalars (``numpy.bool_``, ``numpy.int64`` …) -> native Python types
        - strings are stripped of surrounding whitespace
        - textual booleans (``true/false/yes/no/t/f/y/n``, case-insensitive)
          -> real ``bool``
        - purely numeric strings -> ``int`` / ``float``
        - everything else is returned unchanged

        Returns
        -------
        The cleaned value, or ``None`` if the cell is empty after stripping
        (callers treat ``None`` as "missing" and drop the column for that row).
        """
        # unwrap numpy scalar types to their Python equivalents
        if isinstance(val, np.generic):
            val = val.item()

        if not isinstance(val, str):
            return val

        val = val.strip()
        if not val:
            return None

        low = val.lower()
        if low in _TRUE_STRINGS:
            return True
        if low in _FALSE_STRINGS:
            return False
        if _INT_RE.match(val):
            return int(val)
        if _FLOAT_RE.match(val):
            return float(val)
        return val

    @staticmethod
    def _parse_hold_duration(val):
        """Coerce a hold_duration cell into a list of numbers.

        Accepts a real list, a string repr like ``"[200, 300]"``, or a bare
        scalar (``200`` / ``"200"``); always returns a list.
        """
        if isinstance(val, str):
            try:
                val = ast.literal_eval(val.strip())
            except (ValueError, SyntaxError):
                val = val.strip()
        elif isinstance(val, np.generic):
            val = val.item()
        if not isinstance(val, list):
            val = list(val) if isinstance(val, tuple) else [val]
        return val

    def _validate_data_type(self, val, col: str, animal_id: str) -> None:
        """
        Validate that a value is of an allowed type.
        
        Allowed types are: bool, str, int, float, or a list of these types.
        
        Parameters
        ----------
        val
            The value to validate.
        col : str
            The column name (for error reporting).
        animal_id : str
            The animal ID (for error reporting).
        
        Raises
        ------
        TypeError
            If the value is not of an allowed type.
        """
        allowed_primitive_types = (bool, str, int, float)
        
        # Check if value is a primitive type
        if isinstance(val, allowed_primitive_types):
            return
        
        # Check if value is a list of allowed types
        if isinstance(val, list):
            for item in val:
                if not isinstance(item, allowed_primitive_types):
                    raise TypeError(
                        f"Invalid type in list for animal '{animal_id}', column '{col}': "
                        f"expected bool, str, int, float, or list of these, got {type(item).__name__}"
                    )
            return
        
        # If we get here, the type is not allowed
        raise TypeError(
            f"Invalid type for animal '{animal_id}', column '{col}': "
            f"expected bool, str, int, float, or list of these, got {type(val).__name__}"
        )

    def _iter_animals(self):
        """
        Iterate over animals defined in the profile.

        Yields
        ------
        tuple
            (animal_id, animal_data) for each animal entry.
        """
        for k, v in self.file.items():
            yield k, v

    # ---------------------
    # GET INFO FROM PROFILE
    # ---------------------

    def get_animals(self) -> list:
        """
        Return a list of all animal IDs.
        """
        return [animal_id for animal_id, _ in self._iter_animals()]

    def get_columns(self, animal_name: str | None = None) -> list:
        """
        Return a list of all unique column names across the profile.

        Parameters
        ----------
        animal_name : str, optional
            If provided, returns columns only for that specific animal.
            If None (default), returns columns across all animals.

        Returns
        -------
        list
            Sorted list of all unique column names found.

        Raises
        ------
        ValueError
            If the specified animal_name is not found in the profile.
        """
        all_columns = set()

        if animal_name is not None:
            # Get columns only for the specified animal
            if animal_name in self.file:
                animal_data = self.file[animal_name]
                for session in animal_data.get("sessions", []):
                    all_columns.update(session.keys())
            else:
                raise ValueError(f"Animal '{animal_name}' not found in profile.")
        else:
            # Get columns from all animals
            for animal_id, animal_data in self._iter_animals():
                for session in animal_data.get("sessions", []):
                    all_columns.update(session.keys())

        return sorted(all_columns)

    def get_session(self, session_name: str) -> dict:
        """
        Get session data by session_name.

        Parameters
        ----------
        session_name : str
            Full session name, e.g. "M001_2025_01_01_10_00".

        Returns
        -------
        dict
            Session dictionary with all fields and values.

        Raises
        ------
        ValueError
            If the session is not found in the profile.
        """
        for _, animal_data in self._iter_animals():
            for session in animal_data.get("sessions", []):
                if session.get("session_name") == session_name:
                    return session

        raise ValueError(f"Session '{session_name}' not found in the profile.")

    def get_filt_sessions(self, **filters) -> list:
        """
        Return session_name values for all sessions that match ALL given field filters.

        Filter values are normalised the same way as the stored profile values, so
        passing ``has_feedback='true'`` or ``has_feedback=' True '`` matches a stored
        ``True`` just as well as ``has_feedback=True``.

        A blank/empty cell in the Excel is dropped during load, so a session that has
        no value for a filtered field is treated as "does not matter": that filter does
        not exclude it. Only a *present* value that differs from the requested one
        excludes a session.

        Parameters
        ----------
        **filters
            Field=value pairs to match, e.g.
            get_filt_sessions(hold_duration=[200], has_catch=True)
        """
        # normalise the caller's filter values so messy arguments still match
        norm_filters = {k: self._normalize_value(v) for k, v in filters.items()}

        filt_sessions = []
        for animal_id, animal_data in self._iter_animals():
            for session in animal_data.get("sessions", []):
                name = session.get("session_name")
                if name is None:  # skip malformed rows with no session_name
                    continue
                is_match = True
                for key, val in norm_filters.items():
                    if key == 'animal':
                        if animal_id != val:
                            is_match = False
                            break
                    # Missing key == blank cell == "does not matter": only a present
                    # value that differs from the requested one rules a session out.
                    elif key in session and session[key] != val:
                        is_match = False
                        break
                if is_match:
                    filt_sessions.append(name)

        return filt_sessions

    def get_session_list(self, **filters) -> tuple[list[str], dict[str, list[str]]]:
        """Get a list (and a dict) of all the sessions taht match the filter
        """
        task = filters.pop('task', None)
        data_dict = {}
        for animal in self.get_animals():
            session_list = self.get_filt_sessions(animal=animal, **filters)
            session_list = [s for s in session_list if task in self.get_session(s)['task']]
            if session_list:
                data_dict[animal] = session_list
        session_all = [s for sl in data_dict.values() for s in sl]
        return session_all, data_dict

    def get_unique_values(self, field_name: str) -> list:
        """
        Collect all unique values for a given session field across all animals.

        Parameters
        ----------
        field_name : str
            Name of the field to extract (e.g. "hold_duration")

        Returns
        -------
        list
            Sorted list of unique values found for that field.
            Sessions that do not have the field are ignored.
        """
        values = set()
        for _, animal_data in self._iter_animals():
            for session in animal_data.get("sessions", []):
                if field_name in session:
                    val = session[field_name]
                    if isinstance(val, list):
                        val = tuple(val)
                    values.add(val)
        return sorted(values)

    # For code that has a session name but no profile to hand, notably the preprocessing
    # pipeline and the cache decorator.
    @staticmethod
    def get_session_row(session_name: str, **profile_kwargs) -> dict | None:
        """
        Return one session's profile row as a dict, or None if it cannot be read.

        Parameters
        ----------
        session_name : str
            Full session name, e.g. "M079_2025_09_30_11_30".
        **profile_kwargs
            Forwarded to `profile`, e.g. ``profile_path`` to read a different workbook.
        """
        try:
            return profile(**profile_kwargs).get_session(session_name)
        except FileNotFoundError:
            warnings.warn(f"No profile found at {params.profilePath} and none on RDS")
            return None
        except ValueError:
            return None

    @staticmethod
    def get_trim(session_name: str, **profile_kwargs) -> tuple[float | None, float | None]:
        """
        Return a session's usable window as ``(start_s, end_s)`` in seconds.

        Raises
        ------
        ValueError
            If a trim cell holds something that is not a number, e.g. "1200s" or a textual
            boolean. Applies to the cell as `load_profile` normalised it.
        """
        row = profile.get_session_row(session_name, **profile_kwargs)
        if row is None:
            return None, None

        bounds = []
        for column in TRIM_COLUMNS:
            # blank cells are dropped by `load_profile`, so a missing key means "no bound"
            value = row.get(column)
            if value is None:
                bounds.append(None)
            elif not isinstance(value, (int, float)):
                raise ValueError(f"Session '{session_name}': profile column '{column}' holds {value!r}")
            else:
                bounds.append(float(value))

        return bounds[0], bounds[1]
