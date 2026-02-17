import ast
import shutil
from pathlib import Path

import pandas as pd

from .. import params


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

        # Copy the file from RDS to local path, overwriting if it exists
        shutil.copy2(self.rds_profile_path, self.profile_path)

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

        # Load the Excel file to get sheet names (animal IDs)
        with pd.ExcelFile(self.profile_path) as excel_file:
            animal_ids = excel_file.sheet_names

        profile_dict = {}

        # Process each sheet (each animal)
        for animal_id in animal_ids:
            df = pd.read_excel(self.profile_path, sheet_name=animal_id)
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

                    # Parse hold_duration string representation as a list
                    if col == "hold_duration" and isinstance(val, str):
                        try:
                            val = ast.literal_eval(val)
                        except (ValueError, SyntaxError):
                            val = [val]

                    # Validate data type is of allowed types
                    self._validate_data_type(val, col, animal_id)

                    session[col] = val

                sessions.append(session)

            profile_dict[animal_id] = {"sessions": sessions}

        return profile_dict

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

        Parameters
        ----------
        **filters
            Field=value pairs to match, e.g.
            get_filt_sessions(hold_duration=[200], has_catch=True)
        """
        filt_sessions = []
        for animal_id, animal_data in self._iter_animals():
            for session in animal_data.get("sessions", []):
                is_match = True
                for key, val in filters.items():
                    if key == 'animal':
                        if animal_id != val:
                            is_match = False
                            break
                    elif session.get(key) != val:
                        is_match = False
                        break
                if is_match:
                    filt_sessions.append(session["session_name"])

        return filt_sessions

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

