import json
import os
import re
from .. import params

class profile:
    # Fields that are not part of the session data (e.g. __session_fields__)
    
    RESERVED_PREFIX = "__"
    
    def __init__(self, 
                 profile_path: str = params.profilePath, 
                 data_path: str = params.root,
                 rds_path: str = params.rds):
        """
        Initialise the profile object, load the JSON file and paths.

        Parameters
        ----------
        profile_path : str
            Path to the profile JSON file.
        data_path : str
            Local root directory where session folders are stored.
        rds_path : str
            Remote/root directory (e.g. RDS mount) where session folders are stored.
        """
        self.profile_path = profile_path
        self.data_path = data_path
        self.rds_path = rds_path
        self.file = self.load_profile()       
        self.session_fields = self.file.get("__session_fields__") # defines which keys each session should have and their defaults
     
    # ---------------------
    # LOAD / SAVE PROFILE
    # ---------------------
       
    def load_profile(self) -> dict:
        """
        Load the JSON profile from disk.
        """
        if os.path.exists(self.profile_path):
            with open(self.profile_path, 'r') as f:
                return json.load(f)
        else:
            raise FileNotFoundError(f"JSON file not found: {self.profile_path}")
          
            
    def save_data(self):
        """
        Write the current in-memory profile back to disk.
        """
        with open(self.profile_path, 'w') as f:
            json.dump(self.file, f, indent=4)       
    
    
    def _iter_animals(self):
        """
        Iterate over animals defined in the JSON, skipping reserved entries
        (i.e. keys starting with '__').

        Yields
        ------
        tuple
            (animal_id, animal_data) for each non-reserved entry.
        """
        for k, v in self.file.items():
            if k.startswith(self.RESERVED_PREFIX):
                continue
            yield k, v
                
    
    # ---------------------
    # SESSION CHECKS
    # ---------------------
    
    def check_session_format(self, session_name: str) -> None:
        """
        Validate that a session name follows the expected pattern: MXXX_YYYY_MM_DD_HH_MM.
        """
        if not re.match(r"^M\d{3}_\d{4}_\d{2}_\d{2}_\d{2}_\d{2}$", session_name):
            raise ValueError(f"Invalid format: {session_name}. Expected MXXX_YYYY_MM_DD_HH_MM")
    
    
    def check_session_duplicates(self, session_name: str) -> None:
        """
        Check whether a session with the same name is already registered.
        """
        for animal, animal_data in self._iter_animals():
            for session in animal_data.get("sessions", []):
                if session.get("session_name") == session_name:
                    raise ValueError(f"Session '{session_name}' already in the profile for animal '{animal}'.")
        
        
    def check_session_exists_local(self, session_name: str) -> bool:
        """
        Check whether the session directory exists in the local data path.
        
        Returns
        -------
        bool
            True if found locally, False otherwise.
        """
        animal_id = session_name.split("_")[0]
        session_path = os.path.join(self.data_path, "raw", animal_id, session_name)
        return os.path.isdir(session_path)
    
    
    def check_session_exists_remote(self, session_name: str) -> bool:
        """
        Check whether the session directory exists in the remote/RDS path.

        Returns
        -------
        bool
            True if found remotely, False otherwise.
        """
        animal_id = session_name.split("_")[0]
        session_path = os.path.join(self.rds_path, "raw", animal_id, session_name)
        return os.path.isdir(session_path)
    
       

    # ---------------------
    # EDIT PROFILE
    # ---------------------

    def add_session(self, session_name: str, **overrides):
        """
        Add a new session to the profile under the corresponding animal.

        Steps
        -----
        1. Extract animal ID from the session name (prefix before first '_').
        2. Validate format and check for duplicates.
        3. Warn if the session is missing locally.
        4. Refuse to add if the session does not exist remotely.
        5. Create animal entry if missing.
        6. Create session entry using default session fields, overridden as needed.
        7. Save to disk.

        Parameters
        ----------
        session_name : str
            Name of the session to add.
        **overrides
            Field=value pairs to match, e.g. hold_duration=200
            Field values to override the defaults for this session. 
            If the field does not exists in (`__session_fields__`), it ignores it
        """

        animal_id = session_name.split("_")[0]
        
        # Session checks
        self.check_session_format(session_name)
        self.check_session_duplicates(session_name)

        if not self.check_session_exists_local(session_name):
            print(f"WARNING: Session '{session_name}' does not exist in the local data directory")
        
        if not self.check_session_exists_remote(session_name):
            raise ValueError(f"Session {session_name} does not exist in rds. Cannot add to profile")

        # Creat a new animal entry if it doesn't exist
        if animal_id not in self.file:
            self.file[animal_id] = {"sessions": []}

        # Merge defaults with overrides
        session = {"session_name": session_name}
        for k, default in self.session_fields.items():
            value = overrides.get(k, default() if callable(default) else default)
            session[k] = value

        # Always stamp the owning animal ID
        session["animal"] = animal_id

        self.file[animal_id]["sessions"].append(session)
        self.save_data()
        print(f"Succesfully added session '{session_name}' to animal {animal_id} in the profile")
        print(session)
           
           
    def remove_session(self, session_name: str):
        """
        Remove a session from the profile, identified by its name.
        """
        animal_id = session_name.split("_")[0]
        if animal_id not in self.file:
            raise ValueError(f"Animal '{animal_id}' not found in the JSON file.")
        
        sessions = self.file[animal_id].get("sessions", [])
        for i, session in enumerate(sessions):
            if session.get("session_name") == session_name:
                del sessions[i]
                self.save_data()
                print(f"Succesfully removed session '{session_name}' for animal '{animal_id}'.")
                return
        raise ValueError(f"Session '{session_name}' not found for animal '{animal_id}'.")
    
    
    def add_session_field(self, field_name: str, default_value = None):
        """
        Add a new field to the session schema (`__session_fields__`) and
        propagate it to all existing sessions.

        Parameters
        ----------
        field_name : str
            Name of the new field to add.
        default_value : Any, optional
            Default value to assign to the new field in all existing sessions.
        """
        # Add new field to __session_fields__
        if field_name not in self.file["__session_fields__"]:
            self.file["__session_fields__"][field_name] = default_value
            print(f"Added '{field_name}' with default value '{default_value}' to (__session_fields__).")
        else:
            self.file["__session_fields__"][field_name] = default_value
            print(f"Field '{field_name}' already exists in (__session_fields__); chaning default value '{default_value}'.")
                    
        # Add new field to all existing sessions
        for _, animal_data in self._iter_animals():
            sessions = animal_data.get("sessions", [])
            for session in sessions:
                if field_name not in session:
                    session[field_name] = default_value
                else:
                    print(f"Field '{field_name}' already exists in sesion {session['session_name']} with value {session[field_name]}. Ignoring session.")

        self.save_data()
        print(f"Added field '{field_name}' with default value '{default_value}' to all sessions.")


    def remove_session_field(self, field_name: str):
        """
        Remove a field from the global session schema (__session_fields__) and from every existing session entry.
        """
        
        # Check it the fields exists in the schema
        session_fields = self.file.get("__session_fields__", {})
        if field_name not in session_fields:
            raise ValueError(f"Field '{field_name}' not found in __session_fields__.")
        # Remove from schema
        del session_fields[field_name]
        # Remove from all sessions for all animals
        for _, animal_data in self._iter_animals():
            for session in animal_data.get("sessions", []):
                if field_name in session:
                    del session[field_name]
                    
        self.save_data()
        print(f"Removed field '{field_name}' from __session_fields__ and all sessions.")
        
   
    def update_session_field(self, session_name: str, field_name: str, new_value):
        """
        Find a session by its session_name and update one field.

        Parameters
        ----------
        session_name : str
            Full session name, e.g. "M001_2025_01_01_10_00".
        field_name : str
            Name of the field to update.
        new_value : Any
            New value to assign.
        """
        found = False

        for _, animal_data in self._iter_animals():
            for session in animal_data.get("sessions", []):
                if session.get("session_name") == session_name:
                    session[field_name] = new_value
                    found = True
                    break
            if found:
                break

        if not found:
            raise ValueError(f"Session '{session_name}' not found in the profile.")

        self.save_data()
        print(f"Updated '{field_name}' for session '{session_name}' to '{new_value}'.")    
            
    # ---------------------
    # GET INFO FROM PROFILE
    # ---------------------
    
    def get_animals(self) -> list:
        """
        Return a list of all animal IDs (i.e. top-level non-reserved keys).
        """
        return [animal_id for animal_id, _ in self._iter_animals()]


    def get_all_sessions(self) -> list:
        """
        Return all session_name values across the entire profile.
        """
        all_sessions = []
        for animal_id, _ in self._iter_animals():
            all_sessions.extend(self.get_session_names(animal_id))
        return all_sessions


    def print_session(self, session_name: str, do_print = True) -> str:
        """
        Print all fields for a session entry by its session_name.

        Parameters
        ----------
        session_name : str
            Full session name, e.g. "M001_2025_01_01_10_00".
        """
        out = ''
        for _, animal_data in self._iter_animals():
            for session in animal_data.get("sessions", []):
                if session.get("session_name") == session_name:
                    for key, value in session.items():
                        if do_print:
                            print(f"{key}: {value}")
                        out += f"{key}: {value}\n"
                    return out

        raise ValueError(f"Session '{session_name}' not found in the profile.")
    
    
    def get_filt_sessions(self, **filters) -> list:
        """
        Return session_name values for all sessions that match ALL given field filters.

        Parameters
        ----------
        **filters
            Field=value pairs to match, e.g.
            get_filt_sessions(hold_duration=200, has_catch=True)
        """
        filt_sessions = []
        for _, animal_data in self._iter_animals():
            for session in animal_data.get("sessions", []):
                is_match = True
                for key, val in filters.items():
                    if session.get(key) != val:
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
        converted = False

        for _, animal_data in self._iter_animals():
            for session in animal_data.get("sessions", []):
                if field_name in session:
                    val = session[field_name]
                    if isinstance(val, list):
                        converted = True
                        val = tuple(val)
                    values.add(val)
                    
        if converted:
            print("WARNING: Lists are shown as tuple")
        return sorted(values)
