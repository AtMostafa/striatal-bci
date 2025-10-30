import json
import os
import re
from .. import params

class profile:
    # Fields that are not part of the session data (e.g. __session_fields__)
    
    RESERVED_PREFIX = "__"
    
    def __init__(self, 
                 profile_path: str = params.profile_path, 
                 data_path: str = params.root,
                 rds_path: str = params.rds):
        self.profile_path = profile_path
        self.data_path = data_path
        self.rds_path = rds_path
        self.file = self.load_profile()       
        self.session_fields = self.file.get("__session_fields__")
     
    # ---------------------
    # LOAD / SAVE PROFILE
    # ---------------------
       
    def load_profile(self) -> dict:
        if os.path.exists(self.profile_path):
            with open(self.profile_path, 'r') as f:
                return json.load(f)
        else:
            raise FileNotFoundError(f"JSON file not found: {self.profile_path}")
            
    def save_data(self):
        with open(self.profile_path, 'w') as f:
            json.dump(self.file, f, indent=4)       
    
    # Small tool to iterate over animals ignoring reserved fields        
    def _iter_animals(self):
        for k, v in self.file.items():
            if k.startswith(self.RESERVED_PREFIX):
                continue
            yield k, v
                
    
    # ---------------------
    # SESSION CHECKS
    # ---------------------
    
    def check_session_format(self, session_name: str) -> None:
        if not re.match(r"^M\d{3}_\d{4}_\d{2}_\d{2}_\d{2}_\d{2}$", session_name):
            raise ValueError(f"Invalid format: {session_name}. Expected MXXX_XXXX_XX_XX_XX_XX")
        
    def check_session_exists_local(self, session_name: str) -> bool:
        for _, dirs, _ in os.walk(self.data_path):
            if session_name in dirs:
                return True
        return False
    
    def check_session_exists_remote(self, session_name: str) -> bool:
        for _, dirs, _ in os.walk(self.rds_path):
            if session_name in dirs:
                return True
        return False
    
    def check_session_duplicates(self, session_name: str) -> None:
        for animal, animal_data in self._iter_animals():
            for session in animal_data.get("sessions", []):
                if session.get("session_name") == session_name:
                    return ValueError(f"Session '{session_name}' already in the profile for animal '{animal}'.")
        

    # ---------------------
    # EDIT PROFILE
    # ---------------------

    def add_session(self, session_name: str, **overrides):

        # Session checks
        self.check_session_format(session_name)
        self.check_session_duplicates(session_name)
        animal_id = session_name.split("_")[0]

        if not self.check_session_exists_local(session_name):
            print(f"WARNING: Session '{session_name}' does not exist in the local data directory")
        
        if not self.check_session_exists_remote(session_name):
            raise ValueError(f"Session {session_name} does not exist in rds. Cannot add to profile")

        # Creat a new animal entry if it doesn't exist
        if animal_id not in self.file:
            self.file[animal_id] = {"sessions": []}

        # Merge defaults with overrides
        session = {"session_name": session_name}
        for k, default in self.SESSION_FIELDS.items():
            value = overrides.get(k, default() if callable(default) else default)
            session[k] = value

        self.file[animal_id]["sessions"].append(session)
        self.save_data()
        print(f"Succesfully added session '{session_name}' to animal {animal_id} in the profile")
           
    def remove_session(self, session_name: str):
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

##################################################################################        
    def remove_session_field(self, field_name: str):
        for _, animal_data in self.file.items():
            sessions = animal_data.get("sessions", [])
            for session in sessions:
                if field_name in session:
                    del session[field_name]
                    
        self.save_data()
        print(f"Removed field '{field_name}' from all sessions.")

    def get_animals(self) -> list:
        return list(self.file.keys())

    def get_sessions_for_animal(self, animal_id: str) -> list:
        if animal_id in self.file:
            return [session["session_name"] for session in self.file[animal_id].get("sessions", [])]
        else:
            raise ValueError(f"Animal '{animal_id}' not found in the JSON file.")

    def get_sessions(self) -> list:
        all_sessions = []
        for _, animal_data in self.file.items():
            for session in animal_data.get("sessions", []):
                all_sessions.append(session["session_name"])
        return all_sessions

    def get_filt_sessions(self, field_name: str, field_value) -> list:
        filtered_sessions = []
        for _, animal_data in self.file.items():
            for session in animal_data.get("sessions", []):
                if session.get(field_name) == field_value:
                    filtered_sessions.append(session["session_name"])
        return filtered_sessions
    
    
    
################### TO DO ###################
# Do some checks to ensure the json file is valid formatted, maybe also that session and animal names are valid

    # # === Lightweight Schema Validation ===
    # if not isinstance(data, dict):
    #     raise ValueError(f"Invalid JSON structure: root element must be a dict, got {type(data).__name__}")
    
    # for animal_id, animal_data in data.items():
    #     if not isinstance(animal_data, dict):
    #         raise ValueError(f"Invalid data for animal '{animal_id}': must be a dict, got {type(animal_data).__name__}")
    #     if "sessions" not in animal_data:
    #         raise ValueError(f"Missing 'sessions' key for animal '{animal_id}'")
    #     if not isinstance(animal_data["sessions"], list):
    #         raise ValueError(f"'sessions' for animal '{animal_id}' must be a list, got {type(animal_data['sessions']).__name__}")
 