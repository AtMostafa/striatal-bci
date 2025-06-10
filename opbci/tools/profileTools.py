import json
import os


class profile:
    def __init__(self, 
                 json_path: str = os.path.join(os.path.dirname(os.getcwd()), "config", "profile.json"), 
                 data_path: str = "/data"):
        self.json_path = json_path
        self.data_path = data_path
        self.file = self.load_profile()
        
    def load_profile(self) -> dict:
        if os.path.exists(self.json_path):
            with open(self.json_path, 'r') as f:
                return json.load(f)
        else:
            raise FileNotFoundError(f"JSON file not found: {self.json_path}")
        
    def save_data(self):
        with open(self.json_path, 'w') as f:
            json.dump(self.file, f, indent=4)       
    
    def check_session_exists(self, session_name: str) -> bool:
        for _, dirs, _ in os.walk(self.data_path):
            if session_name in dirs:
                return True
        return False

    def add_session(self,
                    session_name: str,
                    hold_duration: list = [],
                    has_catch: bool = True,
                    good_reward: bool = True,
                    has_feedback: bool = False,
                    spikeglx_crashed: bool = False,
                    is_good: bool = True,
                    has_m2: bool = False,
                    is_m1m1: bool = False
                    ):

        try:
            animal_id = session_name.split("_")[0]
        except IndexError:
            raise ValueError(f"Invalid session_name format: '{session_name}'")

        if not self.check_session_exists(session_name):
            print(f"WARNING: Session '{session_name}' does not exist in the data directory")

        session = {
            "session_name": session_name,
            "hold_duration": hold_duration if isinstance(hold_duration, list) else [hold_duration],
            "has_catch": has_catch,
            "good_reward": good_reward,
            "has_feedback": has_feedback,
            "spikeglx_crashed": spikeglx_crashed,
            "is_good": is_good,
            "has_m2": has_m2,
            "is_m1m1": is_m1m1
        }

        if animal_id not in self.file:
            self.file[animal_id] = {"sessions": []}

        # Check for duplicate session_name
        existing_sessions = self.file[animal_id]["sessions"]
        if any(s.get("session_name") == session_name for s in existing_sessions):
            raise ValueError(f"Session '{session_name}' already exists for animal '{animal_id}'.")

        self.file[animal_id]["sessions"].append(session)
        self.save_data()
        
    def remove_session(self, session_name: str):
        animal_id = session_name.split("_")[0]
        if animal_id not in self.file:
            raise ValueError(f"Animal '{animal_id}' not found in the JSON file.")

        sessions = self.file[animal_id].get("sessions", [])
        for i, session in enumerate(sessions):
            if session.get("session_name") == session_name:
                del sessions[i]
                self.save_data()
                print(f"Removed session '{session_name}' for animal '{animal_id}'.")
                return

        raise ValueError(f"Session '{session_name}' not found for animal '{animal_id}'.")
    
    def add_session_field(self, field_name: str, default_value = None):
        for _, animal_data in self.file.items():
            sessions = animal_data.get("sessions", [])
            for session in sessions:
                if field_name not in session:
                    session[field_name] = default_value

        self.save_data()
        print(f"Added field '{field_name}' with default value '{default_value}' to all sessions.")
        print('Remember to add it to "add_session" method if needed.')
        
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
 