import hashlib
import json
from datetime import datetime, timedelta

def wire(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)

def digest(obj):
    return hashlib.sha256(wire(obj).encode()).hexdigest()

def moved_slot(start, minutes):
    return [(datetime.fromisoformat(value) + timedelta(minutes=minutes)).isoformat()
            for value in start]

def command_id(goal, item, authority_revision, event_version, slot):
    # Binds the complete logical mutation, including its two preconditions.
    return "c-" + digest([goal["request"], item, authority_revision, event_version, slot])[:24]
