import json
import os

DB_PATH = "data/users.json"

def save_user(user_id, embedding):
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    if not os.path.exists(DB_PATH):
        with open(DB_PATH, "w") as f:
            json.dump({}, f)

    with open(DB_PATH, "r") as f:
        data = json.load(f)

    data[user_id] = embedding

    with open(DB_PATH, "w") as f:
        json.dump(data, f)

def load_users():
    if not os.path.exists(DB_PATH):
        return {}
    with open(DB_PATH, "r") as f:
        return json.load(f)
