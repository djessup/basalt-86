"""JSONC reader shared by the server and Windows config wizard."""
from serve.jsonc import loads

def load_config_json(path: str):
    with open(path, encoding="utf-8-sig") as f:
        return loads(f.read())
