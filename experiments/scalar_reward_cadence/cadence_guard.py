"""Protect exact recovery boundaries in the private scalar runtime."""
import json

def check_segment(settings, completed, limit, directory):
    if not (directory.parent/"launch.json").is_file():
        raise ValueError("The approved queue must claim this experiment before training")
    if limit>24000 or completed<19200<limit:
        raise ValueError("Retain the game-19200 recovery before the second segment")
    if completed>=19200:
        receipt = directory.parent/"milestones"/settings["cadence"]/"19200"/"receipt.json"
        if not receipt.is_file() or json.loads(receipt.read_bytes())["game"]!=19200:
            raise ValueError("Missing retained midpoint")
        if settings["cadence"]=="slow" and settings.get("recalibrated_game")!=19200:
            raise ValueError("Slow arm needs its independent midpoint recalibration")

