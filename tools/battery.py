
BATTERY_DATABASE = {
    "DEMO001": {
        "battery_id": "DEMO001",
        "soh": 75.0,
        "cycle": 120,
        "temperature": 32.5
    },
    "DEMO002": {
        "battery_id": "DEMO002",
        "soh": 92.3,
        "cycle": 45,
        "temperature": 26.8
    },
    "DEMO003": {
        "battery_id": "DEMO003",
        "soh": 62.1,
        "cycle": 180,
        "temperature": 38.2
    }
}


def get_battery_status(battery_id: str) -> dict:
    battery_id = battery_id.strip().upper()

    if battery_id not in BATTERY_DATABASE:
        return {
            "error": "Battery not found",
            "battery_id": battery_id
        }

    return BATTERY_DATABASE[battery_id].copy()


if __name__ == "__main__":
    print(get_battery_status("DEMO001"))

