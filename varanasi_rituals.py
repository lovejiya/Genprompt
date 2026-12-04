import json
from datetime import datetime, timedelta
from pathlib import Path

import requests

from daily_god import WEEKDAYS
from landmark import LOCATIONS


RITUAL_DATA = Path(__file__).resolve().parent / 'data' / 'varanasi_rituals.json'


def get_matching_rituals(selected_date, selected_time, landmarks):
    landmark_ids = {landmark['id'] for landmark in landmarks}
    catalog = json.loads(RITUAL_DATA.read_text(encoding='utf-8'))
    selected = datetime.fromisoformat(f'{selected_date}T{selected_time}')
    weekday = WEEKDAYS[selected.weekday()]
    candidates = [
        entry for entry in catalog['rituals']
        if entry['landmark_id'] in landmark_ids
        and selected_date >= entry.get('valid_from', selected_date)
        and weekday in entry.get('weekdays', WEEKDAYS)
    ]
    if not candidates:
        return []

    solar = {}
    if any('solar_event' in entry for entry in candidates):
        latitude, longitude = LOCATIONS['varanasi']['coordinates']
        try:
            response = requests.get(
                'https://api.open-meteo.com/v1/forecast',
                params={
                    'latitude': latitude, 'longitude': longitude, 'timezone': catalog['timezone'],
                    'daily': 'sunrise,sunset', 'start_date': selected_date, 'end_date': selected_date,
                },
                timeout=3,
            )
            response.raise_for_status()
            daily = response.json()['daily']
            solar = {event: datetime.fromisoformat(daily[event][0]) for event in ('sunrise', 'sunset')}
        except (requests.RequestException, ValueError, TypeError, KeyError, IndexError):
            pass

    matches = []
    for entry in candidates:
        if 'solar_event' in entry:
            event = solar.get(entry['solar_event'])
            if event is None:
                continue
            start = event + timedelta(minutes=entry['start_offset_minutes'])
            end = event + timedelta(minutes=entry['end_offset_minutes'])
        else:
            start = datetime.fromisoformat(f"{selected_date}T{entry['start']}")
            end = datetime.fromisoformat(f"{selected_date}T{entry['end']}")
        if start <= selected < end:
            matches.append(entry)
    return matches
