import json
from pathlib import Path


DEITY_DATA = Path(__file__).resolve().parent / 'data' / 'daily_deities.json'
VARANASI_DEITY_DATA = DEITY_DATA.with_name('daily_diety_varanasi.json')
WEEKDAYS = ('monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday')


# City, date and shortlisted landmarks -> weekday and deity options
def get_daily_deities(selected_date, city='mumbai', landmarks=()):
    weekday = WEEKDAYS[selected_date.weekday()]
    if city == 'varanasi':
        try:
            catalog = json.loads(VARANASI_DEITY_DATA.read_text(encoding='utf-8'))['landmarks']
            options = []
            for landmark in landmarks:
                landmark_id = landmark['id']
                entry = catalog.get(landmark_id)
                if entry is None:
                    continue
                preferred = entry['weekdays'].get(weekday, [])
                options.extend({
                    **option,
                    'id': f"{landmark_id}:{option['id']}",
                    'landmark_id': landmark_id,
                    'weekday_preferred': option['id'] in preferred,
                } for option in entry['default'])
            if not options:
                return weekday, [
                    {**option, 'landmark_id': None}
                    for option in catalog['kashi_vishwanath_temple']['default']
                ]
        except (OSError, ValueError, KeyError) as exc:
            raise RuntimeError('Varanasi deity data could not be loaded.') from exc
        return weekday, sorted(options, key=lambda option: not option['weekday_preferred'])
    try:
        options = json.loads(DEITY_DATA.read_text(encoding='utf-8'))[weekday]
    except (OSError, ValueError, KeyError) as exc:
        raise RuntimeError('Weekday deity data could not be loaded.') from exc
    if not options:
        raise RuntimeError(f'There are no deity options for {weekday.title()}.')
    return weekday, options
