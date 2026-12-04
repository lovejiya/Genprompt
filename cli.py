import argparse
import json
from datetime import datetime

from app import INDIA_TIMEZONE, LANGUAGES, QUOTES_BY_CITY, parse_inputs, pipeline_stages
from landmark import LOCATION_KEY, LOCATIONS


# Operation name, direction and value -> plain text or indented JSON -> terminal output
def show_step(operation, direction, value):
    print(f'\n{operation} · {direction}', flush=True)
    print(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2), flush=True)


# Terminal answers -> shared input parser and prompt pipeline -> trace, final prompt or retry
def main():
    parser = argparse.ArgumentParser(description='Vibzee Image Prompt Generator')
    parser.add_argument('--city', choices=LOCATIONS, default=LOCATION_KEY)
    parser.add_argument('--rituals', action='store_true', help='Include a matching Varanasi ritual')
    args = parser.parse_args()
    print(f"Vibzee Image Prompt Generator\nLocation: {LOCATIONS[args.city]['name']}")
    quotes = QUOTES_BY_CITY[args.city]
    print('\nPreset quotes')
    for index, quote in enumerate(quotes, 1):
        print(f'{index}. {quote}')

    choice = input('\nPreset number or custom quote [1]: ').strip() or '1'
    is_preset = choice.isascii() and choice.isdecimal() and 1 <= int(choice) <= len(quotes)
    quote = quotes[int(choice) - 1] if is_preset else choice
    default_language = 'Hindi' if is_preset else 'English'
    print(f'Languages: {", ".join(LANGUAGES)}')
    language = input(f'Quote language [{default_language}]: ').strip().title() or default_language
    now = datetime.now(INDIA_TIMEZONE)
    default_date = now.date().isoformat()
    default_time = now.strftime('%H:%M')
    fields = {
        'custom_quote': quote, 'language': language, 'location_key': args.city,
        'include_ritual': 'on' if args.rituals else '',
        'date': input(f'Date in IST [{default_date}]: ').strip() or default_date,
        'time': input(f'Time in IST [{default_time}]: ').strip() or default_time,
    }
    fields['devotional'] = 'on' if input('Devotional? [y/N]: ').strip().lower() == 'y' else ''
    fields['solid_color_background'] = 'on' if input('Solid-color background? [y/N]: ').strip().lower() == 'y' else ''
    while True:
        show_step('Parse run inputs', 'Input', fields)
        try:
            inputs = parse_inputs(fields)
            break
        except ValueError as exc:
            print(exc)
            for key, label in (('language', 'Quote language'), ('date', 'Date in IST'), ('time', 'Time in IST')):
                fields[key] = input(f'{label} [{fields[key]}]: ').strip() or fields[key]
            fields['language'] = fields['language'].title()
    show_step('Parse run inputs', 'Output', inputs)

    checkpoint = {}
    while True:
        for stage, value in pipeline_stages(inputs, checkpoint):
            if stage == 'trace':
                show_step(*value)
            elif stage == 'gemini':
                if inputs['solid_color_background']:
                    show_step('Validated scene choices', 'Output', {
                        'subject': value['chosen_subject'], 'background_color': value['background_color'],
                        'reasoning': value['reasoning'],
                    })
                else:
                    show_step('Validated scene choices', 'Output', {
                        'subjects': value['chosen_subjects'], 'backgrounds': value['chosen_backgrounds'],
                        'reasoning': value['reasoning'],
                    })
            elif stage == 'final':
                show_step('Final prompt', 'Output', value)
                return 0
            elif stage == 'error':
                print(f'\n{value["stage"].title()} failed. {value["message"]}')
        if input('Press Enter to retry, or type anything to quit: ').strip():
            return 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (EOFError, KeyboardInterrupt):
        print('\nRun cancelled.')
        raise SystemExit(1)
