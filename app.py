import json
import os
from datetime import date, datetime, timedelta, timezone
from uuid import UUID, uuid4

from flask import Flask, Response, render_template, request, session, stream_with_context

import context
import feedback
import generator
from daily_god import get_daily_deities
from varanasi_rituals import get_matching_rituals
from landmark import LOCATION_KEY, LOCATIONS, rank_landmarks


app = Flask(__name__, static_folder='public/assets', static_url_path='/assets')
app.config.update(
    SECRET_KEY=os.getenv('VIBZEE_SESSION_SECRET') or None,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax',
    #vercel start#
    SESSION_COOKIE_SECURE=bool(os.getenv('VERCEL')),
    #vercel end#
)
app.register_blueprint(feedback.routes)
INDIA_TIMEZONE = timezone(timedelta(hours=5, minutes=30), 'IST')
STREAM_TYPE = 'application/x-ndjson'
ATTEMPT_LIFETIME = 600
SAVE_ATTEMPT_STEP = """
if redis.call('HEXISTS', KEYS[1], 'inputs') == 0 then return 0 end
return redis.call('HSETNX', KEYS[1], ARGV[1], ARGV[2])
"""
STAGES = {
    'context': 'Context', 'shortlist': 'Shortlist', 'gemini': 'Gemini response',
    'layout': 'Layout', 'final': 'Final prompt', 'feedback': 'Feedback',
}
LANGUAGES = (
    'English', 'Hindi', 'Sanskrit', 'Marathi', 'Gujarati', 'Bengali', 'Tamil',
    'Telugu', 'Kannada', 'Punjabi', 'Spanish', 'French', 'Japanese',
)
QUOTES = (
    'मुंबई की हर सुबह समंदर की लहरों की तरह नई उम्मीदें लेकर आती है। सुप्रभात!',

    'लोकल ट्रेन की तरह जीवन भी चलता रहता है, बस अपने सपनों की मंज़िल याद रखिए।',

    'मरीन ड्राइव की ठंडी हवा की तरह आपका हर दिन सुकून और खुशियों से भरा रहे। सुप्रभात!',

    'मुंबई की भागदौड़ में भी सुबह की एक प्याली चाय सुकून का एहसास करा देती है।',    

    'समंदर की लहरें सिखाती हैं कि बार-बार लौटकर कोशिश करना ही जीवन है। सुप्रभात!',

    'मुंबई की ऊँची इमारतों की तरह अपने सपनों को भी नई ऊँचाइयों तक पहुँचने दीजिए।',

    'सुबह की पहली किरण जब समंदर को छूती है, तो हर अधूरा सपना फिर से जाग उठता है।',

    'मुंबई की बारिश हो या ज़िंदगी की मुश्किलें, मुस्कुराकर आगे बढ़ने का अपना ही आनंद है। सुप्रभात!',

    'सिद्धिविनायक के आशीर्वाद से आपके जीवन की हर सुबह सुख, शांति और समृद्धि लेकर आए।',

    'सपनों के इस शहर में हर नई सुबह एक खाली पन्ना है, जिस पर आप अपनी सफलता की कहानी लिख सकते हैं।'
)
QUOTES_BY_CITY = {
    'mumbai': QUOTES,
    'varanasi': (
        'अस्सी घाट की पहली किरण कहती है कि हर दिन फिर से शुरू हो सकता है।',
        'गंगा की तरह चलते रहो, रास्ते अपने आप खुलते जाएँगे।',
        'बनारस के करघे की तरह धैर्य भी धागे-धागे से सुंदरता बुनता है।',
        'काशी की गलियों में धीमे चलो, हर मोड़ पर एक नई कहानी है।',
        'विश्वनाथ के आशीर्वाद से मन में शांति और कदमों में साहस बना रहे।',
    ),
}
LIGHTING_PERIODS = (
    (5, 'pre-dawn'), (7, 'dawn'), (9, 'morning'), (12, 'late-morning'),
    (16, 'afternoon'), (18, 'evening'), (20, 'dusk'), (24, 'night'),
)


# Web or CLI form values -> city, language, date and time checks -> normalized inputs and lighting period
def parse_inputs(fields):
    quote = fields.get('custom_quote', '').strip() or fields.get('preset_quote', '').strip()
    if not quote:
        raise ValueError('Choose a preset or enter a quote.')
    location_key = fields.get('location_key')
    if location_key not in LOCATIONS:
        raise ValueError('Choose Mumbai or Varanasi as the location.')
    language = fields.get('language')
    if language not in LANGUAGES:
        raise ValueError('Choose a supported quote language.')
    try:
        selected = datetime.strptime(f'{fields.get("date")} {fields.get("time")}', '%Y-%m-%d %H:%M')
    except ValueError as exc:
        raise ValueError('Enter a valid date and time, then retry.') from exc

    return {
        'quote': quote, 'language': language, 'location_key': location_key,
        'location': LOCATIONS[location_key]['name'],
        'date': selected.date().isoformat(), 'time': selected.strftime('%H:%M'),
        'devotional': fields.get('devotional') == 'on',
        'include_ritual': fields.get('include_ritual') == 'on',
        'solid_color_background': fields.get('solid_color_background') == 'on',
        'time_of_day': next(label for cutoff, label in LIGHTING_PERIODS if selected.hour < cutoff),
    }


# Normalized inputs -> quote analysis, local lookups and Gemini -> staged results and final prompt
# Yield trace inputs and outputs for the CLI and five result stages for the browser.
# Attach a failure to its stage so both interfaces keep all earlier results on screen.
def pipeline_stages(inputs, checkpoint=None):
    checkpoint = {} if checkpoint is None else checkpoint
    stage = 'context'
    try:
        # Quote and language -> English pass-through or Gemini translation -> English quote
        yield 'trace', ('Translation', 'Input', {'quote': inputs['quote'], 'language': inputs['language']})
        if 'english' not in checkpoint:
            checkpoint['english'] = generator.translate_quote_to_english(inputs['quote'], inputs['language'])
            yield 'checkpoint', ('english', checkpoint['english'])
        english = checkpoint['english']
        yield 'trace', ('Translation', 'Output', {
            'english_quote': english, 'used_gemini': inputs['language'] != 'English',
        })

        # English quote -> spaCy and GoEmotions -> direct keywords and emotion scores
        yield 'trace', ('spaCy keyword extraction', 'Input', english)
        direct_keywords = context.extract_keywords(english)
        yield 'trace', ('spaCy keyword extraction', 'Output', direct_keywords)

        yield 'trace', ('GoEmotions classification', 'Input', english)
        emotions = context.detect_emotions(english)
        yield 'trace', ('GoEmotions classification', 'Output', emotions)

        # Direct keywords -> ConceptNet relation lookup -> expanded keywords and evidence
        yield 'trace', ('ConceptNet expansion', 'Input', direct_keywords)
        if 'conceptnet' not in checkpoint:
            checkpoint['conceptnet'] = context.expand_keywords(direct_keywords)
            yield 'checkpoint', ('conceptnet', checkpoint['conceptnet'])
        expansions, graph_status = checkpoint['conceptnet']
        keywords = list(dict.fromkeys(direct_keywords + [edge['keyword'] for edge in expansions]))
        yield 'trace', ('ConceptNet expansion', 'Output', {
            'status': graph_status, 'edges': expansions, 'combined_keywords': keywords,
        })
        quote_context = {
            'english_quote': english, 'direct_keywords': direct_keywords, 'emotions': emotions,
            'expansions': expansions, 'keywords': keywords, 'graph_status': graph_status,
        }
        yield 'context', quote_context

        stage = 'shortlist'
        city = inputs['location_key']
        solid_color = inputs.get('solid_color_background', False)
        shortlist = {'landmarks': []}
        if not solid_color:
            ranking_inputs = {
                'city': city, 'time_of_day': inputs['time_of_day'],
                'keywords': direct_keywords, 'expansions': expansions, 'emotions': emotions,
            }
            ranking_label = f"{inputs['location']} landmark ranking"
            yield 'trace', (ranking_label, 'Input', ranking_inputs)
            ranked = rank_landmarks(**ranking_inputs)
            shortlist['landmarks'] = ranked[:3]
            yield 'trace', (ranking_label, 'Output', {
                'top_three_ids': [item['id'] for item in shortlist['landmarks']], 'ranked': ranked,
            })
            latitude, longitude = LOCATIONS[city]['coordinates']
            shortlist['weather'] = context.get_weather(latitude, longitude, inputs['date'], inputs['time'])

        yield 'trace', ('Weekday deities', 'Input', inputs['date'])
        weekday, deities = (
            get_daily_deities(date.fromisoformat(inputs['date']), city, shortlist['landmarks'])
            if inputs['devotional'] else (None, [])
        )
        shortlist.update(weekday=weekday, deities=deities)
        if city == 'varanasi' and inputs.get('include_ritual') and shortlist['landmarks']:
            shortlist['rituals'] = get_matching_rituals(inputs['date'], inputs['time'], shortlist['landmarks'])
        yield 'trace', ('Weekday deities', 'Output', {'weekday': weekday, 'deities': deities})
        yield 'shortlist', shortlist

        stage = 'gemini'
        # Quote context and shortlist -> scene instructions, layout choices and Gemini -> validated scene
        scene_inputs = {**inputs, 'devotional': bool(deities)}
        menu, schema = generator.build_scene_request(scene_inputs, quote_context, shortlist)
        instructions = generator.scene_instructions(scene_inputs)
        yield 'trace', ('Gemini scene composition', 'Input', {
            'model': generator.GEMINI_MODEL, 'system_instruction': instructions,
            'contents': menu, 'response_schema': schema,
        })
        response = generator.call_gemini(menu, instructions, response_schema=schema)
        yield 'trace', ('Gemini scene composition', 'Output', response)
        scene = generator.parse_scene(response, shortlist, solid_color=solid_color)
        if solid_color:
            yield 'gemini', scene
        else:
            subject_names = {item['id']: item['name'] for item in deities}
            background_names = {item['id']: item['name'] for item in shortlist['landmarks']}
            subject_names['original_subject'] = scene['original_subject']
            background_names['original_background'] = scene['original_background']
            yield 'gemini', {
                **scene, 'chosen_subjects': [subject_names[item] for item in scene['selected_subject_ids']],
                'chosen_backgrounds': [background_names[item] for item in scene['selected_background_ids']],
            }

        stage = 'layout'
        # Gemini's validated layout ID -> layout table -> quote, photo and focus positions
        layout_id = scene['selected_layout_id']
        layout = {'id': layout_id, **generator.LAYOUTS[layout_id], 'reasoning': scene['reasoning']}
        yield 'trace', ('Layout selection', 'Input', {'available_ids': list(generator.LAYOUTS), 'selected_id': layout_id})
        yield 'trace', ('Layout selection', 'Output', layout)
        yield 'layout', layout

        stage = 'final'
        # Scene, layout and original quote -> fixed photo and image instructions -> final prompt
        yield 'trace', ('Final prompt', 'Input', {
            'scene': scene['chosen_subject'] if solid_color else scene['full_prompt'],
            'layout': layout_id, 'original_quote': inputs['quote'],
        })
        yield 'final', generator.build_final_prompt(scene, scene_inputs)
    except RuntimeError as exc:
        yield 'error', {'stage': stage, 'message': str(exc), 'status': 503}
    except Exception:
        app.logger.exception('Prompt pipeline failed at %s', stage)
        yield 'error', {'stage': stage, 'message': 'Something went wrong while generating the prompt. Please retry.', 'status': 500}


# Browser request -> prompt form, shared pipeline and templates -> HTML page or streamed updates
@app.route('/', methods=['GET', 'POST'])
def index():
    now = datetime.now(INDIA_TIMEZONE)
    form = {
        'location_key': LOCATION_KEY, 'preset_quote': QUOTES[0], 'custom_quote': QUOTES[0],
        'language': 'Hindi', 'date': now.date().isoformat(), 'time': now.strftime('%H:%M'), 'devotional': '',
        'solid_color_background': '', 'include_ritual': '',
    }
    page = {'form': form, 'quotes': QUOTES, 'languages': LANGUAGES, 'stages': STAGES, 'results': {}}
    page['locations'] = [(key, location['name']) for key, location in LOCATIONS.items()]
    page['quotes_by_city'] = QUOTES_BY_CITY
    if request.method == 'GET':
        return render_template('index.html', **page)

    form.update({name: request.form.get(name, value) for name, value in form.items()})
    form['custom_quote'] = request.form.get('custom_quote', '')
    page['quotes'] = QUOTES_BY_CITY.get(form['location_key'], QUOTES)
    streaming = request.headers.get('Accept') == STREAM_TYPE
    retry_id = request.form.get('attempt_id', '') if request.form.get('retry') == '1' else ''
    attempt_id = ''
    attempt_key = ''
    checkpoint = {}
    try:
        inputs = parse_inputs(form)
        if feedback.configured():
            if not session.get('feedback_owner'):
                session['feedback_owner'] = uuid4().hex
            attempt_id = UUID(retry_id).hex if retry_id else uuid4().hex
            attempt_key = f'{feedback.PREFIX}attempt:{session["feedback_owner"]}:{attempt_id}'
            if retry_id:
                saved_inputs, english, conceptnet = feedback.redis(
                    'HMGET', attempt_key, 'inputs', 'english', 'conceptnet',
                )
                if saved_inputs is None:
                    raise ValueError('This attempt expired. Select Generate prompt to start again.')
                saved_inputs = json.loads(saved_inputs)
                saved_inputs.setdefault('solid_color_background', False)
                saved_inputs.setdefault('include_ritual', False)
                if saved_inputs != inputs:
                    raise ValueError('The inputs changed. Select Generate prompt to start a new attempt.')
                checkpoint = {
                    name: json.loads(value)
                    for name, value in (('english', english), ('conceptnet', conceptnet)) if value is not None
                }
            else:
                feedback.redis(
                    'EVAL', "redis.call('HSET', KEYS[1], 'inputs', ARGV[1]); return redis.call('EXPIRE', KEYS[1], ARGV[2])",
                    1, attempt_key, json.dumps(inputs, ensure_ascii=False), ATTEMPT_LIFETIME,
                )
        elif retry_id:
            raise ValueError('Retry storage is unavailable. Select Generate prompt to start again.')
    except feedback.FeedbackError as exc:
        if retry_id:
            error = {'stage': 'error', 'message': str(exc)}
            if streaming:
                return Response(json.dumps(error, ensure_ascii=False) + '\n', status=503, mimetype=STREAM_TYPE)
            return render_template('index.html', error=error, attempt_id=retry_id, **page), 503
        app.logger.warning('Generation checkpoint could not be initialized.')
        attempt_id = attempt_key = ''
    except ValueError as exc:
        error = {'stage': 'error', 'message': str(exc)}
        if streaming:
            return Response(json.dumps(error, ensure_ascii=False) + '\n', status=400, mimetype=STREAM_TYPE)
        return render_template('index.html', error=error, **page), 400

    page['attempt_id'] = attempt_id
    page['inputs'] = inputs
    results = page['results']

    # Validated form inputs -> shared pipeline and feedback setup -> browser stages
    def updates():
        for stage, value in pipeline_stages(inputs, checkpoint):
            if stage == 'checkpoint':
                if attempt_key:
                    name, payload = value
                    try:
                        feedback.redis('EVAL', SAVE_ATTEMPT_STEP, 1, attempt_key, name, json.dumps(payload, ensure_ascii=False))
                    except feedback.FeedbackError:
                        app.logger.warning('Generation checkpoint could not save %s.', name)
                continue
            if stage == 'trace':
                continue
            yield stage, value
            if stage == 'final':
                yield 'feedback', feedback.start_run(inputs, results)

    if streaming:
        # Browser stages -> template rendering and JSON encoding -> one update per line
        def stream():
            yield json.dumps({'stage': 'start', 'attempt_id': attempt_id}) + '\n'
            for stage, value in updates():
                if stage == 'error':
                    yield json.dumps({'stage': 'error', 'message': value['message']}, ensure_ascii=False) + '\n'
                    return
                results[stage] = value
                event = {'stage': stage, 'html': render_template('index.html', fragment=stage, **page)}
                if stage == 'gemini':
                    event['selected'] = [value['selected_subject_ids'], value.get('selected_background_ids', [])]
                yield json.dumps(event, ensure_ascii=False) + '\n'

        return Response(stream_with_context(stream()), mimetype=STREAM_TYPE, headers={'Cache-Control': 'no-store'})

    results.update(updates())
    error = results.pop('error', None)
    return render_template('index.html', error=error, **page), error['status'] if error else 200


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001)
