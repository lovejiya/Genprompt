import json
import os
from functools import cache
from pathlib import Path
from time import monotonic
from urllib.parse import unquote

import requests


MODEL_DIR = Path(__file__).resolve().parent / 'models' / 'go_emotions'
CONCEPTNET_API = 'https://gateway.pipeworx.io/v1/tools/conceptnet_lookup'
CONCEPTNET_RELATIONS = {'Synonym', 'SimilarTo', 'RelatedTo', 'HasProperty', 'SymbolOf', 'IsA', 'AtLocation'}


# City coordinates and selected hour in IST -> weather context when available
def get_weather(latitude, longitude, selected_date, selected_time):
    hour = f'{selected_date}T{selected_time[:2]}:00'
    fields = ('temperature_2m', 'cloud_cover', 'precipitation')
    try:
        response = requests.get(
            'https://api.open-meteo.com/v1/forecast',
            params={
                'latitude': latitude, 'longitude': longitude, 'timezone': 'Asia/Kolkata',
                'start_date': selected_date, 'end_date': selected_date, 'hourly': ','.join(fields),
            },
            timeout=3,
        )
        response.raise_for_status()
        hourly = response.json()['hourly']
        index = hourly['time'].index(hour)
        weather = {field: hourly[field][index] for field in fields}
        return {field: value for field, value in weather.items() if value is not None} or None
    except (requests.RequestException, KeyError, ValueError, TypeError, IndexError):
        return None


# Keyword text -> case folding and whitespace cleanup -> normalized match key
def normalize_keyword(text):
    return ' '.join(text.casefold().replace('_', ' ').split())


# Installed spaCy English model -> cached loading -> parser for entities, phrases and lemmas
@cache
def _english_nlp():
    try:
        import spacy

        return spacy.load('en_core_web_sm')
    except (ImportError, OSError) as exc:
        raise RuntimeError('The spaCy English model is unavailable. Install the project requirements.') from exc


# English quote -> spaCy entities, noun phrases, words and lemmas -> unique normalized keywords
def extract_keywords(english_quote):
    doc = _english_nlp()(english_quote)
    terms = [entity.text for entity in doc.ents]
    for chunk in doc.noun_chunks:
        if chunk.root.pos_ in {'NOUN', 'PROPN'}:
            words = [token.text for token in chunk if token.is_alpha and token.pos_ not in {'DET', 'PRON'}]
            if len(words) > 1:
                terms.append(' '.join(words))
    for token in doc:
        if token.is_alpha and not token.is_stop and token.pos_ in {'NOUN', 'PROPN', 'VERB', 'ADJ'}:
            terms.extend((token.text, token.lemma_ or token.text))
    return list(dict.fromkeys(normalize_keyword(term) for term in terms))


# Local GoEmotions files -> cached loading and token limit -> tokenizer, model session and labels
@cache
def _emotion_model():
    try:
        import onnxruntime
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(MODEL_DIR / 'tokenizer.json'))
        tokenizer.enable_truncation(max_length=512)
        labels = json.loads((MODEL_DIR / 'config.json').read_text(encoding='utf-8'))['id2label']
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        session = onnxruntime.InferenceSession(
            str(MODEL_DIR / 'model_quantized.onnx'), sess_options=options, providers=['CPUExecutionProvider'],
        )
        return tokenizer, session, labels
    except Exception as exc:
        raise RuntimeError('The GoEmotions model could not load. Prepare the project model files.') from exc


# English quote -> GoEmotions tokenizer, classifier and sigmoid -> confidence score per emotion
def detect_emotions(english_quote):
    tokenizer, session, labels = _emotion_model()
    try:
        import numpy as np

        encoded = tokenizer.encode(english_quote)
        features = {
            'input_ids': encoded.ids,
            'attention_mask': encoded.attention_mask,
            'token_type_ids': encoded.type_ids,
        }
        model_inputs = {item.name: np.array([features[item.name]], dtype=np.int64) for item in session.get_inputs()}
        logits = session.run(None, model_inputs)[0][0]
        scores = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
        return {labels[str(i)]: float(scores[i]) for i in np.argsort(-scores, kind='stable')}
    except Exception as exc:
        raise RuntimeError('Emotion analysis failed. Please retry.') from exc


# Direct keywords -> Pipeworx ConceptNet lookup and English relation filters -> expansion evidence and status
# Return the matches collected so far if a lookup times out, fails, or reaches the quota.
def expand_keywords(keywords):
    edges = {}
    if not keywords:
        return [], 'No terms to expand'

    api_key = os.getenv('PIPEWORX_API_KEY', '').strip()
    page_size = 100
    deadline = monotonic() + 12
    try:
        with requests.Session() as session:
            session.headers.update({'Accept': 'application/json', 'User-Agent': 'Vibzee/2.0'})
            if api_key:
                session.headers['Authorization'] = f'Bearer {api_key}'
            for seed in keywords:
                node = f"/c/en/{seed.replace(' ', '_')}"
                offset = 0
                while True:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise TimeoutError

                    response = session.post(
                        CONCEPTNET_API,
                        json={'term': seed, 'lang': 'en', 'limit': page_size, 'offset': offset},
                        timeout=min(3, remaining),
                    )
                    if response.status_code == 404:
                        break
                    response.raise_for_status()
                    page = response.json()['edges']

                    for edge in page:
                        relation = edge['rel']['label']
                        start = edge['start']
                        end = edge['end']
                        if relation not in CONCEPTNET_RELATIONS or start.get('language') != 'en' or end.get('language') != 'en':
                            continue
                        start_id = unquote(start.get('term') or start.get('@id', ''))
                        end_id = unquote(end.get('term') or end.get('@id', ''))
                        if start_id == node or start_id.startswith(f'{node}/'):
                            other = end
                        elif end_id == node or end_id.startswith(f'{node}/'):
                            other = start
                        else:
                            continue
                        keyword = normalize_keyword(other['label'])
                        if keyword and keyword != seed:
                            evidence = {
                                'keyword': keyword, 'seed': seed, 'relation': relation,
                                'start': start['label'], 'end': end['label'],
                                'source': edge.get('@id') or edge.get('dataset', ''),
                            }
                            edges[(seed, keyword, relation, evidence['start'], evidence['end'])] = evidence

                    if len(page) < page_size:
                        break
                    offset += len(page)
    except (requests.RequestException, TimeoutError, KeyError, TypeError, ValueError, AttributeError) as exc:
        limited = getattr(getattr(exc, 'response', None), 'status_code', None) == 429
        reason = 'Pipeworx rate limit reached' if limited else 'Hosted ConceptNet lookup interrupted'
        fallback = 'using partial results' if edges else 'using extracted keywords'
        return list(edges.values()), f'{reason}; {fallback}'
    return list(edges.values()), 'Hosted ConceptNet lookup complete'
