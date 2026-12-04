import json
import logging
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv(Path(__file__).with_name('.env'))
GEMINI_MODEL = os.getenv('VIBZEE_LLM_MODEL', 'gemini-3.1-flash-lite')
PHOTO_SPACE = 'Leave a clear 2.5 × 2.5 inch square space for the photo.'
PHOTO_GUARDRAILS = (
    'Keep the quote and photo spaces separate. Leave the photo space free of text and focal details. '
    'Keep both spaces clear of the main subject and sacred elements such as deity faces, sacred objects, '
    'temple spires, domes, and minarets.'
)

LAYOUTS = {
    'LT-V': {'quote': 'in the upper left', 'photo': 'below the quote in the upper-left area', 'focus': 'lower right'},
    'RT-V': {'quote': 'in the upper right', 'photo': 'below the quote in the upper-right area', 'focus': 'lower left'},
    'LB-V': {'quote': 'in the lower left', 'photo': 'above the quote in the lower-left area', 'focus': 'upper right'},
    'RB-V': {'quote': 'in the lower right', 'photo': 'above the quote in the lower-right area', 'focus': 'upper left'},
    'LT-H': {'quote': 'in the upper left', 'photo': 'to the right of the quote along the top', 'focus': 'lower right'},
    'RT-H': {'quote': 'in the upper right', 'photo': 'to the left of the quote along the top', 'focus': 'lower left'},
    'LB-H': {'quote': 'in the lower left', 'photo': 'to the right of the quote along the bottom', 'focus': 'upper right'},
    'RB-H': {'quote': 'in the lower right', 'photo': 'to the left of the quote along the bottom', 'focus': 'upper left'},
}
SCENE_TEXT_FIELDS = ('original_subject', 'original_background', 'reasoning', 'full_prompt')
SOLID_SCENE_TEXT_FIELDS = ('chosen_subject', 'background_color', 'reasoning')
SELECTION_OPTIONS = {
    'selected_subject_ids': ('deities', 'original_subject'),
    'selected_background_ids': ('landmarks', 'original_background'),
}

TRANSLATION_INSTRUCTIONS = (
    'Translate the supplied quote from its declared language into natural English. '
    'Preserve its meaning and imagery. Return only the English translation as plain text.'
)

BASE_SCENE_GUIDANCE = """
Propose one concrete original subject and one original Mumbai background before selecting the final scene.
If the quote contains a specific visual location or subject, prioritize that location or subject over suggested options and ensure the Gemini proposal includes it in the detailed understanding.
Compare them with every offered option and choose what best expresses the quote and gives the composition
clear space. Use at most one named landmark that is culturally neutral or aligns with the devotional and cultural theme. Eg: If the main candidate is a diety or culturally signficant then the landmark must be culturally supporting or neutral, if hindu god then hindu temple or culturally neutral landmark, if muslim god then mosque or culturally neutral landmark, if christian god then church or culturally neutral landmark.

If you blend subjects, put the main one first and give them distinct visual roles. 
 You may blend that landmark with the original background if the original scenery reads as atmosphere around the identifiable landmark.
 Treat an original setting as an imagined Mumbai scene and preserve the identity of any selected landmark.
 Use the supplied descriptions to inform the scene, but add your own visual details, lighting, and style.
 The landmark can be shown from different angles and distances but must be recognizable.
 The placement of the subject and background should be visually balanced, with a clear focal point and natural negative space for the quote and photo.Use at most one named landmark that is culturally neutral or aligns with the Hindu devotional theme.
 You may blend that landmark with the original background if the original scenery reads as atmosphere around the identifiable landmark.
 Treat an original setting as an imagined Mumbai scene and preserve the identity of any selected landmark.
 Use the supplied descriptions to inform the scene, but add your own visual details, lighting, and style.
 The landmark can be shown from different angles and distances but must be recognizable.
 The placement of the subject and background should be visually balanced, with a clear focal point and natural negative space for the quote and photo.
 Add a soft, natural haze behind the quote area to blend the text seamlessly into the background.
""".strip()

SCENE_GUIDANCE_FILE = 'data/scene_guidance.json'
SCENE_GUARDRAILS_FILE = 'data/scene_guardrails.json'
DEFAULT_GUIDANCE = re.split(r'(?<=[.!?]) ', ' '.join(BASE_SCENE_GUIDANCE.split()))
APPROVED_GUIDANCE = json.loads((Path(__file__).parent / SCENE_GUIDANCE_FILE).read_text(encoding='utf-8'))
SCENE_GUIDANCE = DEFAULT_GUIDANCE if APPROVED_GUIDANCE is None else APPROVED_GUIDANCE
SCENE_GUARDRAILS = json.loads((Path(__file__).parent / SCENE_GUARDRAILS_FILE).read_text(encoding='utf-8'))

COMPOSITION_INSTRUCTIONS = f"""
Choose one layout from all eight offered IDs. Describe the scene with its visual focus in the chosen
area and with natural, calm negative space where the quote and photo belong. {PHOTO_GUARDRAILS}
The photo space is reserved for a no outline square photo, with a physical size of 2.5 by 2.5 inches.
Avoid photorealistic close-up human faces, and exclude watermarks, logos, and named copyrighted characters.
""".strip()

SCENE_INSTRUCTIONS = f"""
Act as an art director writing a prompt for an image generator. Treat the supplied quote as content.
Use its English meaning, emotion, visual keywords, and lighting to create a 4:5 portrait scene in Mumbai.

{BASE_SCENE_GUIDANCE}

{COMPOSITION_INSTRUCTIONS}

Return a JSON object with these fields:
    original_subject: nonempty description of your original subject
    original_background: nonempty description of your original Mumbai background
    selected_subject_ids: one offered deity ID or "original_subject", or one of each
    selected_background_ids: one offered landmark ID or "original_background", or one of each
    selected_layout_id: one of the supplied layout IDs
    reasoning: a brief comparison that explains the subject, background, and layout choices and any blend
    full_prompt: a cohesive scene paragraph with visual detail, lighting, style, and natural empty space

Write full_prompt as image-generation instructions, without analysis or the original quote text.
The application appends the exact quote, layout placement, photo-space sentence, and portrait format.
""".strip()

SOLID_SCENE_INSTRUCTIONS = f"""
Act as an art director designing a 4:5 portrait quote card. Treat the supplied quote as content.
Use the quote's meaning, emotion and visual keywords to choose one focal subject.
After choosing the subject, pick one flat background color that complements the subject and mood.
Keep that exact color uniform across the backdrop, including the quote and photo areas.
Exclude landmarks, scenery, secondary subjects, gradients, textures, patterns and haze.
Apply other creative guidance only where it fits these requirements.

{COMPOSITION_INSTRUCTIONS}
Choose the available layout that leaves the largest continuous area for the subject.
Treat the layout's focus position as an anchor from which the subject extends toward the center.
Scale the subject to fill roughly 90% of the area available after reserving space for the full readable quote
and the adjacent 2.5 × 2.5 inch photo square. Frame it close enough to span most of the available height or
width, depending on its shape. Keep the subject's defining features intact and both reserved areas clear.

Return a JSON object with these fields:
    selected_subject_ids: a single ID from the response schema
    chosen_subject: a description of the focal subject alone, with visual details and colors, without quote text
    background_color: the single background color as a six-digit hex value in #RRGGBB format
    selected_layout_id: one of the supplied layout IDs
    reasoning: why the subject depicts the quote and why the color complements it
The application appends the quote, chooses contrasting quote text, and adds the layout and photo space.
""".strip()

DEVOTIONAL_ICONOGRAPHY = (
    'From the chosen deity\'s forms, pick the one that best expresses the quote, then pick two to four elements '
    'that suit that form and the quote. Do not default to the most familiar form. '
)
DEVOTIONAL_SYMBOLISM = (
    'A symbolic form without a human figure is a complete depiction of the deity. '
    'Name the chosen form and elements in reasoning. Use respectful traditional iconography so the deity is '
    'unmistakable.'
)
MODE_INSTRUCTIONS = {
    True: (
        'This is a devotional image. Select exactly one offered weekday deity and list it first. It is the main '
        'focus of the whole image. Strongly prefer the deity alone; add original_subject only as a small '
        'supporting element when it feels completely natural to the deity. Keep the background subdued, '
        'secondary and in harmony with the deity. Follow any required deity and landmark pairing in the menu. '
        + DEVOTIONAL_ICONOGRAPHY
        + 'Build an original composition with your own pose details, setting, colours and light. '
        + DEVOTIONAL_SYMBOLISM
    ),
    False: (
        'This is not a devotional image. Always select one offered landmark and build the scene around it and '
        'the meaning of the quote. Your original subject is not automatically the main focus; keep it a natural '
        'part of the scene that supports the landmark and quote. Do not add any deity or idol.'
    ),
}
SOLID_MODE_INSTRUCTIONS = {
    True: (
        'Select exactly one offered weekday deity and depict it as the only focal subject. '
        + DEVOTIONAL_ICONOGRAPHY
        + 'Show the chosen form and elements as part of the focal subject and adapt them to the flat backdrop. '
        + DEVOTIONAL_SYMBOLISM
    ),
    False: 'Choose an original subject. Do not add any deity or idol.',
}


# Apply the chosen background and devotional rules before compatible guidance and guardrails.
def scene_instructions(inputs, guidance=None, guardrails=None):
    guidance = SCENE_GUIDANCE if guidance is None else guidance
    guardrails = SCENE_GUARDRAILS if guardrails is None else guardrails
    if inputs.get('solid_color_background'):
        instructions = f'{SOLID_SCENE_INSTRUCTIONS}\n\n{SOLID_MODE_INSTRUCTIONS[inputs["devotional"]]}'
        if guidance:
            instructions += '\n\nCreative guidance where compatible with solid-color mode:\n' + ' '.join(guidance)
    else:
        instructions = SCENE_INSTRUCTIONS
        if guidance != DEFAULT_GUIDANCE:
            instructions = instructions.replace(BASE_SCENE_GUIDANCE, ' '.join(guidance), 1)
        if inputs['location'] != 'Mumbai':
            instructions = instructions.replace('Mumbai', inputs['location'])
            instructions += '\nKeep the setting in the selected city even if the quote names another city.'
        instructions = f'{instructions}\n\n{MODE_INSTRUCTIONS[inputs["devotional"]]}'
    if guardrails:
        instructions += (
            '\n\nAdditional image guardrails. Apply these over creative preferences while preserving the '
            'fixed requirements, output schema, layout, quote, photo space, and mode above. Follow earlier '
            'guardrails when two rules conflict.\n'
            + '\n'.join(f'- {rule}' for rule in guardrails)
        )
    return instructions


# Request text, instructions and optional schema -> configured Gemini model -> plain text or JSON text
def call_gemini(contents, instruction, *, response_schema=None, model=GEMINI_MODEL, timeout_ms=60000):
    api_key = os.getenv('VIBZEE_LLM_API_KEY')
    if not api_key:
        raise RuntimeError('Gemini is unavailable. Set VIBZEE_LLM_API_KEY and retry.')

    config = types.GenerateContentConfig(
        system_instruction=instruction,
        response_mime_type='application/json' if response_schema else 'text/plain',
        response_json_schema=response_schema,
        temperature=0.85 if response_schema else 0,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    try:
        with genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_ms)) as client:
            response = client.models.generate_content(model=model, contents=contents, config=config)
            return (response.text or '').strip()
    except Exception as exc:
        action = 'compose the scene' if response_schema else 'translate the quote'
        logging.getLogger(__name__).warning(
            'Gemini could not %s (model=%s, error=%s, code=%s).',
            action, model, type(exc).__name__, getattr(exc, 'code', None),
        )
        raise RuntimeError(f'Gemini could not {action}. Please retry.') from exc


# Quote and language -> English pass-through or Gemini translation -> English text for analysis
def translate_quote_to_english(quote, language):
    if language.casefold() == 'english':
        return quote
    request = json.dumps({'language': language, 'quote': quote}, ensure_ascii=False)
    translated = call_gemini(request, TRANSLATION_INSTRUCTIONS)
    if not translated:
        raise RuntimeError('Gemini returned an empty translation. Please retry.')
    return translated


def scene_selections(shortlist, solid_color):
    if solid_color:
        subjects = [option['id'] for option in shortlist['deities']] or ['original_subject']
        return {'selected_subject_ids': (subjects, 1, 'original_subject')}
    return {
        field: ([option['id'] for option in shortlist[group]] + [original_id], 2, original_id)
        for field, (group, original_id) in SELECTION_OPTIONS.items()
    }


# Quote context and shortlist -> deity, landmark and layout IDs -> Gemini menu and response schema
def build_scene_request(inputs, context, shortlist):
    solid_color = inputs.get('solid_color_background', False)
    menu = {
        'quote_language': inputs['language'], 'quote': inputs['quote'],
        'english_quote': context['english_quote'], 'time_of_day': inputs['time_of_day'],
        'emotion_scores': context['emotions'], 'direct_keywords': context['direct_keywords'],
        'expanded_keywords': context['expansions'], 'weekday': shortlist['weekday'],
        'deity_options': shortlist['deities'],
    }
    if not solid_color:
        menu = {'location': inputs['location'], **menu}
        if shortlist.get('weather'):
            menu['weather'] = shortlist['weather']
        menu['landmark_options'] = [
            {key: landmark[key] for key in ('id', 'name', 'score', 'visual_description')}
            for landmark in shortlist['landmarks']
        ]
    if any(option.get('landmark_id') for option in shortlist['deities']):
        menu['deity_instruction'] = (
            'Choose one offered deity and select its landmark_id as your named background. '
            'That landmark is required for this scene. Prefer weekday_preferred options when they fit the quote.'
        )
    if shortlist.get('rituals'):
        for option in menu['landmark_options']:
            rituals = [
                {'name': ritual['name'], 'elements': ritual['elements']}
                for ritual in shortlist['rituals'] if ritual['landmark_id'] == option['id']
            ]
            if rituals:
                option['ritual_options'] = rituals
        menu['ritual_instruction'] = (
            'Depict one listed ritual only if its landmark is selected as a background. '
            'Use its listed visual elements and preserve the selected landmark. '
            'Otherwise use an ordinary setting.'
        )
    menu['layouts'] = LAYOUTS
    text_fields = SOLID_SCENE_TEXT_FIELDS if solid_color else SCENE_TEXT_FIELDS
    properties = {field: {'type': 'string'} for field in text_fields}
    for field, (options, max_items, _) in scene_selections(shortlist, solid_color).items():
        properties[field] = {
            'type': 'array', 'minItems': 1, 'maxItems': max_items,
            'items': {'type': 'string', 'enum': options},
        }
    properties['selected_layout_id'] = {'type': 'string', 'enum': list(LAYOUTS)}
    schema = {'type': 'object', 'properties': properties, 'required': list(properties)}
    return json.dumps(menu, ensure_ascii=False, indent=2), schema


# Gemini response and shortlist -> required text, selection and layout ID checks -> validated scene
def parse_scene(response, shortlist, *, solid_color=False):
    try:
        scene = json.loads(response)
    except (TypeError, ValueError) as exc:
        raise RuntimeError('Gemini returned invalid scene JSON. Please retry.') from exc

    text_fields = SOLID_SCENE_TEXT_FIELDS if solid_color else SCENE_TEXT_FIELDS
    if not isinstance(scene, dict) or any(
        not isinstance(scene.get(field), str) or not scene[field].strip() for field in text_fields
    ):
        raise RuntimeError('Gemini returned an incomplete scene. Please retry.')

    for field, (allowed, max_items, original_id) in scene_selections(shortlist, solid_color).items():
        selected = scene.get(field)
        if (
            not isinstance(selected, list) or not 1 <= len(selected) <= max_items
            or any(not isinstance(item, str) or item not in allowed for item in selected)
            or len(set(selected)) != len(selected) or (len(selected) == 2 and original_id not in selected)
        ):
            name = field.removeprefix('selected_').removesuffix('_ids')
            raise RuntimeError(f'Gemini returned invalid {name} choices. Please retry.')

    varanasi_deities = {
        option['id']: option['landmark_id'] for option in shortlist['deities'] if 'landmark_id' in option
    }
    if varanasi_deities:
        subject_id = scene['selected_subject_ids'][0]
        if subject_id not in varanasi_deities:
            raise RuntimeError('Gemini did not select an offered deity. Please retry.')
        landmark_id = varanasi_deities[subject_id]
        if landmark_id and landmark_id not in scene.get('selected_background_ids', ()):
            raise RuntimeError('Gemini did not pair the deity with its landmark. Please retry.')

    if solid_color:
        color = scene['background_color'].strip()
        if not re.fullmatch(r'#[0-9a-fA-F]{6}', color):
            raise RuntimeError('Gemini returned an invalid background hex color. Please retry.')
        scene['background_color'] = color.upper()

    # Selected layout ID -> lookup in the eight allowed layouts -> accepted ID or retryable error
    layout_id = scene.get('selected_layout_id')
    if not isinstance(layout_id, str) or layout_id not in LAYOUTS:
        raise RuntimeError('Gemini returned an unavailable layout. Please retry.')

    scene.pop('ritual', None)
    if not solid_color:
        backgrounds = scene['selected_background_ids']
        ritual = next((entry for entry in shortlist.get('rituals', ()) if entry['landmark_id'] in backgrounds), None)
        if ritual:
            scene['ritual'] = ritual
    return scene


# Scene and original inputs -> chosen layout and fixed photo and portrait rules -> copyable image prompt
def build_final_prompt(scene, inputs):
    layout = LAYOUTS[scene['selected_layout_id']]
    devotion = 'Make the deity the main focus of the whole image and keep the background understated. '
    focus = f'Place the main visual focus in the {layout["focus"]}. '
    quote_color = ''
    if inputs.get('solid_color_background'):
        background = scene['background_color']
        # Compare black and white text against the background using its linear sRGB luminance.
        channels = [int(background[start:start + 2], 16) / 255 for start in (1, 3, 5)]
        linear = [value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in channels]
        luminance = sum(weight * value for weight, value in zip((0.2126, 0.7152, 0.0722), linear))
        black_contrast = (luminance + 0.05) / 0.05
        white_contrast = 1.05 / (luminance + 0.05)
        quote_color = ' in black (#000000)' if black_contrast >= white_contrast else ' in white (#FFFFFF)'
        focus = (
            f'Anchor the subject toward the {layout["focus"]} and extend it toward the center. '
            'Frame the subject large enough to fill most of the space around the quote and photo square, '
            'keeping both areas clear and the subject’s defining features intact. '
        )
        artwork = (
            f'Create a quote card with one focal subject: {scene["chosen_subject"].strip().rstrip(".")}. '
            f'Use a uniform, flat solid-color background of exactly {background}, including behind the quote '
            'and throughout the reserved photo space. Keep it free of scenery, gradients, textures, patterns and haze. '
        )
    else:
        artwork = f'{scene["full_prompt"].strip()} '
        if ritual := scene.get('ritual'):
            elements = ', '.join(ritual['elements'])
            artwork += f'Depict {ritual["name"]} at the selected landmark, using {elements}. '
    return (
        f'{artwork}'
        f'{devotion if inputs["devotional"] else ""}'
        f'{focus}'
        f'Render the following exact quote in {inputs["language"]} in its original script, '
        f'{layout["quote"]}, using clean, high-contrast typography{quote_color}: “{inputs["quote"]}” '
        f'Position the photo space {layout["photo"]}. {PHOTO_SPACE} '
        'Preserve this as a naturally empty, uninterrupted area of the surrounding background, large enough '
        'to accommodate a 2.5 × 2.5 inch photograph added externally after image generation. This region must '
        'remain visually indistinguishable from the surrounding background. Do not render any visible box, '
        'frame, border, outline, rectangular patch, placeholder graphic, or photograph. The reserved space '
        'must exist purely through natural negative space in the scene. '
        f'{PHOTO_GUARDRAILS} 4:5 portrait aspect ratio image.'
    )
