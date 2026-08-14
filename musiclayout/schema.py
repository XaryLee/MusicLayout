"""MusicLayout serialization, parsing, and validation.

Paper correspondence — ``MusicLayout Representation`` (§Methodology): this is
the executable definition of the paper's discrete, time-aligned layout. It
normalizes symbolic attributes to the closed MusicLayout vocabulary, serializes
piece-level families and segment-level attributes, then validates a generated
layout before it conditions audio-token decoding. Integer-second spans and
``instrument:register:density:energy`` tuples implement the compact schema.
"""

from __future__ import annotations
import re
import statistics
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
ROLE_ORDER = ['drums', 'bass', 'chord', 'pad', 'lead', 'vocal', 'fx', 'other']
INSTRUMENT_CATEGORY_ORDER = ['acoustic_piano', 'electric_piano', 'plucked_keyboard', 'mallet_bell', 'organ', 'accordion_harmonica', 'acoustic_guitar', 'electric_guitar', 'bass', 'strings', 'orchestral', 'synth_strings', 'choir_voice', 'brass', 'sax', 'woodwind', 'synth_lead', 'synth_pad', 'synth_fx', 'world_plucked', 'percussion', 'reverse_cymbal', 'sound_fx', 'drums', 'other']
ALLOWED_INSTRUMENT_CATEGORIES = set(INSTRUMENT_CATEGORY_ORDER)
ALLOWED_LABELS = {'intro', 'verse', 'prechorus', 'chorus', 'bridge', 'breakdown', 'outro', 'transition', 'hook', 'solo', 'build'}
ALLOWED_REGISTER = {'low', 'mid', 'high'}
ALLOWED_CHANGE = {'entry', 'continuation', 'lift', 'drop', 'contrast', 'outro'}
ALLOWED_FAM_ROLE = {'intro_anchor', 'primary_repeat', 'secondary_repeat', 'adjacent_variant', 'outro_anchor', 'unique'}
ALLOWED_VARIATION = {'unique', 'same', 'light_var', 'strong_var'}
ALLOWED_TEXTURE = {'layered', 'rhythm_driven', 'melodic_front', 'harmonic_bed', 'percussive', 'build_up', 'sparse_pulse', 'lead_front', 'contrast', 'other'}
LABEL_MAP = {'break': 'breakdown', 'breakdown': 'breakdown', 'pre_chorus': 'prechorus', 'pre-chorus': 'prechorus', 'prechorus': 'prechorus', 'instrumental': 'solo', 'solo': 'solo', 'build_up': 'build', 'build': 'build', 'ending': 'outro'}
TEXTURE_MAP = {'layered_lead_pad': 'layered', 'rhythm_driven': 'rhythm_driven', 'melodic_front': 'melodic_front', 'sustained_pad': 'harmonic_bed', 'sparse_arrangement': 'sparse_pulse', 'harmonic_bed': 'harmonic_bed', 'percussive': 'percussive', 'build_up': 'build_up', 'sparse_pulse': 'sparse_pulse', 'lead_front': 'lead_front', 'contrast': 'contrast'}
CHANGE_MAP = {'entry': 'entry', 'continuation': 'continuation', 'variation': 'continuation', 'varied': 'continuation', 're_entry': 'continuation', 'contrast': 'contrast', 'drop': 'drop', 'lift': 'lift', 'outro': 'outro'}
FAM_ROLE_MAP = {'intro_anchor': 'intro_anchor', 'primary_repeat': 'primary_repeat', 'secondary_repeat': 'secondary_repeat', 'adjacent_variant': 'adjacent_variant', 'outro_anchor': 'outro_anchor', 'unique': 'unique'}
VARIATION_MAP = {'unique': 'unique', 'same': 'same', 'light': 'light_var', 'light_var': 'light_var', 'strong': 'strong_var', 'strong_var': 'strong_var', 'low': 'light_var', 'medium': 'light_var', 'med': 'light_var', 'high': 'strong_var'}
ROLE_MAP = {'vocal_like': 'vocal', 'vox': 'vocal', 'voice': 'vocal', 'sfx': 'fx'}
FAMILY_RE = re.compile('<fam>\\s+id=(?P<id>\\S+)\\s+members=(?P<members>\\S+)\\s+count=(?P<count>\\d+)\\s+adj=(?P<adj>\\S+)\\s*</fam>', re.DOTALL)
LAYOUT_BLOCK_RE = re.compile('^\\s*<layout>\\s*(?P<families_block><families>\\s*(?P<families>.*?)\\s*</families>\\s*)?<segments>\\s*(?P<segments>.*?)\\s*</segments>\\s*</layout>\\s*$', re.DOTALL)
SEGMENT_WITH_DYNAMICS_RE = re.compile('(?m)^<seg>\\s+id=(?P<id>s\\d+)\\s+time=(?P<time>[0-9]+(?:\\.[0-9])?-[0-9]+(?:\\.[0-9])?)\\s+label=(?P<label>\\S+)\\s+energy=(?P<energy>\\S+)\\s+density=(?P<density>\\S+)\\s+texture=(?P<texture>\\S+)\\s+change=(?P<change>\\S+)\\s+fam=(?P<fam>\\S+)\\s+fam_role=(?P<fam_role>\\S+)\\s+variation=(?P<variation>\\S+)\\s+repeat=(?P<repeat>true|false)\\s*\\n<roles>\\s*(?P<roles>.*?)\\s*</roles>\\s*</seg>', re.DOTALL)
SEGMENT_RE = re.compile('(?m)^<seg>\\s+id=(?P<id>s\\d+)\\s+time=(?P<time>\\d+-\\d+)\\s+label=(?P<label>\\S+)\\s+texture=(?P<texture>\\S+)\\s+change=(?P<change>\\S+)\\s+fam=(?P<fam>\\S+)\\s+fam_role=(?P<fam_role>\\S+)\\s+variation=(?P<variation>\\S+)\\s+repeat=(?P<repeat>true|false)\\s*\\n<roles>\\s*(?P<roles>.*?)\\s*</roles>\\s*</seg>', re.DOTALL)

@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    errors: Tuple[str, ...]

def _normalize_enum(value: Optional[str], allowed: set[str], mapping: Dict[str, str], default: str) -> str:
    if value is None:
        return default
    value = str(value).strip().lower()
    value = mapping.get(value, value)
    return value if value in allowed else default

def normalize_label(value: Optional[str]) -> str:
    return _normalize_enum(value, ALLOWED_LABELS, LABEL_MAP, 'transition')

def normalize_density(value: Optional[str]) -> str:
    value = _normalize_enum(value, {'sparse', 'medium', 'med', 'dense'}, {}, 'med')
    return 'med' if value == 'medium' else value

def normalize_register(value: Optional[str]) -> str:
    return _normalize_enum(value, ALLOWED_REGISTER, {}, 'mid')

def normalize_energy(value: Optional[str]) -> str:
    value = _normalize_enum(value, {'low', 'medium', 'med', 'high'}, {}, 'med')
    return 'med' if value == 'medium' else value

def normalize_texture(value: Optional[str]) -> str:
    return _normalize_enum(value, ALLOWED_TEXTURE, TEXTURE_MAP, 'other')

def normalize_change(value: Optional[str], label: Optional[str]=None) -> str:
    if label and normalize_label(label) == 'outro':
        return 'outro'
    return _normalize_enum(value, ALLOWED_CHANGE, CHANGE_MAP, 'continuation')

def normalize_fam_id(value: Optional[str]) -> str:
    if value is None:
        return 'fam_none'
    value = str(value).strip().lower()
    return value or 'fam_none'

def normalize_fam_role(value: Optional[str]) -> str:
    return _normalize_enum(value, ALLOWED_FAM_ROLE, FAM_ROLE_MAP, 'unique')

def normalize_variation(value: Optional[str]) -> str:
    return _normalize_enum(value, ALLOWED_VARIATION, VARIATION_MAP, 'same')

def normalize_role_name(value: Optional[str]) -> str:
    value = str(value or 'other').strip().lower()
    value = ROLE_MAP.get(value, value)
    if value in ROLE_ORDER:
        return value
    value = re.sub('[^a-z0-9_+-]+', '_', value).strip('_')
    return value or 'other'

def _role_sort_rank(role_name: str) -> int:
    base_role = ROLE_MAP.get(role_name, role_name)
    if base_role in ROLE_ORDER:
        return ROLE_ORDER.index(base_role)
    if base_role.startswith('drum'):
        return ROLE_ORDER.index('drums')
    program_match = re.match('^program_(\\d+)_', base_role)
    if program_match:
        program = int(program_match.group(1))
        if 32 <= program <= 39:
            return ROLE_ORDER.index('bass')
        if 16 <= program <= 23 or 40 <= program <= 51 or 88 <= program <= 95:
            return ROLE_ORDER.index('pad')
        if program in {52, 53, 54}:
            return ROLE_ORDER.index('vocal')
        if 0 <= program <= 15 or 24 <= program <= 31 or 56 <= program <= 87 or (104 <= program <= 119):
            return ROLE_ORDER.index('lead')
        if 120 <= program <= 127:
            return ROLE_ORDER.index('fx')
    return ROLE_ORDER.index('other')

def normalize_role_function(role: dict) -> str:
    """Map source or exact-MIDI role rows to the MusicLayout role vocabulary."""
    explicit_source = role.get('arrangement_function') or role.get('function')
    explicit = normalize_role_name(explicit_source) if explicit_source else ''
    if explicit in ROLE_ORDER:
        return explicit
    category_source = role.get('instrument_role') or role.get('role')
    category = normalize_role_name(category_source) if category_source else ''
    if category == 'vocal_like':
        return 'vocal'
    if category in ROLE_ORDER and category != 'other':
        return category
    name = normalize_role_name(role.get('name'))
    if name in ROLE_ORDER and name != 'other':
        return name
    if name == 'vocal_like':
        return 'vocal'
    if name.startswith('drum') or role.get('is_drum'):
        return 'drums'
    program = _program_number(role)
    if program is not None:
        if 32 <= program <= 39:
            return 'bass'
        if 16 <= program <= 23 or 48 <= program <= 51 or 88 <= program <= 95:
            return 'pad'
        if program in {52, 53, 54}:
            return 'vocal'
        if 56 <= program <= 87 or 104 <= program <= 119:
            return 'lead'
        if 0 <= program <= 15 or 24 <= program <= 31:
            return 'lead'
        if 40 <= program <= 47:
            return 'pad'
        if 120 <= program <= 127:
            return 'fx'
    return 'other'

def texture_role_names(roles: Iterable[dict]) -> set[str]:
    """Return coarse role names for texture inference from source rows."""
    names: set[str] = set()
    for role in roles:
        role_name = normalize_role_function(role)
        if role_name == 'vocal_like':
            role_name = 'vocal'
        names.add(role_name)
    return names

def round_span_int(start_sec: float, end_sec: float) -> str:
    start_rounded = int(round(float(start_sec)))
    end_rounded = int(round(float(end_sec)))
    if end_rounded <= start_rounded:
        end_rounded = start_rounded + 1
    return f'{start_rounded}-{end_rounded}'

def _beats_per_bar(time_signature: str) -> float:
    match = re.match('^\\s*(\\d+)\\s*/\\s*(\\d+)\\s*$', str(time_signature or '4/4'))
    if not match:
        return 4.0
    numerator = max(1, int(match.group(1)))
    denominator = max(1, int(match.group(2)))
    return numerator * (4.0 / denominator)

def _derive_segment_time_span(segment: dict, *, tempo: int=120, time_signature: str='4/4') -> Tuple[float, float]:
    start = segment.get('start_sec')
    end = segment.get('end_sec')
    if start is not None and end is not None:
        start_sec = float(start)
        end_sec = float(end)
        if end_sec > start_sec:
            return (start_sec, end_sec)
    bar_duration = 60.0 / max(1.0, float(tempo)) * _beats_per_bar(time_signature)
    start_sec = float(segment.get('start_bar', 0)) * bar_duration
    end_sec = float(segment.get('end_bar', segment.get('start_bar', 0) + 1)) * bar_duration
    if end_sec <= start_sec:
        end_sec = start_sec + bar_duration
    return (start_sec, end_sec)

def summarize_tempo(tempo_map: Sequence[dict]) -> int:
    bpms = [float(item['bpm']) for item in tempo_map if item.get('bpm') is not None]
    if not bpms:
        return 120
    return int(round(statistics.mean(bpms)))

def serialize_role(role: dict) -> str:
    """Serialize a categorized instrument without an arrangement-function field."""
    return ':'.join([instrument_category(role), normalize_register(role.get('register')), normalize_density(role.get('density')), normalize_energy(role.get('energy_level'))])

def instrument_category(role: dict) -> str:
    """Map a MIDI instrument to a compact timbre/source category."""
    explicit_source = role.get('instrument_category') or role.get('category')
    explicit = normalize_role_name(explicit_source) if explicit_source else ''
    if explicit in ALLOWED_INSTRUMENT_CATEGORIES:
        return explicit
    name = normalize_role_name(role.get('name'))
    if role.get('is_drum') or name.startswith('drum'):
        return 'drums'
    program = _program_number(role)
    if program is not None:
        return _program_to_instrument_category(program)
    program_name = normalize_role_name(role.get('program_name'))
    if not program_name:
        return 'other'
    if 'piano' in program_name:
        return 'electric_piano' if 'electric' in program_name else 'acoustic_piano'
    if 'guitar' in program_name:
        return 'acoustic_guitar' if 'acoustic' in program_name else 'electric_guitar'
    if 'bass' in program_name:
        return 'bass'
    if 'string' in program_name or 'violin' in program_name or 'cello' in program_name:
        return 'strings'
    if 'organ' in program_name:
        return 'organ'
    if 'sax' in program_name:
        return 'sax'
    if any((token in program_name for token in ('flute', 'clarinet', 'oboe', 'bassoon'))):
        return 'woodwind'
    if any((token in program_name for token in ('trumpet', 'trombone', 'brass', 'horn', 'tuba'))):
        return 'brass'
    if any((token in program_name for token in ('choir', 'voice', 'ooh', 'aah'))):
        return 'choir_voice'
    if 'pad' in program_name:
        return 'synth_pad'
    if 'lead' in program_name:
        return 'synth_lead'
    if 'fx' in program_name:
        return 'synth_fx'
    return 'other'

def _program_to_instrument_category(program: int) -> str:
    program = int(program)
    if program in {0, 1, 3}:
        return 'acoustic_piano'
    if program in {2, 4, 5}:
        return 'electric_piano'
    if program in {6, 7}:
        return 'plucked_keyboard'
    if 8 <= program <= 15:
        return 'mallet_bell'
    if 16 <= program <= 20:
        return 'organ'
    if 21 <= program <= 23:
        return 'accordion_harmonica'
    if program in {24, 25}:
        return 'acoustic_guitar'
    if 26 <= program <= 31:
        return 'electric_guitar'
    if 32 <= program <= 39:
        return 'bass'
    if program in {40, 41, 42, 43, 44, 45, 48, 49, 110}:
        return 'strings'
    if program in {46, 47, 55}:
        return 'orchestral'
    if program in {50, 51}:
        return 'synth_strings'
    if program in {52, 53, 54}:
        return 'choir_voice'
    if 56 <= program <= 63:
        return 'brass'
    if 64 <= program <= 67:
        return 'sax'
    if 68 <= program <= 79:
        return 'woodwind'
    if 80 <= program <= 87:
        return 'synth_lead'
    if 88 <= program <= 95:
        return 'synth_pad'
    if 96 <= program <= 103:
        return 'synth_fx'
    if 104 <= program <= 109 or program == 111:
        return 'world_plucked'
    if 112 <= program <= 118:
        return 'percussion'
    if program == 119:
        return 'reverse_cymbal'
    if 120 <= program <= 127:
        return 'sound_fx'
    return 'other'

def _program_number(role: dict) -> Optional[int]:
    program = role.get('program')
    if program is not None:
        try:
            return int(program)
        except (TypeError, ValueError):
            pass
    name = normalize_role_name(role.get('name'))
    match = re.match('^(?:program|drum_program)_(\\d+)', name)
    return int(match.group(1)) if match else None

def sort_roles(roles: Iterable[dict]) -> List[dict]:
    return sorted(roles, key=lambda role: (_role_sort_rank(normalize_role_name(role.get('name'))), normalize_register(role.get('register')), normalize_density(role.get('density')), normalize_energy(role.get('energy_level')), normalize_role_name(role.get('name'))))

def serialize_families(song_row: dict) -> List[str]:
    relations = song_row.get('relations', {})
    families = relations.get('families', [])
    if not families:
        return []
    lines = ['<families>']
    for family in sorted(families, key=lambda item: normalize_fam_id(item.get('family_id'))):
        family_id = normalize_fam_id(family.get('family_id'))
        members = ','.join((segment_id.replace('seg_', 's') for segment_id in family.get('segment_ids', []))) or 'none'
        count = int(family.get('count', len(family.get('segment_ids', []))))
        adj = 'false' if family.get('non_adjacent_repeat', False) else 'true'
        lines.append(f'<fam> id={family_id} members={members} count={count} adj={adj} </fam>')
    lines.append('</families>')
    return lines

def _family_counts(song_row: dict) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for family in song_row.get('relations', {}).get('families', []):
        family_id = normalize_fam_id(family.get('family_id'))
        counts[family_id] = int(family.get('count', len(family.get('segment_ids', []))))
    for segment in song_row.get('segments', []):
        family_id = normalize_fam_id(segment.get('family_id'))
        if family_id != 'fam_none' and family_id not in counts:
            counts[family_id] = sum((1 for item in song_row.get('segments', []) if normalize_fam_id(item.get('family_id')) == family_id))
    return counts

def _segment_role_signature(segment: dict) -> set[str]:
    names = {normalize_role_name(role.get('name')) for role in segment.get('roles', []) if normalize_role_name(role.get('name')) != 'other'}
    if names:
        return names
    structural = segment.get('structural_profile', {})
    active_roles = structural.get('active_roles', [])
    if not isinstance(active_roles, (list, tuple, set)):
        return set()
    return {normalize_role_name(role) for role in active_roles if normalize_role_name(role) != 'other'}

def _segment_numeric_profile(segment: dict) -> Tuple[float, float, float]:
    structural = segment.get('structural_profile', {})
    roles = segment.get('roles', [])
    energy = structural.get('signature_energy')
    if energy is None:
        role_energies = [float(role.get('energy_score', 0.0) or 0.0) for role in roles if role.get('energy_score') is not None]
        energy = statistics.mean(role_energies) if role_energies else 0.0
    density = structural.get('signature_density')
    if density is None:
        density = sum((float(role.get('note_count', 0) or 0) for role in roles))
    active_count = len(_segment_role_signature(segment))
    active_roles = structural.get('active_roles')
    if isinstance(active_roles, (list, tuple, set)):
        active_count = len(active_roles)
    elif active_roles is not None:
        try:
            active_count = float(active_roles)
        except (TypeError, ValueError):
            pass
    return (float(energy or 0.0), float(density or 0.0), float(active_count or 0.0))

def _segment_variation_distance(segment: dict, prototype: dict, family_variant_prior: str='') -> float:
    # §Methodology, MusicLayout Representation: compare a recurrence to its
    # family prototype. Role overlap measures structural change; normalized
    # energy/density/activity measure arrangement change; source relations are
    # only priors. The score becomes same/light_var/strong_var at serialization.
    seg_roles = _segment_role_signature(segment)
    proto_roles = _segment_role_signature(prototype)
    if seg_roles or proto_roles:
        union = seg_roles | proto_roles
        intersection = seg_roles & proto_roles
        role_distance = 1.0 - len(intersection) / max(1, len(union))
    else:
        role_distance = 0.0
    seg_energy, seg_density, seg_active = _segment_numeric_profile(segment)
    proto_energy, proto_density, proto_active = _segment_numeric_profile(prototype)
    energy_distance = min(1.0, abs(seg_energy - proto_energy) / max(1.0, abs(proto_energy), abs(seg_energy)))
    density_distance = min(1.0, abs(seg_density - proto_density) / max(8.0, abs(proto_density), abs(seg_density)))
    active_distance = min(1.0, abs(seg_active - proto_active) / max(1.0, proto_active, seg_active))
    score = 0.45 * role_distance + 0.2 * energy_distance + 0.2 * density_distance + 0.15 * active_distance
    seg_profile = segment.get('descriptive_profile', {})
    proto_profile = prototype.get('descriptive_profile', {})
    if normalize_energy(seg_profile.get('energy_band')) != normalize_energy(proto_profile.get('energy_band')):
        score += 0.08
    if normalize_density(seg_profile.get('density_band')) != normalize_density(proto_profile.get('density_band')):
        score += 0.08
    if normalize_texture(seg_profile.get('texture_profile')) != normalize_texture(proto_profile.get('texture_profile')):
        score += 0.05
    change = normalize_change(seg_profile.get('arrangement_change'), label=segment.get('label'))
    if change in {'lift', 'drop', 'contrast'}:
        score += 0.12
    elif change != normalize_change(proto_profile.get('arrangement_change'), label=prototype.get('label')):
        score += 0.04
    if not segment.get('repeat_neighbors'):
        score += 0.04
    prior = str(family_variant_prior or '').strip().lower()
    if prior == 'high':
        score += 0.12
    elif prior in {'medium', 'med'}:
        score += 0.06
    return score

def _family_variant_priors(song_row: dict) -> Dict[str, str]:
    priors: Dict[str, str] = {}
    for relation_key in ('section_relations', 'subsection_relations'):
        for relation in song_row.get('relations', {}).get(relation_key, []):
            family_id = normalize_fam_id(relation.get('family_id'))
            if family_id == 'fam_none':
                continue
            variant = str(relation.get('variant_degree') or '').strip().lower()
            if not variant:
                continue
            current = priors.get(family_id)
            if current == 'high' or (current == 'medium' and variant != 'high'):
                continue
            priors[family_id] = variant
    return priors

def _variation_from_distance(score: float) -> str:
    if score <= 0.15:
        return 'same'
    if score <= 0.4:
        return 'light_var'
    return 'strong_var'

def _segment_variation_map(song_row: dict, family_counts: Optional[dict]=None) -> Dict[str, str]:
    counts = family_counts or _family_counts(song_row)
    family_priors = _family_variant_priors(song_row)
    by_family: Dict[str, List[dict]] = {}
    for segment in song_row.get('segments', []):
        fam = normalize_fam_id(segment.get('family_id'))
        by_family.setdefault(fam, []).append(segment)
    variations: Dict[str, str] = {}
    for fam, segments in by_family.items():
        if fam == 'fam_none' or int(counts.get(fam, len(segments))) <= 1:
            for segment in segments:
                variations[segment.get('segment_id', '')] = 'unique'
            continue
        prototype = segments[0]
        for index, segment in enumerate(segments):
            segment_id = segment.get('segment_id', '')
            if index == 0:
                variations[segment_id] = 'same'
                continue
            score = _segment_variation_distance(segment, prototype, family_variant_prior=family_priors.get(fam, ''))
            variations[segment_id] = _variation_from_distance(score)
    return variations

def _segment_is_repeat(segment: dict, family_counts: Optional[dict]=None) -> bool:
    fam = normalize_fam_id(segment.get('family_id'))
    if family_counts and int(family_counts.get(fam, 0)) > 1:
        return True
    return normalize_fam_role(segment.get('family_role')) in {'primary_repeat', 'secondary_repeat', 'adjacent_variant'}

def serialize_segment(segment: dict, family_counts: Optional[dict]=None, *, tempo: int=120, time_signature: str='4/4', variation: Optional[str]=None) -> str:
    """Serialize musiclayout with per-instrument dynamics and no function field."""
    label = normalize_label(segment.get('label'))
    profile = segment.get('descriptive_profile', {})
    texture = normalize_texture(profile.get('texture_profile'))
    change = normalize_change(profile.get('arrangement_change'), label=label)
    fam = normalize_fam_id(segment.get('family_id'))
    fam_role = normalize_fam_role(segment.get('family_role'))
    seg_id = segment.get('segment_id', 'seg_0').replace('seg_', 's')
    start_sec, end_sec = _derive_segment_time_span(segment, tempo=tempo, time_signature=time_signature)
    repeat = 'true' if _segment_is_repeat(segment, family_counts) else 'false'
    if variation is None and segment.get('variation') is None:
        variation = 'same' if repeat == 'true' else 'unique'
    variation = normalize_variation(variation or segment.get('variation'))
    role_items = [serialize_role(role) for role in sort_roles(segment.get('roles', []))]
    roles = ' | '.join(dict.fromkeys(role_items)) or 'other:mid:sparse:low'
    return '\n'.join([f'<seg> id={seg_id} time={round_span_int(start_sec, end_sec)} label={label} texture={texture} change={change} fam={fam} fam_role={fam_role} variation={variation} repeat={repeat}', f'<roles> {roles} </roles>', '</seg>'])

def serialize_song(song_row: dict) -> str:
    """Serialize the MusicLayout derived from the source representation structure."""
    tempo = summarize_tempo(song_row.get('tempo_map', []))
    family_counts = _family_counts(song_row)
    variation_by_segment = _segment_variation_map(song_row, family_counts)
    lines = ['<layout>']
    lines.extend(serialize_families(song_row))
    lines.append('<segments>')
    for segment in song_row.get('segments', []):
        segment_id = segment.get('segment_id', '')
        lines.append(serialize_segment(segment, family_counts=family_counts, tempo=tempo, time_signature=song_row.get('time_signature', '4/4'), variation=variation_by_segment.get(segment_id)))
    lines.extend(['</segments>', '</layout>'])
    return '\n'.join(lines)

def parse_layout_text(text: str) -> dict:
    match = LAYOUT_BLOCK_RE.search(text)
    if not match:
        raise ValueError('Invalid MusicLayout block.')
    parsed = {'families': [], 'segments': []}
    families_text = match.group('families') or ''
    for family_match in FAMILY_RE.finditer(families_text):
        members = family_match.group('members')
        parsed['families'].append({'family_id': family_match.group('id'), 'members': [] if members == 'none' else [member.replace('s', 'seg_', 1) for member in members.split(',')], 'count': int(family_match.group('count')), 'adjacent': family_match.group('adj') == 'true'})
    for seg_match in SEGMENT_RE.finditer(match.group('segments')):
        start_text, end_text = seg_match.group('time').split('-', 1)
        role_specs = []
        for role_chunk in seg_match.group('roles').strip().split('|'):
            parts = [part.strip() for part in role_chunk.strip().split(':')]
            if len(parts) != 4:
                raise ValueError(f'Invalid MusicLayout role tuple: {role_chunk!r}')
            name, register, density, energy = parts
            role_specs.append({'name': name, 'register': register, 'density': density, 'energy_level': energy})
        parsed['segments'].append({'segment_id': seg_match.group('id').replace('s', 'seg_', 1), 'time': seg_match.group('time'), 'start_sec': float(start_text), 'end_sec': float(end_text), 'label': seg_match.group('label'), 'texture': seg_match.group('texture'), 'change': seg_match.group('change'), 'family_id': seg_match.group('fam'), 'family_role': seg_match.group('fam_role'), 'variation': seg_match.group('variation'), 'repeat': seg_match.group('repeat') == 'true', 'roles': role_specs})
    return parsed

def _validate_layout_structure(text: str, *, require_instrument_categories: bool=False, require_integer_time: bool=False, omit_segment_dynamics: bool=False, omit_role_function: bool=False) -> ValidationResult:
    errors: List[str] = []
    stripped = (text or '').strip()
    for forbidden in ('bars=', '<role>', '</role>'):
        if forbidden in stripped:
            errors.append(f'Forbidden non-MusicLayout field or tag found: {forbidden}')
    if omit_segment_dynamics:
        for forbidden in (' energy=', ' density='):
            if forbidden in stripped:
                errors.append(f'Forbidden MusicLayout segment field found: {forbidden.strip()}')
    if re.search('<\\|audio_code_\\d+\\|>', stripped):
        errors.append('Forbidden audio-code token found in MusicLayout.')
    match = LAYOUT_BLOCK_RE.search(stripped)
    if not match:
        return ValidationResult(False, tuple(errors + ['Missing valid <layout>/<segments> wrapper.']))
    families: Dict[str, set[str]] = {}
    families_text = match.group('families') or ''
    family_spans: List[Tuple[int, int]] = []
    for family_match in FAMILY_RE.finditer(families_text):
        family_spans.append(family_match.span())
        family_id = family_match.group('id')
        if not re.match('^fam_\\w+$', family_id):
            errors.append(f'Invalid family id: {family_id}')
        members = family_match.group('members')
        member_set = set() if members == 'none' else set(members.split(','))
        if len(member_set) != int(family_match.group('count')):
            errors.append(f'Family {family_id} count does not match members.')
        families[family_id] = member_set
    families_residue = _remove_spans(families_text, family_spans).strip()
    if families_residue:
        errors.append('Unparseable content inside <families> block.')
    segments_text = match.group('segments')
    segment_re = SEGMENT_RE if omit_segment_dynamics else SEGMENT_WITH_DYNAMICS_RE
    segment_matches = list(segment_re.finditer(segments_text))
    if not segment_matches:
        errors.append('No valid MusicLayout segments found.')
    ids: set[str] = set()
    starts: List[float] = []
    for seg_match in segment_matches:
        segment_id = seg_match.group('id')
        if segment_id in ids:
            errors.append(f'Duplicate segment id: {segment_id}')
        ids.add(segment_id)
        time_pattern = '^\\d+-\\d+$' if require_integer_time else '^\\d+\\.\\d-\\d+\\.\\d$'
        if not re.match(time_pattern, seg_match.group('time')):
            time_style = 'integer seconds' if require_integer_time else 'one decimal place'
            errors.append(f'Time span must use {time_style}: {segment_id}')
        start_text, end_text = seg_match.group('time').split('-', 1)
        start = float(start_text)
        end = float(end_text)
        if start < 0 or end <= start:
            errors.append(f"Invalid time span for {segment_id}: {seg_match.group('time')}")
        starts.append(start)
        if normalize_label(seg_match.group('label')) != seg_match.group('label'):
            errors.append(f"Invalid segment label: {seg_match.group('label')}")
        if not omit_segment_dynamics:
            if normalize_energy(seg_match.group('energy')) != seg_match.group('energy'):
                errors.append(f"Invalid energy for {segment_id}: {seg_match.group('energy')}")
            if normalize_density(seg_match.group('density')) != seg_match.group('density'):
                errors.append(f"Invalid density for {segment_id}: {seg_match.group('density')}")
        if normalize_texture(seg_match.group('texture')) != seg_match.group('texture'):
            errors.append(f"Invalid texture for {segment_id}: {seg_match.group('texture')}")
        if normalize_change(seg_match.group('change'), label=seg_match.group('label')) != seg_match.group('change'):
            errors.append(f"Invalid change for {segment_id}: {seg_match.group('change')}")
        if normalize_fam_role(seg_match.group('fam_role')) != seg_match.group('fam_role'):
            errors.append(f"Invalid family role for {segment_id}: {seg_match.group('fam_role')}")
        if normalize_variation(seg_match.group('variation')) != seg_match.group('variation'):
            errors.append(f"Invalid variation for {segment_id}: {seg_match.group('variation')}")
        fam_id = seg_match.group('fam')
        if fam_id != 'fam_none' and fam_id not in families:
            errors.append(f'Unknown family reference: {segment_id}->{fam_id}')
        roles_text = seg_match.group('roles').strip()
        if not roles_text:
            errors.append(f'Empty MusicLayout roles block: {segment_id}')
        for role_chunk in [chunk.strip() for chunk in roles_text.split('|') if chunk.strip()]:
            parts = role_chunk.split(':')
            expected_fields = 4 if omit_role_function else 5
            if len(parts) != expected_fields:
                errors.append(f'Invalid role tuple in {segment_id}: expected {expected_fields} fields, got {role_chunk}')
                continue
            if omit_role_function:
                name, register, density, energy = parts
                function = None
            else:
                name, function, register, density, energy = parts
            if normalize_role_name(name) != name:
                errors.append(f'Invalid role instrument in {segment_id}: {name}')
            if name.startswith('program_') or name.startswith('drum_program_'):
                errors.append(f'Internal MIDI program slug leaked into MusicLayout role in {segment_id}: {name}')
            if require_instrument_categories and name not in ALLOWED_INSTRUMENT_CATEGORIES:
                errors.append(f'Invalid MusicLayout instrument category in {segment_id}: {name}')
            if function is not None and function not in ROLE_ORDER:
                errors.append(f'Invalid role function in {segment_id}: {function}')
            if normalize_register(register) != register:
                errors.append(f'Invalid role register in {segment_id}: {register}')
            if normalize_density(density) != density:
                errors.append(f'Invalid role density in {segment_id}: {density}')
            if normalize_energy(energy) != energy:
                errors.append(f'Invalid role energy in {segment_id}: {energy}')
    segments_residue = _remove_spans(segments_text, [match.span() for match in segment_matches]).strip()
    if segments_residue:
        errors.append('Unparseable content inside <segments> block.')
    if starts != sorted(starts):
        errors.append('Segment time starts are not nondecreasing.')
    for family_id, members in families.items():
        missing = members - ids
        if missing:
            errors.append(f'Family {family_id} references missing segments: {sorted(missing)}')
    return ValidationResult(not errors, tuple(errors))

def validate_layout_text(text: str) -> ValidationResult:
    return _validate_layout_structure(text, require_instrument_categories=True, require_integer_time=True, omit_segment_dynamics=True, omit_role_function=True)

def _remove_spans(text: str, spans: Sequence[Tuple[int, int]]) -> str:
    if not spans:
        return text
    chunks = []
    cursor = 0
    for start, end in sorted(spans):
        chunks.append(text[cursor:start])
        cursor = end
    chunks.append(text[cursor:])
    return ''.join(chunks)
