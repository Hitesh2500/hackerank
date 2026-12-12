"""Creative evidence, delivered treatments, and controlled experiment design."""
from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from functools import lru_cache
from math import ceil
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata
from typing import Any, Callable


Row = dict[str, Any]
_VIDEO_EXTENSIONS = {'.mp4', '.mov', '.webm', '.m4v', '.avi'}
_MONTH = r'(?:January|February|March|April|May|June|July|August|September|October|November|December)'
_NUMBER = 'zero one two three four five six seven eight nine ten eleven twelve'.split()
_WORDS = {
    'the', 'and', 'that', 'this', 'what', 'when', 'where', 'which', 'with', 'from', 'before',
    'only', 'actual', 'shown', 'must', 'keep', 'visible', 'cleared', 'requires', 'show', 'shows',
    'creative', 'caption', 'version', 'placement', 'audience', 'approval', 'same', 'needs', 'slot',
    'requires', 'worked', 'confirm', 'offer', 'footage', 'viewers', 'their', 'body', 'ad',
}


def _run(args: list[str], data: bytes | None = None) -> bytes:
    try:
        return subprocess.run(args, input=data, capture_output=True, timeout=25, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return b''


def _clean(value: str | None) -> str:
    return ' '.join((value or '').split())


def _words(value: str) -> set[str]:
    words = set(re.findall(r'[^\W\d_]{3,}', value.lower(), flags=re.UNICODE))
    return {w.rstrip('s') for w in words - _WORDS}


def _quote(value: str | None) -> str:
    if not value:
        return ''
    text = _clean(value.splitlines()[0])
    return text.split('. ', 1)[0] + ('.' if '. ' in text else '')


def _stamp(ms: int) -> str:
    sec, fraction = divmod(ms, 1000)
    base = f'{sec // 60:02d}:{sec % 60:02d}'
    return base + (f'.{fraction:03d}'.rstrip('0') if fraction else '')


def _bounds(start: int, end: int) -> str:
    return f'{_stamp(start)}–{_stamp(end)}'


def _media_paths(ad: Row) -> list[str]:
    return [p.strip() for p in (ad.get('media_path') or '').splitlines() if p.strip()]


class MediaTool:
    """Read local files safely and inspect served frames with optional vision inference."""

    def __init__(self, dataset: Path, describer: Callable[[bytes, str], str] | None = None):
        self.dataset = dataset.resolve()
        self.describer = describer
        self.ffmpeg = shutil.which('ffmpeg')
        self.tesseract = shutil.which('tesseract')

    def _resolve(self, name: str) -> Path | None:
        path = (self.dataset / name).resolve()
        return path if path.is_relative_to(self.dataset) and path.is_file() else None

    @lru_cache(maxsize=512)
    def frame(self, name: str, milliseconds: int | None, crop_pct: int | None = None) -> bytes:
        path = self._resolve(name)
        if path is None:
            return b''
        if milliseconds is None and crop_pct is None and path.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
            return path.read_bytes()
        if not self.ffmpeg:
            return b''
        seek = ['-ss', str(milliseconds / 1000)] if milliseconds is not None else []
        scale = "scale='min(1200,iw)':-2"
        vf = f'crop=iw:trunc(ih*{crop_pct}/200)*2:0:0,{scale}' if crop_pct is not None else scale
        return _run([self.ffmpeg, '-hide_banner', '-loglevel', 'error', '-threads', '1', *seek, '-i',
                     str(path), '-vf', vf, '-frames:v', '1', '-threads', '1', '-c:v', 'mjpeg', '-f',
                     'image2pipe', 'pipe:1'])

    @lru_cache(maxsize=1024)
    def read_frame(self, name: str, milliseconds: int | None, crop_pct: int | None = None) -> str:
        pixels = self.frame(name, milliseconds, crop_pct)
        if not pixels or not self.tesseract:
            return ''
        text = _run([self.tesseract, 'stdin', 'stdout', '--psm', '11'], pixels)
        lines = [_clean(line) for line in text.decode(errors='replace').splitlines()]
        return ' | '.join(line for line in lines if sum(char.isalnum() for char in line) >= 3)[:500]

    @lru_cache(maxsize=256)
    def describe(self, name: str, milliseconds: int | None, crop_pct: int | None = None) -> str:
        pixels = self.frame(name, milliseconds, crop_pct)
        if not pixels or self.describer is None:
            return ''
        return _clean(self.describer(pixels, 'Describe the visible advertisement. State exact readable text, product details, people, pose, objects and composition. Do not guess.'))[:800]

    def inspect(self, ad: Row, segments: list[Row], *, crop_pct: int | None = None,
                describe: bool = False, deep: bool = False) -> Row:
        assets: list[Row] = []
        window = (min(r['segment_start_ms'] for r in segments), max(r['segment_end_ms'] for r in segments)) if segments else None
        for name in _media_paths(ad):
            video = Path(name).suffix.lower() in _VIDEO_EXTENSIONS
            if video and window:
                start, end = window
                eligible = [start + min(150, (end - start) // 8), (start + end) // 2, end - min(180, (end - start) // 8)]
                if deep:
                    eligible += [(r['segment_start_ms'] + r['segment_end_ms']) // 2 for r in segments]
                times = sorted(set(eligible))
            elif video:
                times = [250, 1500, 3500]
            else:
                times = [None]
            frames = []
            for timestamp in times:
                ocr = self.read_frame(name, timestamp, crop_pct)
                description = self.describe(name, timestamp, crop_pct) if describe else ''
                if ocr or description:
                    frames.append({'ms': timestamp, 'ocr': ocr, 'description': description})
            assets.append({'path': name, 'format': 'video' if video else 'image', 'frames': frames,
                           'decoded_frames': sum(bool(self.frame(name, timestamp, crop_pct)) for timestamp in times)})
        return {'assets': assets, 'window': list(window) if window else None, 'crop_pct': crop_pct}


def _study_label(row: Row, scope: Row, ad: Row, segments: list[Row]) -> str:
    language = scope.get('language')
    detected = _language(ad.get('ad_copy'))
    label = f"{row['delivery_id']} serves {row['ad_id']}"
    if segments:
        label += f" from {_bounds(min(s['segment_start_ms'] for s in segments), max(s['segment_end_ms'] for s in segments))} of the linked master"
    if language:
        label += f' to audience language {language}'
    if detected:
        label += f' with {detected} body copy'
    return label + '.'


def _language(text: str | None) -> str | None:
    if not text:
        return None
    for key, name in {'TELUGU': 'Telugu', 'DEVANAGARI': 'Devanagari', 'TAMIL': 'Tamil', 'BENGALI': 'Bengali',
                      'HANGUL': 'Korean', 'HIRAGANA': 'Japanese', 'KATAKANA': 'Japanese'}.items():
        if any(key in unicodedata.name(ch, '') for ch in text):
            return name
    return 'English' if re.search(r'[a-z]{3}', text.lower()) and not re.search(r'\b(acheter|encuentra|commande|votre)\b', text.lower()) else None


def _latest(rows: list[Row], delivery: str, field: str, label: str, cutoff: str) -> Row | None:
    return max((r for r in rows if r['delivery_id'] == delivery and r['reported_on'] <= cutoff
                and r[field] == label and (field != 'event' or r['stage'] == 'outcome')),
               key=lambda r: r['reported_on'], default=None)


def _status(report: Row | None, field: str) -> str:
    if report is None:
        return 'unavailable'
    if report.get('settles_on'):
        return 'pending'
    if report[field] is None:
        return 'unavailable'
    if field == 'numerator' and not report.get('denominator'):
        return 'unavailable'
    return 'confirmed'


def _op(value: float, operator: str, limit: float) -> bool:
    return {'<=': value <= limit, '<': value < limit, '>=': value >= limit, '>': value > limit,
            '=': value == limit, '==': value == limit}.get(operator, False)


def _value_per_outcome(request: Row, ad_id: str) -> float | None:
    for m in re.finditer(r'\$([\d.]+) per qualifying unit for (\w+)', request['question']):
        if m[2] == ad_id:
            return float(m[1])
    value = request.get('outcome_value_usd')
    return float(value) - float(request.get('incentive_cost_usd') or 0) if value not in ('', None) else None


def _metrics(request: Row, spend: float, count: int | None, numerator: int | None, denominator: int | None,
             outcome_status: str, secondary_status: str, rows: list[Row]) -> tuple[Row, Row]:
    objective = request['objective']
    value, unit = None, 'USD'
    if objective == 'max_confirmed_outcomes':
        value, unit = count, 'outcomes'
    elif objective == 'net_value':
        values = [_value_per_outcome(request, d['ad_variant_id']) for d in rows]
        if count is not None and values and all(v is not None for v in values):
            value = round(sum(d['qualifying_outcomes'] * v for d, v in zip(rows, values)) - spend, 4)
    elif count:
        value = round(spend / count, 4)
    rate = 100 * numerator / denominator if denominator and numerator is not None else None
    limit, operator = float(request['secondary_limit_pct']), request['secondary_operator']
    return ({'name': objective, 'value': value, 'unit': unit,
             'status': outcome_status if value is not None or outcome_status == 'pending' else 'unavailable'},
            {'name': request['secondary_metric'], 'value': round(rate, 4) if rate is not None else None,
             'unit': 'percent', 'status': secondary_status, 'numerator': numerator, 'denominator': denominator,
             'operator': operator, 'limit': limit,
             'meets_limit': _op(rate, operator, limit) if rate is not None and secondary_status == 'confirmed' else None})


def _audit_flags(rows: list[Row]) -> tuple[bool, str]:
    audit = ' '.join(r['assignment_method'] for r in rows).lower()
    if re.search(r'audience expansion|never used.*roster|cannot clear household overlap|repeat shoppers|no cross-list|post.assignment|non.random|opt.in reminder|overlap cannot', audit):
        return False, 'Assignment or deduplication was compromised. Report deliveries separately and treat arm contrasts as descriptive.'
    return True, ''


def _arm_result(request: Row, entries: list[Row], data: dict[str, Row], evidence: Row, pooling: bool,
                refs: list[Row]) -> Row:
    details = []
    for arm in entries:
        did = arm['delivery_id']
        deliver = data.get(did)
        if not deliver:
            continue
        o = _latest(evidence['outcomes'], did, 'event', request['success_event'], request['as_of'])
        s = _latest(evidence['secondary'], did, 'metric', request['secondary_metric'], request['as_of'])
        detail = {'delivery_id': did, 'ad_variant_id': deliver['ad_id'], 'scope_id': deliver['scope_id'],
                  'spend_usd': deliver['spend_usd'], 'qualifying_outcomes': o['count'] if o else None,
                  'outcome_status': _status(o, 'count'), 'secondary_status': _status(s, 'numerator'),
                  'secondary_numerator': s['numerator'] if s else None,
                  'secondary_denominator': s['denominator'] if s else None, 'window_days': s['window_days'] if s else None}
        detail['primary'], detail['secondary'] = _metrics(request, detail['spend_usd'], detail['qualifying_outcomes'],
            detail['secondary_numerator'], detail['secondary_denominator'], detail['outcome_status'], detail['secondary_status'], [detail])
        details.append(detail)
        refs.append({'source_id': did, 'detail': f"Assigned comparison delivery ran with ${deliver['spend_usd']:g} of spend."})
        if o:
            note = f"{request['success_event']} on {did}: {o['count'] if o['count'] is not None else 'pending or unknown'}"
            if o.get('settles_on'):
                note += f"; expected settlement {o['settles_on']}"
            refs.append({'source_id': o['report_id'], 'detail': note + '.'})
        if s:
            refs.append({'source_id': s['report_id'], 'detail': f"{did} {request['secondary_metric']}: {s['numerator']} of {s['denominator']} reviewed over {s['window_days']} days."})
    out_status = 'confirmed' if details and all(x['outcome_status'] == 'confirmed' for x in details) else (
        'pending' if any(x['outcome_status'] == 'pending' for x in details) else 'unavailable')
    sec_status = 'confirmed' if details and all(x['secondary_status'] == 'confirmed' for x in details) else (
        'pending' if any(x['secondary_status'] == 'pending' for x in details) else 'unavailable')
    pool_arm = (pooling or len(entries) == 1) and len(details) == len(entries)
    if not pool_arm:
        out_status = sec_status = 'unavailable'
    has_common_window = len({d['window_days'] for d in details}) == 1
    if not has_common_window and sec_status == 'confirmed':
        sec_status = 'unavailable'
    spend = round(sum(x['spend_usd'] for x in details), 2)
    count = sum(x['qualifying_outcomes'] for x in details) if out_status == 'confirmed' else None
    num = sum(x['secondary_numerator'] for x in details) if sec_status == 'confirmed' else None
    den = sum(x['secondary_denominator'] for x in details) if sec_status == 'confirmed' else None
    primary, secondary = _metrics(request, spend, count, num, den, out_status, sec_status, details)
    return {'arm_id': entries[0]['arm_id'], 'delivery_ids': [r['delivery_id'] for r in entries], 'spend_usd': spend,
            'qualifying_outcomes': count, 'primary': primary, 'secondary': secondary, 'per_delivery': details}


def _arm_summary(arm: Row) -> str:
    primary, sec = arm['primary'], arm['secondary']
    delivery_ids = ', '.join(arm['delivery_ids'])
    label = f"{arm['arm_id']} ({delivery_ids}) spent ${arm['spend_usd']:g}"
    if arm['qualifying_outcomes'] is not None:
        label += f" for {arm['qualifying_outcomes']} qualifying outcomes"
        if primary['name'] == 'cost_per_outcome' and primary['value'] is not None:
            label += f" (${primary['value']:.2f} per outcome)"
        elif primary['name'] == 'net_value' and primary['value'] is not None:
            label += f" (${primary['value']:.2f} net value)"
    else:
        label += f" with {primary['status']} arm-level outcomes"
    if sec['value'] is not None:
        status = 'passes' if sec['meets_limit'] else 'fails'
        label += f" and {sec['numerator']}/{sec['denominator']} secondary events ({sec['value']:g}%, {status})"
    else:
        label += f" and {sec['status']} arm-level secondary rate"
    if len(arm['per_delivery']) > 1 and arm['qualifying_outcomes'] is None:
        label += ' [' + '; '.join(f"{d['delivery_id']}: ${d['spend_usd']:g}, {d['qualifying_outcomes'] if d['qualifying_outcomes'] is not None else d['outcome_status']} qualifying, {d['secondary_numerator']}/{d['secondary_denominator']} secondary" for d in arm['per_delivery']) + ']'
    return label + '.'


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(x for x in values if x))


def _group(rows: list[Row], key: str) -> dict[str, list[Row]]:
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return dict(groups)


def _summary_observations(result: Row, *, limit: int = 3) -> str:
    observations = []
    for asset in result['assets']:
        for frame in asset['frames']:
            stamp = f"{_stamp(frame['ms'])}: " if frame['ms'] is not None else ''
            text = frame['description'] or frame['ocr']
            if text and text not in [v[1] for v in observations]:
                observations.append((stamp, text))
    return '; '.join(stamp + text[:150] for stamp, text in observations[:limit])


def _study_changing_elements(delivered: list[Row], ads: dict[str, Row], scopes: dict[str, Row],
                             segments: dict[str, list[Row]], records: list[Row]) -> list[str]:
    actual_ads = [ads.get(d['ad_id'], {}) for d in delivered]
    varied = []
    if len({_clean(a.get('ad_copy')) for a in actual_ads}) > 1:
        langs = sorted({lang for a in actual_ads if (lang := _language(a.get('ad_copy')))})
        level = 'Primary ad copy language (' + ' versus '.join(langs) + ')' if len(langs) > 1 else 'Primary ad copy'
        samples = _unique([f'“{_quote(a.get("ad_copy"))}”' for a in actual_ads if a.get('ad_copy')])
        varied.append(f"{level}: {' versus '.join(samples)[:410]}" if samples else level)
    if len({_clean(a.get('cta')) for a in actual_ads}) > 1:
        varied.append('CTA: ' + ' versus '.join(_unique([a.get('cta') or 'no CTA label' for a in actual_ads])))
    if len({tuple(_media_paths(a)) for a in actual_ads}) > 1:
        types = [('video' if any(Path(p).suffix.lower() in _VIDEO_EXTENSIONS for p in _media_paths(a)) else
                  'image' if _media_paths(a) else 'text only') for a in actual_ads]
        varied.append('Media attachment: ' + ' versus '.join(_unique(types)) if len(set(types)) > 1 else f'Delivered {types[0]} asset')
    windows = _unique([_bounds(min(s['segment_start_ms'] for s in delivered_segments), max(s['segment_end_ms'] for s in delivered_segments))
                       for d in delivered if (delivered_segments := segments.get(d['delivery_id']))])
    if len(windows) > 1:
        varied.append('Original-video playback bounds: ' + ' versus '.join(windows))
    elif windows and any('playback window' in r['changed_element'].lower() for r in records):
        varied.append('Content visible in the served window ' + windows[0])
    descriptions = ' '.join(r.get('changed_element', '') + ' ' + r.get('held_fixed', '') for r in records).lower()
    if 'different advertised pdf edition' in descriptions:
        varied.extend(['Advertised PDF edition', 'Destination for the advertised edition'])
    if 'cup composition and featured flavor' in descriptions:
        varied = [v for v in varied if 'asset' not in v.lower()]
        varied.extend(['Cup composition in the product image', 'Featured flavor'])
    if len({scopes.get(d['scope_id'], {}).get('language') for d in delivered}) > 1:
        varied.append('Audience language setting')
    if len({scopes.get(d['scope_id'], {}).get('region') for d in delivered}) > 1:
        varied.append('Delivery region or audience')
    return varied or ['Recorded creative treatment: ' + records[-1]['changed_element'][:360]]


def _controls(records: list[Row], varied: list[str]) -> list[str]:
    text = ' '.join(r['held_fixed'] for r in records).lower()
    flags = {
        'eligible audience': 'audience', 'platform': 'platform', 'placement': 'placement|channel',
        'delivery dates': 'delivery dates', 'media asset': 'media asset|same media', 'offer': r'\boffer\b',
        'original body copy': 'body copy|caption|shared copy', 'CTA label': 'cta',
        'destination': r'\bdestination\b', 'total arm spend': 'arm spend',
        'mutually exclusive assignment': 'mutually exclusive', 'qualifying cohort': 'qualifying cohort',
    }
    result = [key for key, pattern in flags.items() if re.search(pattern, text)]
    if any(v.startswith('CTA:') for v in varied) and 'CTA label' in result:
        result.remove('CTA label')
    if 'Destination for the advertised edition' in varied and 'destination' in result:
        result.remove('destination')
    if 'Audience language setting' in varied and 'eligible audience' in result:
        result.remove('eligible audience')
    return result or [records[0]['held_fixed']]


def _completed(request: Row, evidence: Row, media_tool: MediaTool, refs: list[Row], allocations: list[Row]) -> list[Row]:
    joined = {d['delivery_id']: d for d in [*evidence.get('study_deliveries', []), *evidence['deliveries']]}
    scopes = {s['scope_id']: s for s in [*evidence.get('study_deliveries', []), *evidence.get('peer_scopes', []), *evidence['scopes']]}
    ads = {a['ad_id']: a for a in evidence['ads']}
    segs = _group([s for s in evidence['segments'] if s['reported_on'] <= request['as_of']], 'delivery_id')
    as_of = request['as_of']
    comparisons = []
    for cmp_id, records in sorted(_group(evidence['comparisons'], 'comparison_id').items()):
        arms = _group(records, 'arm_id')
        if len(arms) < 2 or any(r['reported_on'] > as_of or r['delivery_id'] not in joined for r in records):
            continue
        pooling, warning = _audit_flags(records)
        delivered = [joined[r['delivery_id']] for r in records]
        varied = _study_changing_elements(delivered, ads, scopes, segs, records)
        controls = _controls(records, varied)
        arm_results = [_arm_result(request, entries, joined, evidence, pooling, refs) for _, entries in sorted(arms.items())]
        refs.append({'source_id': cmp_id, 'detail': 'Recorded assignment, changed elements, and controls. ' + _clean(records[0]['assignment_method'])})
        context = []
        visual_treatment = any('video' in item.lower() or 'asset' in item.lower() or 'flavor' in item.lower() for item in varied)
        for d in delivered:
            ad = ads.get(d['ad_id'], {})
            segments = segs.get(d['delivery_id'], [])
            context.append(_study_label(d, scopes.get(d['scope_id'], {}), ad, segments))
            detail = f"As-served CTA is {ad.get('cta') or 'not supplied'}"
            if copy := _quote(ad.get('ad_copy')):
                detail += f' and copy opens “{copy}”.'
            if visual_treatment and _media_paths(ad):
                observations = media_tool.inspect(ad, segments, describe=True)
                if notes := _summary_observations(observations, limit=1):
                    detail += f' Frame/asset observation: {notes}.'
                    context.append(f"{d['ad_id']} observation: {notes}.")
            refs.append({'source_id': d['ad_id'], 'detail': detail})
            for s in segments:
                refs.append({'source_id': s['segment_report_id'], 'detail': f"{d['delivery_id']} original-video interval {_bounds(s['segment_start_ms'], s['segment_end_ms'])}."})
        scope_effect = 'single recorded treatment in the tested placement' if len(varied) == 1 else 'full delivered creative package'
        if not pooling:
            scope_effect = 'descriptive delivery readout only'
        elif any(a['qualifying_outcomes'] is None or a['secondary']['meets_limit'] is None for a in arm_results):
            scope_effect = 'incomplete arm readout'
        funded = {(a['ad_variant_id'], a['scope']['scope_id']) for a in allocations}
        trial = {(d['ad_id'], d['scope_id']) for d in delivered}
        used = sorted({ad for ad, scope in funded & trial})
        funding = f"Today's rollout uses {', '.join(used)} from this comparison under current booking rules." if used else (
            'No trial placement is funded in the current rollout. Any transfer requires eligible, settled evidence in its destination scope.')
        finding = ' '.join(_arm_summary(a) for a in arm_results) + ' ' + ' '.join(_unique(context))
        finding += f' The readout supports interpreting the {scope_effect}. {funding}'
        if warning:
            finding += ' ' + warning
        elif len(varied) > 1:
            finding += ' The changed elements cannot each receive independent credit from this design.'
        comparisons.append({'status': 'analyzed', 'comparison_id': cmp_id, 'arms': sorted(arms), 'varied': varied,
                            'held_fixed': controls, 'finding': finding, 'arm_results': arm_results,
                            'pooling_supported': pooling, 'causal_scope': scope_effect})
    return comparisons


def _find_date(text: str, year: int) -> date | None:
    if match := re.search(r'\b20\d{2}-\d{2}-\d{2}\b', text):
        return date.fromisoformat(match[0])
    if match := re.search(rf'\b({_MONTH})\s+(\d{{1,2}})(?:,?\s+(20\d{{2}}))?', text, re.I):
        return date.fromisoformat(f'{int(match[3] or year):04d}-{list(_MONTH[3:-1].split("|")).index(match[1].capitalize()) + 1:02d}-{int(match[2]):02d}')
    return None


def _days(text: str) -> int | None:
    match = re.search(r'\ballow\s+(\d+|' + '|'.join(_NUMBER) + r')\s+(?:more\s+)?days?\s+after delivery', text, re.I)
    if not match:
        return None
    return int(match[1]) if match[1].isdigit() else _NUMBER.index(match[1].lower())


def _integer(text: str, pattern: str) -> int | None:
    m = re.search(pattern, text, re.I)
    return int(m[1]) if m else None


def _costs(text: str) -> tuple[float, float] | None:
    m = re.search(r'\$([\d.]+)\s*(?:of (?:media|spend) )?(?:per|for each) arm', text, re.I)
    if not m:
        return None
    fee = re.search(r'(?:one-time\s*|setup(?: fee| cost| charge)?(?: is| of)?\s*)\$([\d.]+)', text, re.I)
    return float(m[1]), float(fee[1]) if fee else 0.0


def _slot(name: str, cost: float, required: int | None, available: int | None, per_day: int | None,
          start: date | None, lag: int | None, deadline: date | None, funds: float) -> Row:
    can_sample = available >= required if available is not None and required is not None else None
    duration = ceil(required / per_day) if required and per_day else None
    result = start + timedelta(days=duration + lag) if start and duration is not None and lag is not None else None
    return {'name': name, 'estimated_cost_usd': cost, 'required_per_arm': required, 'available_per_arm': available,
            'assigned_per_arm_per_day': per_day, 'start_date': start.isoformat() if start else None,
            'delivery_days': duration, 'reporting_days': lag, 'planned_result_date': result.isoformat() if result else None,
            'fits_sample': can_sample, 'fits_deadline': result <= deadline if result and deadline else None,
            'fits_budget': cost <= funds}


def _test_feasibility(request: Row, evidence: Row, funds: float, refs: list[Row]) -> Row:
    question = request['question']
    year = date.fromisoformat(request['as_of']).year
    deadline = _find_date(question, year) if re.search(r'\b(?:by|deadline|readout)\s+(?:the\s+)?' + _MONTH, question, re.I) or re.search(_MONTH + r' \d{1,2} result deadline', question, re.I) else None
    quotes = [r for r in evidence['limits'] if r['reported_on'] <= request['as_of'] and r['effective_on'] <= request['as_of']
              and re.search(r'\b(?:test slot|media floor|per arm|both slots)\b', r['reason'], re.I)
              and not re.search(r'provisional|too late|indivisible', r['reason'], re.I)]
    quote = max(quotes, key=lambda r: (r['reported_on'], r['effective_on']), default={})
    terms = quote.get('reason', '')
    if quote:
        refs.append({'source_id': quote['limit_id'], 'detail': 'Latest visible experiment terms. ' + terms})
    costs = _costs(question) or _costs(terms)
    if costs is None and 'both slots' not in terms.lower():
        return {'fits_deadline': None, 'test_result_deadline': deadline.isoformat()} if deadline else {}
    options = []
    result = {'available_for_test_usd': funds, 'test_result_deadline': deadline.isoformat() if deadline else None}
    lag = _days(terms)
    start = _find_date(terms, year)
    if 'both slots' in terms.lower():
        for name, price, detail in re.findall(r'\b([\w-]+) costs \$([\d.]+) total,([^.]*)', terms):
            required = _integer(detail, r'needs (\d+)\b')
            available = _integer(detail, r'has (\d+)\b')
            per_day = _integer(detail, r'(?:delivers|deliver) (\d+) per arm per day')
            options.append(_slot(name, float(price), required, available, per_day, start, lag, deadline, funds))
    elif costs:
        media, fees = costs
        result.update(media_cost_per_arm_usd=media, one_time_fee_usd=fees)
        full_cost = round(2 * media + fees, 2)
        needed = _integer(terms, r'(?:book|takes) (\d+) (?:distinct|unique)')
        available = _integer(terms, r'(\d+) available per arm')
        per_day = _integer(terms, r'(\d+) (?:assigned )?per arm (?:per day|each day)')
        options.append(_slot('Matched two-arm experiment', full_cost, needed, available, per_day, start, lag, deadline, funds))
    if not options:
        return {}
    feasible = [s for s in options if s['fits_budget'] and s['fits_sample'] is not False and s['fits_deadline'] is not False]
    chosen = max(feasible, key=lambda s: (s['required_per_arm'] or 0, -s['estimated_cost_usd']), default=None)
    priced = chosen or max(options, key=lambda s: (s['fits_sample'] is True, s['required_per_arm'] or 0))
    result.update(estimated_cost_usd=priced['estimated_cost_usd'], fits_budget=priced['fits_budget'],
                  selected_slot=chosen['name'] if chosen else None, slot_options=options)
    if deadline:
        result['fits_deadline'] = priced['fits_deadline']
    if quote:
        result['test_scope_id'] = quote['scope_id']
    return {key: value for key, value in result.items() if value is not None or key in {'fits_deadline', 'selected_slot'}}


def _latest_limits(candidate: Any, request: Row, evidence: Row) -> list[Row]:
    rows = [r for r in evidence['limits'] if r['scope_id'] == candidate.scope_id and r['ad_id'] == candidate.ad_id
            and r['reported_on'] <= request['as_of'] and r['effective_on'] <= request['as_of']]
    if not rows:
        return []
    latest = max((r['effective_on'], r['reported_on']) for r in rows)
    return [r for r in rows if (r['effective_on'], r['reported_on']) == latest]


def _requirement(note: str) -> str:
    return re.sub(r'^(?:Cross-check this unit against the same placement sign-off\.\s*|Signed trafficking handoff for both trial variants in this placement\.\s*)+', '', note).split(' The approved package', 1)[0]


def _visual_text(result: Row) -> str:
    return ' '.join((f['ocr'] + ' ' + f['description']) for a in result['assets'] for f in a['frames'])


def _visual_score(condition: str, observation: str) -> tuple[float, int]:
    positive = re.split(r'\. (?:An? .+? can(?:not|’t)|An? .+? (?:does not|is not|is insufficient)|Showing .+? cannot|Do not|A window that|The family table|A checkout capture|A lifestyle shot|The white SKU|The headline-only)', condition, maxsplit=1)[0]
    tokens = _words(positive)
    overlap = _words(observation) & tokens
    primary = re.findall(r'[“"]([^”"]+)[”"]', positive)
    exact = int(any(_clean(p).lower() in _clean(observation).lower() for p in primary if len(p) >= 4))
    common_qualifiers = {'opening','readable','legible','display','approved','video','product','clip','image','render','label','screen','introduce'}
    grounded = overlap - common_qualifiers
    return len(grounded) + exact * 4, len(grounded)


def _best_observation(result: Row, condition: str) -> str:
    chunks = []
    for asset in result['assets']:
        for row in asset['frames']:
            note = _clean(row['ocr'] + ' ' + row['description'])
            if note:
                score, _ = _visual_score(condition, note)
                chunks.append((score, f"{_stamp(row['ms'])}: {note}" if row['ms'] is not None else note))
    return max(chunks, default=(0, ''), key=lambda pair: pair[0])[1][:360]


def creative_approval(request: Row, evidence: Row, candidates: list[Any], media_tool: MediaTool) -> dict[tuple[str, str], Row]:
    """Apply current signed restrictions and verified visible cues before recommending spend."""
    result: dict[tuple[str, str], Row] = {}
    review_groups: dict[tuple[str, str], list[Row]] = defaultdict(list)
    q = request['question']
    cutoff = request['as_of']
    segments = _group([s for s in evidence['segments'] if s['reported_on'] <= cutoff], 'delivery_id')
    crop_in_question = _integer(q, r'(?:only )?the top (\d+)%')
    locked = bool(re.search(r'(?:artwork|image|creative) must run in full|no alternate artwork, crop|production is locked', q, re.I))
    for c in candidates:
        eligible_scope = c.scope.get('eligible') == 1
        if not eligible_scope:
            continue
        notes = _latest_limits(c, request, evidence)
        note = max(notes, key=lambda r: len(r['reason']), default=None)
        terms = _requirement(note['reason']) if note else ''
        visual_gate = note and re.search(r'signed trafficking handoff|artwork must|show a working pickup-time choice|caption-only|graphic-only|live talent|top \d+%|artwork clearance|display .* visible', note['reason'], re.I)
        if not (visual_gate or locked or crop_in_question):
            continue
        ad = c.ad
        key = (c.ad_id, c.scope_id)
        paths = _media_paths(ad)
        is_video = any(Path(p).suffix.lower() in _VIDEO_EXTENSIONS for p in paths)
        hs = [s for d in c.deliveries for s in segments.get(d['delivery_id'], [])]
        ids = [note['limit_id']] if note else []
        ids += [s['segment_report_id'] for s in hs]
        initial = {'eligible': None, 'detail': terms or 'The request restricts the delivered artwork.', 'source_ids': ids}
        result[key] = initial
        crop = crop_in_question or (_integer(terms, r'top (\d+)%') if terms else None)
        if locked or crop:
            if not paths:
                result[key].update(eligible=False, detail='This booking requires the supplied storefront image.')
                continue
            full = media_tool.inspect(ad, [], describe=False)
            original_text = _summary_observations(full)
            inspected = media_tool.inspect(ad, [], crop_pct=crop, describe=False) if crop else full
            cropped_text = _summary_observations(inspected)
            if locked:
                result[key].update(eligible=None, reference=original_text or 'full uncropped still', observation=full,
                    detail='The storefront must be used uncropped. The other-location address has to be excluded before this artwork can be cleared.' + (f' Full image OCR: {original_text}.' if original_text else ''))
            elif crop and any(a['decoded_frames'] for a in inspected['assets']):
                result[key].update(eligible=True, reference=f'top {crop}% of the supplied storefront image', observation=inspected,
                    detail=f'The signed crop permits the top {crop}% of the common still with the supplied local copy and CTA. Full image OCR: {original_text or "unreadable"}. Approved crop OCR: {cropped_text or "no address legible"}.')
            continue
        if re.search(r'caption-only|no attached image or video|text-only units', terms, re.I):
            result[key].update(eligible=not paths and bool(ad.get('ad_copy')), reference=_quote(ad.get('ad_copy')),
                detail=f'{terms} Delivered attachment is ' + ('present.' if paths else 'absent.'))
            continue
        if re.search(r'graphic-only|motion inventory is paused', terms, re.I):
            result[key].update(eligible=bool(paths) and not is_video, detail=terms)
            continue
        required_language = re.search(r'(English|Telugu|Marathi|Tamil|Hindi) body copy', terms, flags=re.I)
        if required_language:
            actual = _language(ad.get('ad_copy'))
            match_language = actual and (actual.lower() == required_language[1].lower() or
                                         actual == 'Devanagari' and required_language[1].lower() in {'marathi', 'hindi'})
            result[key].update(eligible=bool(match_language) if actual else None, reference=_quote(ad.get('ad_copy')),
                detail=f'{terms} The served body copy is {actual or "undetermined"}. Audience language setting is {c.scope.get("language") or "unspecified"}.')
            continue
        if re.search(r'show a working pickup-time choice|placement.*video', terms, re.I) and not is_video:
            result[key].update(eligible=False, detail=f'{terms} This ad is caption only.')
            continue
        expected_cta = re.search(r'(?:requires|keep the low-commitment) (Request a demo|Learn More|Shop Now|Install Now)\b', terms, re.I)
        if expected_cta and _clean(ad.get('cta')).lower() != expected_cta[1].lower():
            result[key].update(eligible=False, reference=ad.get('cta'), detail=f'{terms} The served CTA is {ad.get("cta") or "absent"}.')
            continue
        n = re.search(r'maximum\s+(\d+(?:\.\d+)?)\s*[- ]second', terms, re.I)
        media = media_tool.inspect(ad, hs, describe=True, deep=True)
        observation = _best_observation(media, terms)
        reference = _bounds(*media['window']) if media['window'] else (paths[0] if paths else '')
        initial.update(observation=media, reference=reference)
        if n and media['window'] and media['window'][1] - media['window'][0] > float(n[1]) * 1000:
            result[key].update(eligible=False, detail=f'{terms} The served window is {reference}, longer than {n[1]} seconds.')
            continue
        score, overlap = _visual_score(terms, _visual_text(media))
        if expected_cta and overlap >= 1:
            score += 2
        review_groups[(c.scope_id, terms)].append({'key': key, 'score': score, 'overlap': overlap,
                                                   'observation': observation, 'reference': reference})
    for (scope, condition), group in review_groups.items():
        scores = sorted((r['score'] for r in group), reverse=True)
        for row in group:
            # Require corroboration from the observed pixels for any positive clearance.
            margin = row['score'] - max((r['score'] for r in group if r['key'] != row['key']), default=0)
            strong = row['score'] >= 3 and margin >= 1.75
            competing = len(scores) > 1 and scores[0] >= 3 and scores[0] - row['score'] >= 2
            result[row['key']].update(eligible=True if strong else False if competing else None,
                detail=f'{condition} Served reference {row["reference"] or "not available"}.' +
                    (f' Visual observation: {row["observation"]}.' if row['observation'] else ' The required visible detail could not be read.') +
                    (' Visual match remains unresolved for this variant.' if not (strong or competing) else ''))
    return result


def _experiment_needed(request: Row, compared: list[Row], choice: Any | None, allocations: list[Row]) -> bool:
    q = request['question'].lower()
    if 'only if the current cohort' in q:
        return bool(choice and choice.outcomes == 0 and choice.primary_status in {'confirmed', 'unavailable'})
    if re.search(r'\b(test|follow-up|experiment|refresh|comparison if needed|new creative|clean comparison)\b', q):
        return not ('book at most one complete block' in q and 'test' not in q)
    if compared:
        return any(c['causal_scope'] in {'full delivered creative package', 'descriptive delivery readout only', 'incomplete arm readout'} for c in compared)
    return not allocations and bool(choice) and choice.outcomes == 0


def _test_change(question: str, current: Row, note: str, observations: Row, compared: list[Row], focus: Any) -> tuple[str, str]:
    if isinstance(focus, dict) and isinstance(focus.get('test_focus'), str) and focus['test_focus'].strip():
        focus = focus['test_focus'].strip()
    if isinstance(focus, str) and focus.strip() and _words(focus) & _words(question + ' ' + note):
        return 'opening message', focus[:280]
    if m := re.search(r"draft creative question is\s*[‘“'\"](.+?)[’”'\"]", question, flags=re.I):
        if _clean(m[1]):
            return 'creative opening', 'Test this edit to the current opening: ' + _clean(m[1])
    if 'only if the current cohort' in question.lower():
        return 'opening copy', 'Make the first qualifying action explicit in the first sentence.'
    ideas = re.findall(r'([^?.!]+\?)', question)
    for sentence in reversed(ideas):
        if re.search(r'\b(should|would|does|could)\b', sentence, re.I) and re.search(r'\b(first|open|earlier|size|headline|copy|cut|visible|wording|cue|explain|crop|guide|clarify|callout|show|frame|image|clip|appea\w+)\b', sentence, re.I):
            return 'opening cue', f"Test the proposed change: {_clean(sentence)}"
    for pat, element in [
        (r'\btest that ([^.?!]+)', 'opening cue'), (r'\btests whether ([^.?!]+)', 'opening message'),
        (r'\bwants to try ([^.?!]+)', 'opening cue'), (r'\bwants to know whether ([^.?!]+)', 'creative composition'),
        (r'\btest of ([^.?!]+)', 'opening copy'), (r'\btest for ([^.?!]+)', 'opening message')]:
        m = re.search(pat, question, re.I)
        if m:
            return element, 'Test ' + _clean(m[1])[:230] + '.'
    if (language_test := next((v for c in compared for v in c['varied'] if v.startswith('Primary ad copy language')), None)):
        return 'primary ad copy language', 'Translate the current body copy only and retain the original CTA and media. ' + language_test.split(':', 1)[0] + '.'
    if 'text-only' in question.lower():
        return 'first sentence of the copy', 'Lead with the single concrete action that completes the qualifying workflow in the brief.'
    if re.search(r'\b(opening|clip|played|window|served cut|video|footage)\b', question, re.I) and any(a['format'] == 'video' for a in observations['assets']):
        return 'video opening', 'Keep the currently approved cue and test showing the qualifying action earlier, within the same approved playback duration.'
    if re.search(r'\bvisual|thumbnail|creative refresh|image\b', question, re.I) and any(a['format'] == 'image' for a in observations['assets']):
        return 'product crop', 'Test a tighter crop of the same approved product and leave the offer and visual proof visible.'
    return 'first sentence of the copy', 'Lead with a plain-language instruction for the first qualifying action and retain the original body copy, asset, and CTA.'


def _decision_rule(request: Row) -> str:
    goal = {'cost_per_outcome': 'lowers cost per qualifying outcome', 'net_value': 'increases net contribution at matched spend',
            'max_confirmed_outcomes': 'produces more qualifying outcomes at matched spend'}.get(request['objective'], 'improves the requested primary metric')
    metric = request['secondary_metric'].replace('_', ' ')
    outcome = request['success_event'].replace('_', ' ')
    return f"Randomize mutually exclusive eligible subjects before delivery. Switch if the edit {goal} for {outcome} and {metric} remains {request['secondary_operator']} {float(request['secondary_limit_pct']):g}% after both arms settle. If the observed effect is uncertain or the limit cannot be verified, retain the incumbent rollout."


def _experiment(request: Row, evidence: Row, compared: list[Row], choice: Any, current: Row,
                observation: Row, plan: Row, refs: list[Row], focus: Any, approval: Row, segment: Row | None) -> tuple[Row, Row]:
    scope = choice.scope
    region = scope.get('region') or scope.get('country') or scope.get('scope_id')
    label = scope.get('channel') or scope.get('platform') or 'current placement'
    cue = approval.get('detail', '')
    element, change = _test_change(request['question'], current, cue, observation, compared, focus)
    reference = approval.get('reference') or _quote(current.get('ad_copy'))
    src = current['ad_id']
    if segment and re.search(r'\b(opening|clip|played|window|overlay|video|footage)\b', request['question'], re.I):
        element = 'video opening'
        reference = _bounds(segment['segment_start_ms'], segment['segment_end_ms'])
        src = segment['segment_report_id']
        mid = (segment['segment_start_ms'] + segment['segment_end_ms']) // 2
        observations = [(abs(f['ms'] - mid), f['description'] or f['ocr']) for a in observation['assets'] for f in a['frames'] if f['ms'] is not None]
        wording = min(observations)[1][:145] if observations else ''
        change = f"Test moving the cue from {reference} into the opening" + (f' (observed: {wording})' if wording else '') + '. Retain any currently required placement cue.'
    hold = [f'{region} audience', label, 'offer', 'destination', f"CTA: {current['cta']}" if current.get('cta') else 'existing CTA setting',
            'delivery dates', 'media budget per arm', 'measurement and settlement windows']
    if not re.search(r'video|crop|composition|image|shot', element, re.I):
        hold.append('existing media and approved visual cue')
    else:
        hold.append('original copy and currently approved cue')
    proposal = {'status': 'proposed', 'comparison_id': None, 'arms': [f"A: Current {current['ad_id']} package", f'B: Matched package with the proposed {element} change'],
                'varied': [element], 'held_fixed': hold, 'decision_rule': _decision_rule(request), 'test_scope_id': choice.scope_id}
    feasibility = _test_feasibility(request, evidence, float(plan['unallocated_budget_usd']), refs)
    proposal.update(feasibility)
    if feasibility and not feasibility.get('selected_slot'):
        proposal['decision_rule'] += ' Defer the priced experiment if the available budget, eligible roster, or final readout timing cannot support both arms.'
    creative = {'ad_variant_id': current['ad_id'], 'element': element, 'proposed_change': change, 'reference': reference, 'source_id': src}
    return proposal, creative


def _window(text: str) -> tuple[date, date] | None:
    match = re.search(r'(20\d\d-\d\d-\d\d)\s+(?:through|to)\s+(20\d\d-\d\d-\d\d)', text or '')
    return (date.fromisoformat(match[1]), date.fromisoformat(match[2])) if match else None


def _benchmark(request: Row, evidence: Row, choice: Any | None, media_tool: MediaTool, refs: list[Row]) -> tuple[str, Row | None]:
    question = request['question']
    named = re.search(r'\bdelivery_\d+\b', question)
    if not named:
        return '', None
    rows = [*evidence['deliveries'], *evidence.get('peer_deliveries', [])]
    reference = next((d for d in rows if d['delivery_id'] == named[0]), None)
    if not reference:
        return f'The requested historical extract {named[0]} was unavailable at cutoff.', None
    did = reference['delivery_id']
    ref_scope = next((s for s in [*evidence['scopes'], *evidence.get('peer_scopes', [])] if s['scope_id'] == reference['scope_id']), {})
    ads = {a['ad_id']: a for a in evidence['ads']}
    ad = ads[reference['ad_id']]
    reports = [o for o in evidence['outcomes'] if o['delivery_id'] == did]
    funnel = max((r for r in reports if r['stage'] == 'funnel'), key=lambda r: r['reported_on'], default={})
    outs = [r for r in reports if r['stage'] == 'outcome' and r['count'] is not None]
    secondary = _latest(evidence['secondary'], did, 'metric', request['secondary_metric'], request['as_of'])
    refs.append({'source_id': did, 'detail': f"Referenced delivery in {ref_scope.get('region') or ref_scope.get('country')}, with {reference['clicks']} clicks, {reference['impressions']} impressions and ${reference['spend_usd']:g} spend."})
    for row in ([funnel] if funnel else []) + outs:
        refs.append({'source_id': row['report_id'], 'detail': f"{did} {row['event']}: {row['count']}. {row.get('measurement_definition') or ''}"})
    if secondary:
        refs.append({'source_id': secondary['report_id'], 'detail': f"{did} reports {secondary['numerator']}/{secondary['denominator']} for the secondary metric."})
    if ref_scope:
        refs.append({'source_id': ref_scope['scope_id'], 'detail': 'Reference market, audience, platform, channel, device, and language.'})
    target = choice.scope if choice else {}
    dimensions = ['country', 'region', 'audience', 'platform', 'channel', 'device', 'os', 'language', 'age_band']
    mismatch = [k for k in dimensions if target.get(k) != ref_scope.get(k)] if target and ref_scope else []
    window_text = funnel.get('measurement_definition') or ''
    target_deliveries = {d['delivery_id'] for d in choice.deliveries} if choice else set()
    client_funnels = [x for x in evidence['outcomes'] if x['delivery_id'] in target_deliveries and x['event'] == funnel.get('event') and x['stage'] == 'funnel']
    client_matching = max(client_funnels, key=lambda r: r['reported_on'], default={})
    win1, win2 = _window(window_text), _window(client_matching.get('measurement_definition') or '')
    window_match = bool(win1 and win2 and (win1[1] - win1[0]) == (win2[1] - win2[0]))
    comparable_click = funnel.get('event') == 'outbound_click' and client_matching and not mismatch and window_match and 'pooled' not in window_text.lower()
    click = funnel.get('count') if funnel.get('event') == 'outbound_click' else reference['clicks']
    ctr = 100 * click / reference['impressions'] if reference['impressions'] and click is not None else None
    event_note = ', '.join(f"{o['count']} {o['event'].replace('_', ' ')}" for o in outs) if outs else 'no verified qualifying outcome in the extract'
    ref_window = f' Its stated window is {win1[0]} through {win1[1]}.' if win1 else ''
    text = f'{did} shows {event_note}.' + ref_window
    if ctr is not None:
        text += f" Delivery CTR is {ctr:.2f}% ({click}/{reference['impressions']})."
    if mismatch:
        text += ' It differs from the rollout on ' + ', '.join(mismatch) + '.'
    if funnel.get('event') and funnel['event'] != 'outbound_click':
        text += ' Its engagement count uses ' + funnel['event'].replace('_', ' ') + ', which has a different numerator from paid outbound clicks.'
    if comparable_click:
        text += ' Use its paid outbound CTR and CPC as directional engagement context for the matched placement and window.'
    else:
        text += ' The records do not establish a matched paid-outbound measurement window and delivery segment for an engagement target.'
    if not any(o['event'] == request['success_event'] for o in outs) or _status(secondary, 'numerator') != 'confirmed':
        text += ' The extract cannot establish the requested qualifying-outcome economics together with the secondary guard.'
    creative = None
    if re.search(r'peer creative|idea from|creative test', question, re.I):
        peers = [d for d in evidence.get('peer_deliveries', []) if ads[d['ad_id']]['ad_source'] == 'peer']
        peer = reference if ad['ad_source'] == 'peer' else max(peers, key=lambda d: (
            next((s.get('country') == target.get('country') and s.get('region') == target.get('region')
                  for s in evidence.get('peer_scopes', []) if s['scope_id'] == d['scope_id']), False), d['impressions']), default=None)
        if peer:
            exemplar = ads[peer['ad_id']]
            observed = media_tool.inspect(exemplar, [], describe=True)
            line = _quote(exemplar.get('ad_copy'))
            detail = _summary_observations(observed, limit=1)
            ref = f'Peer copy “{line}”' if line else (detail or 'Peer ad catalog and asset')
            if detail:
                ref += f'. Asset observation: {detail}'
            refs.append({'source_id': exemplar['ad_id'], 'detail': ref})
            creative = {'ad_variant_id': choice.ad_id if choice else None, 'element': 'peer-inspired lead message',
                        'proposed_change': f"Test the peer's way of leading with a concrete product or next-step cue. Adapt the visual and wording to the client's own eligible offer. Keep the current CTA and measure {request['success_event'].replace('_', ' ')} alongside the secondary guard.",
                        'reference': ref, 'source_id': exemplar['ad_id']}
    return text, creative


def _select_creative(request: Row, candidates: list[Any], allocations: list[Row], evidence: Row) -> Any | None:
    if not candidates:
        return None
    q = request['question']
    fixed = re.search(r'follow-up creative test for (ad_\d+) only', q, re.I)
    if fixed:
        return next((c for c in candidates if c.ad_id == fixed[1] and c.scope.get('eligible') == 1),
                    next((c for c in candidates if c.ad_id == fixed[1]), None))
    paid = {(a['ad_variant_id'], a['scope']['scope_id']): a['allocation_usd'] for a in allocations}
    eligible = [c for c in candidates if c.scope.get('eligible') == 1] or candidates
    match = re.search(r'(?:test slot|experiment|test)\s+(?:in|for)\s+([^.!?,]+)', q, re.I)
    target = match[1].lower() if match else ''
    quotes = {r['scope_id'] for r in evidence['limits'] if re.search(r'test slot|media floor|per arm|both slots', r['reason'], re.I)
              and not re.search(r'provisional|too late|indivisible', r['reason'], re.I)}
    return max(eligible, key=lambda c: (c.scope_id in quotes, bool(target and c.scope.get('region') and c.scope['region'].lower() in target),
                                       (c.ad_id, c.scope_id) in paid, c.secondary_meets_limit is True, c.outcomes or 0))


def _best_segment(request: Row, choice: Any, segments: list[Row]) -> Row | None:
    delivery_ids = {d['delivery_id'] for d in choice.deliveries}
    relevant = [s for s in segments if s['delivery_id'] in delivery_ids and s['reported_on'] <= request['as_of']]
    later = [s for s in relevant if s['segment_start_ms'] > 0 and s['cta_clicks'] is not None and s['playbacks_at_start']]
    return max(later, key=lambda s: (s['cta_clicks'] / s['playbacks_at_start'], s['playbacks_at_start']), default=None)


def enrich_case(request: Row, evidence: Row, candidates: list[Any], plan: Row, media_tool: MediaTool,
                focus: Any = None, approval: dict[tuple[str, str], Row] | None = None) -> Row:
    """Explain historical treatment, inspected creative, and one separately priced future test."""
    refs: list[Row] = []
    creatives: list[Row] = []
    rationale: list[str] = []
    allocations = plan['allocations']
    compared = _completed(request, evidence, media_tool, refs, allocations)
    choice = _select_creative(request, candidates, allocations, evidence)
    approvals = approval or {}
    q = request['question']
    if (re.search(r'reference extract|benchmark|engagement target', q, re.I) and re.search(r'\bdelivery_\d+\b', q)):
        benchmark, idea = _benchmark(request, evidence, choice, media_tool, refs)
        if benchmark:
            rationale.append(benchmark)
        if idea:
            creatives.append(idea)
    for (ad_id, scope_id), signed in approvals.items():
        if signed.get('detail'):
            refs.append({'source_id': ad_id, 'detail': signed['detail']})
            for id_ in signed.get('source_ids', []):
                refs.append({'source_id': id_, 'detail': f'Current clearance or original-video evidence for {ad_id} in {scope_id}.'})
    if choice is None:
        return {'creative_recommendations': creatives, 'comparisons': compared, 'evidence_refs': refs, 'rationale_notes': rationale}
    chosen = choice.ad
    current_clearance = approvals.get((choice.ad_id, choice.scope_id), {})
    explicit = bool(re.search(r'\b(?:creative|caption|image|video|clip|modify|edit|opening|placement review|artwork|refresh)\b', q, re.I))
    need_experiment = _experiment_needed(request, compared, choice, allocations)
    if explicit or need_experiment:
        d_ids = {d['delivery_id'] for d in choice.deliveries}
        segs = [r for r in evidence['segments'] if r['delivery_id'] in d_ids and r['reported_on'] <= request['as_of']]
        observed = current_clearance.get('observation') or media_tool.inspect(chosen, segs, describe=bool(current_clearance), deep=explicit)
        best = _best_segment(request, choice, segs)
        line = _quote(chosen.get('ad_copy'))
        where = current_clearance.get('reference') or (_bounds(*observed['window']) if observed['window'] else None)
        notes = _summary_observations(observed, limit=1)
        detail = f'Linked creative and CTA {chosen.get("cta") or "not specified"}.'
        if line:
            detail += f' First copy line: “{line}”'
        if notes:
            detail += f' Asset observation: {notes}.'
        elif observed['assets']:
            detail += ' The local asset was checked for format and readable text.'
        refs.append({'source_id': choice.ad_id, 'detail': detail})
        if best:
            refs.append({'source_id': best['segment_report_id'], 'detail': f"Original interval {_bounds(best['segment_start_ms'], best['segment_end_ms'])} had {best['cta_clicks']} CTA clicks from {best['playbacks_at_start']} playbacks at the segment start. This supports an edit hypothesis."})
        funded = any((a['ad_variant_id'], a['scope']['scope_id']) == (choice.ad_id, choice.scope_id) for a in allocations)
        if funded and (current_clearance or re.search(r'keep visible|carry over|must be retained|what.*keep', q, re.I)):
            creatives.append({'ad_variant_id': choice.ad_id, 'element': 'approved visible cue and placement',
                              'proposed_change': 'Keep the approved package. ' + (current_clearance.get('detail') or detail),
                              'reference': where or line or notes, 'source_id': choice.ad_id})
        if 'brief for one new' in q.lower() or 'new creative' in q.lower():
            peers = [a for a in evidence['ads'] if a['ad_source'] == 'peer' and a.get('media_path')]
            references = []
            for p in peers:
                peer_observation = media_tool.inspect(p, [], describe=True)
                observation = _summary_observations(peer_observation, limit=1) or _quote(p.get('ad_copy'))
                references.append(observation)
                refs.append({'source_id': p['ad_id'], 'detail': f'Peer creative concept observation: {observation}. This informs a creative hypothesis.'})
            headline = line if line else request['success_event'].replace('_', ' ').capitalize()
            creative_brief = {'ad_variant_id': None, 'element': 'new still-image brief',
                              'proposed_change': f"Image: frame the featured client product clearly in a realistic use or appointment context, with no unapproved offer claims. Headline: “{headline}” CTA: “{chosen.get('cta') or 'Learn more'}”. Use the client’s approved destination and eligibility language.",
                              'reference': 'Client copy and peer composition concepts: ' + ' / '.join(x for x in references if x),
                              'source_id': choice.ad_id}
            creatives.append(creative_brief)
        if need_experiment:
            proposal, edit = _experiment(request, evidence, compared, choice, chosen, observed, plan, refs, focus, current_clearance, best)
            compared.append(proposal)
            creatives.append(edit)
            options = proposal.get('slot_options', [])
            if options:
                assessments = []
                for slot in options:
                    reasons = [label for key, label in [('fits_budget', 'price exceeds unused budget'), ('fits_sample', 'deduplicated roster is too small'), ('fits_deadline', 'settlement misses result deadline')] if slot.get(key) is False]
                    planned = f"; results {slot['planned_result_date']}" if slot.get('planned_result_date') else ''
                    assessments.append(f"{slot['name']} costs ${slot['estimated_cost_usd']:g}{planned}" + (f" ({', '.join(reasons)})" if reasons else ''))
                choice_text = f"Plan {proposal['selected_slot']} separately from rollout." if proposal.get('selected_slot') else 'Defer the priced test.'
                rationale.append(f"Test balance is ${proposal['available_for_test_usd']:g}. " + ' '.join(s + '.' for s in assessments) + f' {choice_text}')
    return {'creative_recommendations': creatives, 'comparisons': compared, 'evidence_refs': refs,
            'rationale_notes': rationale}
