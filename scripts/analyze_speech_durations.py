"""Analyze generated speech durations using manifest metadata and WAV headers.

Run from repository root. Only reads input files; outputs CSV and Markdown reports.
No audio is decoded into memory and no model/TTS dependencies are required.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import wave
from collections import defaultdict
from pathlib import Path

THRESHOLDS = (4.0, 5.0, 6.0, 6.5)


def _duration(path: Path) -> float:
    with wave.open(str(path), 'rb') as wav:
        if wav.getframerate() <= 0:
            raise ValueError('invalid sample rate')
        return wav.getnframes() / wav.getframerate()


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return float('nan')
    ordered = sorted(values)
    position = (len(ordered) - 1) * pct / 100
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _write_csv(path: Path, records: list[dict], fieldnames: list[str]) -> None:
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)


def _group(rows: list[dict], key: str, thresholds: tuple[float, ...]) -> list[dict]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        buckets[str(row.get(key) or '(missing)')].append(row)
    result = []
    for group, group_rows in buckets.items():
        durations = [r['duration_s'] for r in group_rows]
        count = len(group_rows)
        result.append({
            key: group,
            'count': count,
            'mean_s': round(statistics.mean(durations), 3),
            'median_s': round(statistics.median(durations), 3),
            'p90_s': round(_percentile(durations, 90), 3),
            'max_s': round(max(durations), 3),
            **{f'over_{t:g}s': sum(d > t for d in durations) for t in thresholds},
            **{f'pct_over_{t:g}s': round(100 * sum(d > t for d in durations) / count, 1) for t in thresholds},
        })
    return sorted(result, key=lambda r: (-r[f'over_{thresholds[0]:g}s'], -r['mean_s'], str(r[key])))


def _text(value: object) -> str:
    return value if isinstance(value, str) else ''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path,
                        default=Path('data/speech/text_v2_speech_v2/manifests/train.jsonl'))
    parser.add_argument('--output-dir', type=Path,
                        default=Path('data/speech/text_v2_speech_v2/reports/duration_analysis'))
    parser.add_argument('--repository-root', type=Path, default=Path('.'),
                        help='Repo root for resolving relative audio_path values')
    parser.add_argument('--threshold', type=float, default=4.0,
                        help='Candidate max duration in seconds (default: 4.0)')
    parser.add_argument('--top', type=int, default=100, help='Number of longest clips to list')
    args = parser.parse_args()
    if not math.isfinite(args.threshold) or args.threshold <= 0 or args.top <= 0:
        parser.error('--threshold and --top must be positive')
    if not args.manifest.is_file():
        parser.error(f'Manifest not found: {args.manifest}')

    thresholds = tuple(sorted(set((*THRESHOLDS, args.threshold))))
    root = args.repository_root.resolve()
    rows: list[dict] = []
    failures: list[dict] = []
    with args.manifest.open(encoding='utf-8') as stream:
        for line_num, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
                if not isinstance(rec, dict):
                    raise ValueError('manifest record is not a JSON object')
                audio_name = _text(rec.get('audio_path'))
                if not audio_name:
                    raise ValueError('missing audio_path')
                wav = Path(audio_name)
                if not wav.is_absolute():
                    wav = root / wav
                duration = _duration(wav)
                text = _text(rec.get('source_text') or rec.get('text'))
                spoken = _text(rec.get('tts_text'))
                style = rec.get('linguistic_style') or rec.get('style') or rec.get('language_style') or ''
                rows.append({
                    'manifest_line': line_num,
                    'manifest_id': rec.get('manifest_id', ''),
                    'duration_s': round(duration, 4),
                    'intent': rec.get('intent', ''),
                    'template_family': rec.get('template_family', ''),
                    'linguistic_style': style,
                    'voice': rec.get('voice', ''),
                    'source_word_count': len(text.split()),
                    'spoken_word_count': len(spoken.split()),
                    'source_text': text,
                    'tts_text': spoken,
                    'audio_path': audio_name,
                })
            except (OSError, EOFError, wave.Error, ValueError, json.JSONDecodeError) as exc:
                failures.append({'manifest_line': line_num, 'error': str(exc)})

    if not rows:
        raise SystemExit(f'No usable WAV entries: {len(failures)} missing/invalid records')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sorted_rows = sorted(rows, key=lambda r: r['duration_s'], reverse=True)
    detail_fields = list(sorted_rows[0].keys())
    group_fields = ['count', 'mean_s', 'median_s', 'p90_s', 'max_s'] + [f'over_{t:g}s' for t in thresholds] + [f'pct_over_{t:g}s' for t in thresholds]
    _write_csv(args.output_dir / 'all_clips_by_duration.csv', sorted_rows, detail_fields)
    _write_csv(args.output_dir / 'long_clips.csv', [r for r in sorted_rows if r['duration_s'] > args.threshold], detail_fields)
    _write_csv(args.output_dir / 'top_longest_clips.csv', sorted_rows[:args.top], detail_fields)
    for field, filename in [
        ('intent', 'by_intent.csv'),
        ('template_family', 'by_template_family.csv'),
        ('linguistic_style', 'by_linguistic_style.csv'),
        ('voice', 'by_voice.csv'),
    ]:
        _write_csv(args.output_dir / filename, _group(rows, field, thresholds), [field, *group_fields])
    _write_csv(args.output_dir / 'missing_or_invalid_audio.csv', failures, ['manifest_line', 'error'])

    durations = [r['duration_s'] for r in rows]
    lines = [
        '# Speech duration analysis — training', '',
        f'- Manifest: `{args.manifest}`',
        f'- Usable WAVs: **{len(rows)}**',
        f'- Missing/invalid manifest or WAV entries: **{len(failures)}**',
        f'- Min / median / average / p90 / p95 / max (seconds): '
        f'**{min(durations):.2f} / {statistics.median(durations):.2f} / '
        f'{statistics.mean(durations):.2f} / {_percentile(durations, 90):.2f} / '
        f'{_percentile(durations, 95):.2f} / {max(durations):.2f}**',
        '', '## Duration thresholds', '',
        '| Duration | Number exceeding | Percentage |', '|---|---:|---:|',
    ]
    for t in thresholds:
        n = sum(d > t for d in durations)
        lines.append(f'| > {t:g} s | {n} | {100*n/len(rows):.1f}% |')
    lines.extend(['', '## Templates producing the most long clips', '',
                  f'Ranked by count exceeding {args.threshold:g} seconds (not just max duration).', '',
                  '| Template family | Clips | Long clips | Long % | Mean s | Max s |',
                  '|---|---:|---:|---:|---:|---:|'])
    for r in _group(rows, 'template_family', thresholds)[:20]:
        lines.append(f"| {str(r['template_family']).replace('|', '/')} | {r['count']} | "
                     f"{r[f'over_{args.threshold:g}s']} | {r[f'pct_over_{args.threshold:g}s']:.1f}% | "
                     f"{r['mean_s']:.2f} | {r['max_s']:.2f} |")
    lines.extend(['', '## Longest clips', '', '| Duration | Intent | Template | Voice | Text |',
                  '|---:|---|---|---|---|'])
    for r in sorted_rows[:20]:
        safe_text = r['tts_text'].replace('|', '/').replace('\n', ' ')
        if len(safe_text) > 100:
            safe_text = safe_text[:97] + '...'
        lines.append(f"| {r['duration_s']:.2f} | {r['intent']} | {r['template_family']} | "
                     f"{r['voice']} | {safe_text} |")
    lines.extend(['', '## Generated CSV files', '',
                  '- `long_clips.csv`: every clip exceeding the selected threshold, with text and audio path',
                  '- `by_template_family.csv`: identify templates contributing most long clips',
                  '- `by_intent.csv`, `by_linguistic_style.csv`, `by_voice.csv`: find systematic patterns',
                  '- `top_longest_clips.csv`: inspect the worst examples first',
                  '- `all_clips_by_duration.csv`: complete sortable dataset',
                  '- `missing_or_invalid_audio.csv`: inputs the script could not inspect', ''])
    (args.output_dir / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')

    print(f'Analyzed {len(rows)} WAVs; {len(failures)} missing/invalid.')
    print(f'Max {max(durations):.2f}s, median {statistics.median(durations):.2f}s, p95 {_percentile(durations, 95):.2f}s')
    for t in thresholds:
        n = sum(d > t for d in durations)
        print(f'  > {t:g}s: {n} ({100*n/len(rows):.1f}%)')
    print(f'Reports: {args.output_dir}')
    if failures:
        print('WARNING: see missing_or_invalid_audio.csv for unreadable records')


if __name__ == '__main__':
    main()
