"""Enforce paired diagnostic audio duration <= 6.5s, with dry-run default."""
from __future__ import annotations
import argparse
import json
import wave
from collections import Counter
from pathlib import Path


def load(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def seconds(path):
    with wave.open(str(path), 'rb') as audio:
        if audio.getframerate() != 16000 or audio.getnchannels() != 1:
            raise ValueError(f'Unexpected WAV format: {path}')
        return audio.getnframes() / audio.getframerate()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('data/diagnostics/speaker_generalization_v1'))
    ap.add_argument('--max-seconds', type=float, default=6.5)
    ap.add_argument('--require-unseen', action='store_true')
    ap.add_argument('--apply', action='store_true', help='Filter manifests (default: inspect only)')
    a=ap.parse_args()
    files={arm:a.root/arm/'validation.jsonl' for arm in ('familiar','unseen')}
    rows={arm:load(path) for arm,path in files.items()}
    mapping={arm:{r['probe_id']:r for r in rs} for arm,rs in rows.items()}
    if any(len(mapping[arm]) != len(rows[arm]) for arm in mapping) or mapping['familiar'].keys()!=mapping['unseen'].keys():
        raise ValueError('Diagnostic manifests must contain unique, matching pair IDs')
    bad={}; maxima={}
    for pid in mapping['familiar']:
        reasons=[]
        for arm in ('familiar','unseen'):
            path=Path(mapping[arm][pid]['audio_path'])
            if not path.is_file():
                if arm=='familiar' or a.require_unseen:
                    raise FileNotFoundError(path)
                continue
            d=seconds(path)
            maxima[arm]=max(maxima.get(arm,0),d)
            if d > a.max_seconds:
                reasons.append(f'{arm}: {d:.3f}s')
        if reasons:
            bad[pid]=reasons
    kept=set(mapping['familiar'])-set(bad)
    report={'original_pairs':len(mapping['familiar']), 'rejected_pairs':len(bad),
            'remaining_pairs':len(kept), 'max_duration_seconds':a.max_seconds,
            'observed_max_seconds':maxima,
            'remaining_intent_counts':dict(Counter(mapping['familiar'][p]['intent'] for p in kept)),
            'rejections':bad}
    print(json.dumps(report,indent=2))
    if a.apply:
        for arm,path in files.items():
            backup=path.with_suffix('.before_duration_filter.jsonl')
            if not backup.exists():
                backup.write_bytes(path.read_bytes())
            path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows[arm] if r['probe_id'] in kept), encoding='utf-8')
        (a.root/'duration_filter_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print('Diagnostic manifests filtered; original copies retained.')

if __name__=='__main__':
    main()
