"""Create a subset speech manifest for selectively regenerating one voice.

Run after updating the main training manifest's voice assignments.
Does not modify the original manifest or any WAV files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/speech/text_v2_speech_v2/manifests/train.jsonl'))
    parser.add_argument('--destination', type=Path, default=Path('data/speech/text_v2_speech_v2/regenerate_nova_manifests/train.jsonl'))
    parser.add_argument('--voice', default='af_nova')
    args = parser.parse_args()
    if args.source.resolve() == args.destination.resolve():
        parser.error('Destination must be different from source.')
    if not args.source.is_file():
        parser.error(f'Source manifest not found: {args.source}')
    selected = []
    seen_paths = set()
    with args.source.open(encoding='utf-8') as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get('voice') != args.voice:
                continue
            if record.get('split') != 'train':
                raise ValueError(f'Line {number} is not a training record')
            wav = record.get('audio_path')
            if not wav or wav in seen_paths:
                raise ValueError(f'Line {number} has missing or duplicate audio_path: {wav}')
            seen_paths.add(wav)
            selected.append(record)
    if not selected:
        parser.error(f'No records selected for voice {args.voice}; no file written.')
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    with args.destination.open('w', encoding='utf-8') as destination:
        for record in selected:
            destination.write(json.dumps(record, ensure_ascii=False) + '\n')
    print(f'Selected {len(selected)} training records with voice {args.voice}')
    print(f'Created {args.destination}')
    print('No original manifest or WAV files were modified.')


if __name__ == '__main__':
    main()
