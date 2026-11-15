"""Split augmented WAVs by their original recording before training."""
import argparse
import hashlib
import shutil
from pathlib import Path

SUFFIXES = ('_orig', '_fast', '_slow', '_noise')

def original_id(path):
    stem = path.stem
    for suffix in SUFFIXES:
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
            break
    return f'{path.parent.name}/{stem}'

def split(source, destination, validation_fraction=0.2):
    if not 0 < validation_fraction < 1:
        raise ValueError('validation_fraction must be between 0 and 1')
    files = sorted(source.glob('*/*.wav'))
    if not files:
        raise ValueError(f'No WAV files found under {source}')
    if destination.exists():
        raise FileExistsError(f'Output already exists: {destination}')
    counts = {'train': 0, 'validation': 0}
    for path in files:
        # Stable, reproducible group assignment; all variants stay together.
        bucket = int(hashlib.sha256(original_id(path).encode()).hexdigest()[:16], 16) / 2**64
        subset = 'validation' if bucket < validation_fraction else 'train'
        target = destination / subset / path.parent.name / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        counts[subset] += 1
    print(counts)
    return counts

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--validation-fraction', type=float, default=0.2)
    args = parser.parse_args()
    split(args.source, args.destination, args.validation_fraction)
