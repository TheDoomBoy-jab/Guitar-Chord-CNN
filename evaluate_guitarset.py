"""Score the saved models on GuitarSet, which was not used for training or model choice.

GuitarSet (Xi et al., CC BY 4.0, https://zenodo.org/records/3371780) has six players
strumming accompaniment from chord sheets. Every segment whose written chord is one
of the model's classes is scored against that written chord (GuitarSet has no plain
B diminished, so seven classes occur). Players often added or dropped notes, so the
result is also split by whether the performed chord matches the written one. That
matching subset is easy: its notes spell the exact triad.

    python evaluate_guitarset.py --annotations annotation.zip --audio audio_mono-mic.zip
"""
import argparse
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import tensorflow as tf

from train_pitch_cnn import LABELS, RATE, predict, scores, spectrum, template_predict

INSTRUCTED = {'A:min': 'Am', 'A#:maj': 'Bb', 'C:maj': 'C', 'D:min': 'Dm', 'E:min': 'Em', 'F:maj': 'F', 'G:maj': 'G'}


def segments(jams):
    """Yield start, duration, label and whether the performed chord matches the sheet."""
    instructed, performed = [a['data'] for a in jams['annotations'] if a['namespace'] == 'chord']
    for chord in instructed:
        if chord['value'] in INSTRUCTED:
            middle = chord['time'] + chord['duration'] / 2
            played = next((c['value'].split('/')[0] for c in performed if c['time'] <= middle < c['time'] + c['duration']), None)
            yield chord['time'], chord['duration'], INSTRUCTED[chord['value']], played == chord['value']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--models', type=Path, default=Path('results/pitch_cnn'))
    args = parser.parse_args()
    models = [tf.keras.models.load_model(p) for p in sorted(args.models.glob('model_*.keras'))]
    if not models:
        parser.error(f'No saved models in {args.models}; run train_pitch_cnn.py --mode final first')
    spectra, truth, players, exact = [], [], [], []
    with zipfile.ZipFile(args.annotations) as annotations, zipfile.ZipFile(args.audio) as audio:
        for name in sorted(n for n in annotations.namelist() if n.endswith('_comp.jams')):
            found = list(segments(json.loads(annotations.read(name))))
            if not found:
                continue
            rate, samples = wavfile.read(io.BytesIO(audio.read(Path(name).stem + '_mic.wav')))
            samples = samples.astype('float32') / -float(np.iinfo(samples.dtype).min)
            divisor = math.gcd(rate, RATE)
            samples = resample_poly(samples, RATE // divisor, rate // divisor)
            for start, duration, label, matches in found:
                spectra.append(spectrum(samples[int(start * RATE):int((start + duration) * RATE)]))
                truth.append(LABELS.index(label))
                players.append(Path(name).name[:2])
                exact.append(matches)
    truth, players, exact = np.array(truth), np.array(players), np.array(exact)
    predicted = predict(models, spectra).argmax(axis=1)
    template = template_predict(spectra)
    counts = np.bincount(truth, minlength=len(LABELS))
    result = {'dataset': 'GuitarSet 1.1.0 comping, mono microphone audio', **scores(truth, predicted, np.flatnonzero(counts)),
              'majority_class_accuracy': float(counts.max() / counts.sum()),
              'template_baseline_accuracy': float(np.mean(template == truth)),
              'played_as_written': {'samples': int(exact.sum()), 'accuracy': float(np.mean((predicted == truth)[exact])),
                                    'template_baseline_accuracy': float(np.mean((template == truth)[exact]))},
              'played_differently': {'samples': int((~exact).sum()), 'accuracy': float(np.mean((predicted == truth)[~exact])),
                                     'template_baseline_accuracy': float(np.mean((template == truth)[~exact]))},
              'class_counts': dict(zip(LABELS, counts.tolist())),
              'accuracy_by_player': {p: float(np.mean(predicted[players == p] == truth[players == p])) for p in sorted(set(players))},
              'labels': LABELS, 'macro_f1_classes': [LABELS[i] for i in np.flatnonzero(counts)]}
    (args.models / 'guitarset.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('samples', 'accuracy', 'macro_f1', 'majority_class_accuracy', 'template_baseline_accuracy')}))


if __name__ == '__main__':
    main()
