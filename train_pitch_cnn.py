"""Pitch-aware chord CNN: cross-validate on development sources, then test once.

The recording is reduced to a constant-Q style spectrum (36 bins per octave) and
folded into a pitch-class x octave map. The network applies one shared filter to
all twelve roots, so a chord shape learned at one root applies at every other, and
training transposes recordings to random roots.

    python train_pitch_cnn.py --mode cv      # leave-one-source-out, never reads the test source
    python train_pitch_cnn.py --mode final   # fit on all development sources, score the test source
"""
import argparse
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import tensorflow as tf

from train_evaluate import source_group

RATE = 16000
WINDOW, HOP = 8192, 1600
BINS_PER_OCTAVE, OCTAVES = 36, 5
BINS = BINS_PER_OCTAVE * OCTAVES
FREQUENCIES = 55 * 2 ** (np.arange(BINS) / BINS_PER_OCTAVE)  # A1 upwards
# Root in semitones above A, and quality (0 major, 1 minor, 2 diminished).
CHORDS = {'Am': (0, 1), 'Bb': (1, 0), 'Bdim': (2, 2), 'C': (3, 0),
          'Dm': (5, 1), 'Em': (7, 1), 'F': (8, 0), 'G': (10, 0)}
LABELS = sorted(CHORDS)
CLASS_INDEX = np.array([CHORDS[label][0] * 3 + CHORDS[label][1] for label in LABELS])
TEST_SOURCE = 'jo'


def load_audio(path):
    rate, audio = wavfile.read(path)
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype('float32') / -float(np.iinfo(audio.dtype).min)
    audio = audio.astype('float32')
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    divisor = math.gcd(rate, RATE)
    return resample_poly(audio, RATE // divisor, rate // divisor) if rate != RATE else audio


def _filterbank():
    frequencies = np.fft.rfftfreq(4 * WINDOW, 1 / RATE)
    distance = np.log2(np.maximum(frequencies, 1))[None] - np.log2(FREQUENCIES)[:, None]
    weights = np.exp(-.5 * (distance * BINS_PER_OCTAVE / .6) ** 2)
    return weights / weights.sum(axis=1, keepdims=True)


FILTERBANK = _filterbank()


def spectrum(audio):
    """Square-root compressed magnitude, frames x log-frequency bins."""
    audio = np.pad(audio, (0, max(0, WINDOW - len(audio))))
    frames = np.stack([audio[i:i + WINDOW] for i in range(0, len(audio) - WINDOW + 1, HOP)])
    magnitude = np.abs(np.fft.rfft(frames * np.hanning(WINDOW), 4 * WINDOW))
    return np.sqrt(magnitude @ FILTERBANK.T)


def fold(bins):
    """Log-frequency bins to a pitch-class x octave map, scaled to unit peak."""
    folded = bins.reshape(OCTAVES, BINS_PER_OCTAVE).T
    return (folded / (folded.sum(axis=1).max() + 1e-9)).astype('float32')


def transpose(bins, semitones):
    offset = 3 * semitones
    result = np.zeros_like(bins)
    if offset > 0:
        result[offset:] = bins[:-offset]
    elif offset < 0:
        result[:offset] = bins[-offset:]
    else:
        result[:] = bins
    return result


def augment(frames, label, rng):
    if len(frames) > 6:
        start = rng.integers(0, len(frames) // 3 + 1)
        frames = frames[start:start + rng.integers(max(4, len(frames) // 3), len(frames) + 1)]
    semitones = int(rng.integers(-6, 6))
    bins = transpose(frames.mean(axis=0), semitones)
    tone = np.interp(np.arange(BINS), np.linspace(0, BINS - 1, 6), rng.normal(0, .25, 6))
    bins = bins * np.exp(tone + rng.normal(0, .075, BINS))
    bins = bins + rng.uniform(0, .15) * bins.mean()
    root, quality = CHORDS[LABELS[label]]
    return fold(bins), (root + semitones) % 12 * 3 + quality


def build_model():
    concatenate = tf.keras.ops.concatenate
    inputs = tf.keras.Input((BINS_PER_OCTAVE, OCTAVES))
    x = concatenate([inputs[:, -2:], inputs, inputs[:, :2]], axis=1)
    x = tf.keras.layers.Conv1D(24, 5, activation='relu')(x)
    x = tf.keras.layers.Dropout(.1)(x)
    # Circular, stride of one semitone: the same filter looks at every root.
    x = concatenate([x, x[:, :33]], axis=1)
    x = tf.keras.layers.Conv1D(48, 34, strides=3, activation='relu')(x)
    x = tf.keras.layers.Dropout(.3)(x)
    x = tf.keras.layers.Conv1D(3, 1)(x)
    return tf.keras.Model(inputs, tf.keras.layers.Flatten()(x))


def fit(spectra, labels, sources, seed, steps):
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model()
    schedule = tf.keras.optimizers.schedules.CosineDecay(3e-3, steps)
    optimizer = tf.keras.optimizers.AdamW(schedule, weight_decay=1e-3)
    loss_function = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    @tf.function
    def step(x, y):
        with tf.GradientTape() as tape:
            loss = loss_function(y, model(x, training=True))
        optimizer.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss

    weights = np.array([1 / np.sum(sources == source) for source in sources])  # sources count equally
    weights /= weights.sum()
    for _ in range(steps):
        batch = [augment(spectra[i], labels[i], rng) for i in rng.choice(len(labels), 48, p=weights)]
        step(np.stack([b[0] for b in batch]), np.array([b[1] for b in batch]))
    return model


def predict(models, spectra):
    """Average log-probability over models, restricted to the eight known chords."""
    x = np.stack([fold(s.mean(axis=0)) for s in spectra])
    logits = [tf.gather(model(x, training=False), CLASS_INDEX, axis=1) for model in models]
    return np.mean([tf.nn.log_softmax(l).numpy() for l in logits], axis=0)


def template_predict(spectra):
    """Untrained baseline: match pitch-class energy to ideal root-third-fifth triads."""
    templates = np.zeros((len(LABELS), 12))
    for i, label in enumerate(LABELS):
        root, quality = CHORDS[label]
        for interval in ((0, 4, 7), (0, 3, 7), (0, 3, 6))[quality]:
            templates[i, (root + interval) % 12] = 1
    folded = np.stack([fold(s.mean(axis=0)).sum(axis=1) for s in spectra])
    semitones = folded[:, [[(3 * k - 1) % 36, 3 * k, 3 * k + 1] for k in range(12)]].sum(axis=2)
    return (semitones @ templates.T).argmax(axis=1)


def scores(truth, predicted, classes=range(len(LABELS))):
    confusion = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    np.add.at(confusion, (truth, predicted), 1)
    f1 = [2 * confusion[i, i] / max(confusion[i].sum() + confusion[:, i].sum(), 1) for i in classes]
    return {'samples': len(truth), 'accuracy': float(np.mean(truth == predicted)),
            'macro_f1': float(np.mean(f1)), 'confusion_matrix': confusion.tolist()}


def load_set(files):
    return ([spectrum(load_audio(f)) for f in files],
            np.array([LABELS.index(f.parent.name) for f in files]),
            np.array([source_group(f) for f in files]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('results/pitch_cnn'))
    parser.add_argument('--mode', choices=['cv', 'final'], required=True)
    parser.add_argument('--steps', type=int, default=700)
    parser.add_argument('--seeds', type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    files = sorted(args.data.glob('*/*.wav'))
    development = [f for f in files if source_group(f) != TEST_SOURCE]
    spectra, labels, sources = load_set(development)
    start = time.monotonic()
    if args.mode == 'cv':
        predicted = np.zeros(len(labels), dtype=int)
        by_source = {}
        for source in sorted(set(sources)):
            held = sources == source
            models = [fit([s for s, h in zip(spectra, held) if not h], labels[~held], sources[~held], seed, args.steps)
                      for seed in range(args.seeds)]
            predicted[held] = predict(models, [s for s, h in zip(spectra, held) if h]).argmax(axis=1)
            by_source[source] = float(np.mean(predicted[held] == labels[held]))
            print(source, by_source[source], flush=True)
        result = {'protocol': 'leave-one-source-out over development sources; test source not read',
                  **scores(labels, predicted), 'accuracy_by_source': by_source,
                  'template_baseline_accuracy': float(np.mean(template_predict(spectra) == labels))}
        name = 'cross_validation.json'
    else:
        models = [fit(spectra, labels, sources, seed, args.steps) for seed in range(args.seeds)]
        for seed, model in enumerate(models):
            model.save(args.output / f'model_{seed}.keras')
        test_files = [f for f in files if source_group(f) == TEST_SOURCE]
        test_spectra, test_labels, _ = load_set(test_files)
        log_probabilities = predict(models, test_spectra)
        reloaded = [tf.keras.models.load_model(args.output / f'model_{seed}.keras') for seed in range(args.seeds)]
        np.testing.assert_allclose(predict(reloaded, test_spectra), log_probabilities, atol=1e-5)
        predicted = log_probabilities.argmax(axis=1)
        result = {'protocol': 'fit on all development sources with settings fixed by cross-validation',
                  'test_source': TEST_SOURCE, 'development_sources': sorted(set(sources)),
                  'development_samples': len(labels), **scores(test_labels, predicted),
                  'template_baseline_accuracy': float(np.mean(template_predict(test_spectra) == test_labels)),
                  'errors': [{'file': str(f.relative_to(args.data)), 'predicted': LABELS[p]}
                             for f, t, p in zip(test_files, test_labels, predicted) if t != p],
                  'checkpoint_reload_verified': True}
        name = 'test.json'
    result.update(labels=LABELS, steps=args.steps, seeds=args.seeds, tensorflow=tf.__version__,
                  seconds=round(time.monotonic() - start, 1))
    (args.output / name).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('samples', 'accuracy', 'macro_f1')}))


if __name__ == '__main__':
    main()
