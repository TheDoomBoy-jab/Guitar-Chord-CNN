# Guitar chord recognition

An eight-class audio-classification experiment (Am, Bb, Bdim, C, Dm, Em, F, G) in TensorFlow. The notebooks are historical exploration.

## Current model: pitch-aware CNN

`train_pitch_cnn.py` turns a recording into a log-frequency spectrum with 36 bins per octave and folds it into a pitch-class by octave map. The CNN applies one shared filter to all twelve roots, and training transposes recordings to random roots, so a chord shape learned at one root carries over to the others. Three seeds are averaged.

```sh
pip install -r requirements.txt
python train_pitch_cnn.py --mode cv      # leave-one-source-out; never reads the test source
python train_pitch_cnn.py --mode final   # train on all development sources, score the test source
```

| Evaluation | Recordings | Previous CNN | Untrained triad template | Pitch-aware CNN |
|---|---:|---:|---:|---:|
| Cross-validation, 5 development sources | 224 | not run | 96.0% | 96.4% |
| **Held-out source `jo`** | 96 | 68.75% (macro F1 0.679) | 93.75% | **94.8% (macro F1 0.948)** |
| GuitarSet, all segments | 618 | not run | 83.0% | 85.4% (macro F1 0.844) |

Always guessing one class gives 12.5% on the first two rows and 23.3% on GuitarSet.

How to read these numbers:

- Settings were chosen with leave-one-source-out cross-validation on the five development sources, then frozen before `jo` was scored. The final model also trains on `isabel`, which the previous CNN used for validation.
- Most of the gain comes from the pitch-based input. The untrained template, which matches pitch-class energy to ideal triads, is close behind the CNN.
- `jo` had already been inspected while the previous CNN was developed. [GuitarSet](https://zenodo.org/records/3371780) (CC BY 4.0) is the independent check: six other players strumming from chord sheets, scored against the written chord. It covers seven of the eight classes, because it has no plain B diminished.
- On GuitarSet the model is right on all 352 segments where the player performed exactly the written triad, and on 66.2% of the 266 where they added or dropped notes. The first figure is an easy subset and should not be quoted alone.
- Four of the five `jo` errors are the same guitar's Am heard as Em.

```sh
python evaluate_guitarset.py --annotations annotation.zip --audio audio_mono-mic.zip
```

Results, confusion matrices and per-source scores are in `results/pitch_cnn/`. Trained models are excluded from Git; `--mode final` recreates them in a few minutes on a CPU.

## Previous model: log-mel CNN

```sh
python train_evaluate.py --data data --output results/source_holdout_pitch_preserving --epochs 40
```

Requires TensorFlow (tested 2.21.0), NumPy and SciPy. It reads WAV sample rates, resamples to 16 kHz, averages stereo channels, pads/crops to three seconds and builds log-mel features. Training uses original recordings, without augmentation. Recording-source names are grouped across instruments; training, validation and test groups are disjoint. This is based on file naming, not verified performer identities.

## Actual exploratory result

Seed 42: 192 training recordings, 32 validation recordings and 96 test recordings. Test source is `jo`; validation source is `isabel`. The best checkpoint was selected using validation loss, then evaluated on the held-out test source.

- Test accuracy: 68.75%
- Test macro F1: 0.6791
- Checkpoint reload reproduced predictions.

A previous global-pooling CNN scored 15.6% on the same split; the current CNN preserves frequency position with flattening. This was an exploratory architecture comparison after inspecting test results, so use a new held-out source for a confirmatory claim. It is not the historical notebook's claimed 75% result.

See `results/source_holdout_pitch_preserving/metrics.json`, `split.json` and `confusion.png`. The saved `model.keras` is local and excluded from Git. No blanket accuracy or absence-of-overfitting claim is made.

For notebook augmentation experiments, `split_recordings.py` keeps variants of the same original recording together; holding out recording sources remains preferable.
