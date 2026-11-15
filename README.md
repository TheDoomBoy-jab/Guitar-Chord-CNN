# Guitar chord recognition

An eight-class audio-classification experiment with STFT/log-mel features and a TensorFlow CNN. The executable training path is `train_evaluate.py`; the notebook is historical exploration.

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
