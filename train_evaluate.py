"""Train on real WAVs with recording-source-disjoint train/validation/test splits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import tensorflow as tf


def source_group(path):
    # Remove chord prefix and recording number, then use the source/performer suffix.
    name = re.sub(r'[_-]+\d+\.*$', '', path.stem[len(path.parent.name)+1:])
    return name.split('_')[-1].lower()


def features(path):
    rate, audio = wavfile.read(path)
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype('float32') / max(abs(np.iinfo(audio.dtype).min), np.iinfo(audio.dtype).max)
    else:
        audio = audio.astype('float32')
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if rate != 16000:
        import math
        divisor = math.gcd(rate, 16000)
        audio = resample_poly(audio, 16000 // divisor, rate // divisor)
    audio = np.pad(audio[:48000], (0, max(0, 48000-len(audio))))
    spec = tf.abs(tf.signal.stft(audio, 512, 256))
    mel = tf.signal.linear_to_mel_weight_matrix(64, 257, 16000, 50, 7900)
    spec = tf.math.log(tf.matmul(spec, mel) + 1e-6)
    spec = (spec - tf.reduce_mean(spec)) / (tf.math.reduce_std(spec) + 1e-6)
    return tf.image.resize(spec[..., None], (64,64)).numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--output', type=Path, default=Path('results/source_holdout'))
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    tf.keras.utils.set_random_seed(args.seed)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    files = sorted(args.data.glob('*/*.wav')); labels = sorted({f.parent.name for f in files})
    groups = sorted({source_group(f) for f in files})
    if len(groups) < 3:
        raise ValueError('Need at least three recording-source groups')
    rng = np.random.default_rng(args.seed); rng.shuffle(groups)
    partitions = {'test': groups[:1], 'validation': groups[1:2], 'train': groups[2:]}
    arrays = {}; manifest = {}
    for subset, sources in partitions.items():
        selected = [f for f in files if source_group(f) in sources]
        if {f.parent.name for f in selected} != set(labels):
            raise ValueError(f'{subset} does not contain every chord')
        arrays[subset] = (np.stack([features(f) for f in selected]), np.array([labels.index(f.parent.name) for f in selected]))
        manifest[subset] = [{'file': str(f.relative_to(args.data)), 'source': source_group(f), 'sha256': hashlib.sha256(f.read_bytes()).hexdigest()} for f in selected]
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'split.json').write_text(json.dumps(manifest,indent=2))
    model = tf.keras.Sequential([tf.keras.Input((64,64,1)),tf.keras.layers.Conv2D(16,3,activation='relu'),tf.keras.layers.MaxPool2D(),tf.keras.layers.Conv2D(32,3,activation='relu'),tf.keras.layers.MaxPool2D(),tf.keras.layers.Flatten(),tf.keras.layers.Dense(64,activation='relu'),tf.keras.layers.Dropout(.2),tf.keras.layers.Dense(len(labels),activation='softmax')])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),loss='sparse_categorical_crossentropy')
    def predict(X):
        return np.concatenate([model(X[i:i+16],training=False).numpy() for i in range(0,len(X),16)])
    best = float('inf'); history = []; start = time.monotonic()
    X,y = arrays['train']; vx,vy = arrays['validation']
    for epoch in range(args.epochs):
        losses=[]
        for indices in np.array_split(rng.permutation(len(y)),int(np.ceil(len(y)/16))):
            losses.append(float(model.train_on_batch(X[indices],y[indices])))
        prob=predict(vx); loss=float(-np.log(np.maximum(prob[np.arange(len(vy)),vy],1e-9)).mean())
        record={'epoch':epoch+1,'training_loss':float(np.mean(losses)),'validation_loss':loss,'validation_accuracy':float((prob.argmax(1)==vy).mean())};history.append(record);print(json.dumps(record),flush=True)
        if loss < best:
            best=loss;model.save_weights(args.output/'best.weights.h5')
    model.load_weights(args.output/'best.weights.h5')
    X,y=arrays['test']; prob=predict(X);pred=prob.argmax(1)
    confusion=np.zeros((len(labels),len(labels)),dtype=int)
    np.add.at(confusion,(y,pred),1)
    f1=[]
    for i in range(len(labels)):
        tp=confusion[i,i];denom=confusion[i].sum()+confusion[:,i].sum();f1.append(float(2*tp/denom) if denom else 0.)
    model.save(args.output/'model.keras')
    loaded=tf.keras.models.load_model(args.output/'model.keras')
    np.testing.assert_allclose(loaded(X[:1]).numpy(),model(X[:1]).numpy(),atol=1e-6)
    metrics={'seed':args.seed,'epochs':args.epochs,'labels':labels,'groups':partitions,'counts':{k:len(v[1]) for k,v in arrays.items()},'test_accuracy':float((pred==y).mean()),'test_macro_f1':float(np.mean(f1)),'confusion_matrix':confusion.tolist(),'history':history,'seconds':time.monotonic()-start,'checkpoint_reload_verified':True,'note':'Source-disjoint evaluation of this dataset; no augmentation used, compact CNN differs from historical notebook'}
    (args.output/'metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps({k:metrics[k] for k in ('test_accuracy','test_macro_f1','counts')}),flush=True)

if __name__=='__main__':main()
