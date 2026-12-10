"""Market simulation using the authors' frozen generators and calibration."""
import hashlib
import pickle

import numpy as np
import pandas as pd


class MarketGenerator:
    def __init__(self, data, training):
        import tensorflow as tf

        self.models = []
        self.factor_ids = []
        for cluster in range(1, 4):
            directory, = (data / 'generators').glob(f'*cluster_{cluster}/trained_generator')
            model = tf.saved_model.load(str(directory))
            self.models.append(model.signatures['serving_default'])
            header = pd.read_csv(data / f'Cluster_{cluster}.csv', nrows=0, index_col=0)
            self.factor_ids.append(header.columns.astype(int).to_numpy())
        factor_ids = np.concatenate(self.factor_ids)
        n = len(factor_ids)
        np.testing.assert_array_equal(np.sort(factor_ids), np.arange(n))
        self.factor_vol = np.sqrt(np.load(data / 'eigenvalues.npy')[:n])
        self.loadings = np.load(data / 'eigenvectors.npy')[:, :n]
        self.mean = training.mean().to_numpy()
        self.vol = training.std().to_numpy()
        blob = (data / 'residuals_params/residuals_params.pkl').read_bytes()
        if hashlib.sha256(blob).hexdigest() != '4435323dffb5113122402418ba8612a1976d952e011c1fa7af2fbc277de323e8':
            raise ValueError('Unexpected residual calibration file')
        params = pickle.loads(blob)
        self.df, self.location, self.scale = np.array([params[c] for c in training]).T

    def simulate_batch(self, days, paths, rng):
        # Calibrate simulated moments across ten consecutive paths as in the
        # reference. Chunk inference with 62 days of overlap to bound memory.
        import tensorflow as tf

        total = days * paths
        factors = np.empty((total, len(self.factor_vol)))
        for ids, model in zip(self.factor_ids, self.models):
            noise = rng.standard_normal((len(ids), 1, total + 62, 3), dtype=np.float32)
            for t in range(0, total, days):
                batch = tf.convert_to_tensor(noise[:, :, t:t+days+62, :])
                output, = model(batch).values()
                factors[t:t+days, ids] = output.numpy().reshape(len(ids), days).T
        factors -= factors.mean(axis=0)
        factors *= self.factor_vol / factors.std(axis=0)
        assets = np.einsum('tk,ik->ti', factors, self.loadings)
        for t in range(0, total, days):
            residuals = rng.standard_t(self.df, size=(days, len(self.df)))
            assets[t:t+days] += self.location + self.scale * residuals
        assets -= assets.mean(axis=0)
        assets *= self.vol / assets.std(axis=0, ddof=1)
        assets += self.mean
        if not np.isfinite(assets).all():
            raise ValueError('Invalid simulated simple return')
        return assets.reshape(paths, days, -1)
