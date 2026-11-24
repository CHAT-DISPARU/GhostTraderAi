# +------------------------------------+
# | CHAT-DISPARU // HEADER             |
# |       _---~~(~~-_.                 |
# |     _{        )   )                |
# |   ,   ) -~~- ( ,-' )_              |
# |  (  `-,_..`., )-- '_,)             |
# | ( ` _)  (  -~( -_ `,  }            |
# | (_-  _  ~_-~~~~`,  ,' )            |
# |   `~ -^(    __;-,((()))            |
# |         ~~~~ {_ -_(())             |
# |                `\  }               |
# |                  { }               |
# |                                    |
# | File    : test_supervised.py       |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 24/11/2026 14:44:32      |
# | Updated : 24/11/2026 14:44:32      |
# | END HEADER                         |
# +------------------------------------+

import numpy as np
import pandas as pd
from src.neural_network.optimizers import Adam
from src.preprocessing.dataset import prepare_supervised_datasets
from src.supervised.labels import calibrate_thresholds, compute_future_returns, generate_labels
from src.supervised.model import SupervisedMarketModel
from src.supervised.predictor import MarketPredictor


def _make_synthetic_klines(n_rows: int = 400, seed: int = 42) -> pd.DataFrame:
	rng = np.random.default_rng(seed)
	timestamps = np.arange(n_rows, dtype=np.int64) * 300_000 + 1_704_067_200_000
	returns = rng.normal(0.0, 0.002, size=n_rows)
	close = 40000.0 * np.cumprod(1.0 + returns)
	open_ = np.roll(close, 1)
	open_[0] = 40000.0
	high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0, 0.001, size=n_rows))
	low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0, 0.001, size=n_rows))
	volume = rng.uniform(10.0, 100.0, size=n_rows)

	return pd.DataFrame({
		"timestamp": timestamps,
		"open": open_,
		"high": high,
		"low": low,
		"close": close,
		"volume": volume,
		"close_time": timestamps + 299_999,
		"quote_volume": volume * close,
		"trades": rng.integers(50, 500, size=n_rows),
	})


def test_labels_no_future_leakage():
	df = pd.DataFrame({"close": [100.0, 101.0, 102.0, 105.0, 95.0, 96.0]})
	rets = compute_future_returns(df, horizon=2)

	# t=0 : (102 - 100) / 100 = 0.02
	assert np.isclose(rets.iloc[0], 0.02)
	# Les 2 dernières lignes n'ont pas de futur connu -> NaN
	assert pd.isna(rets.iloc[-1]) and pd.isna(rets.iloc[-2])

	low_t, high_t = calibrate_thresholds(rets)
	labels = generate_labels(rets, low_t, high_t)
	assert set(np.unique(labels)).issubset({0, 1, 2})


def test_supervised_end_to_end_and_predictor(tmp_path):
	raw_df = _make_synthetic_klines(n_rows=450)
	data = prepare_supervised_datasets(raw_df, window_size=12, horizon=3)

	X_train, y_train_oh = data["X_train"], data["y_train_onehot"]
	X_val, y_val_oh = data["X_val"], data["y_val_onehot"]
	n_features = X_train.shape[2]

	model = SupervisedMarketModel(window_size=12, n_features=n_features, hidden_layers=[16, 8], seed=42)
	model.thresholds = data["thresholds"]
	model.feature_columns = data["feature_columns"]

	opt = Adam(model.network.layers, lr=0.005)
	history = model.fit(X_train, y_train_oh, X_val, y_val_oh, optimizer=opt, epochs=3, batch_size=16)
	assert len(history["loss"]) == 3

	model_path = tmp_path / "sup_model.npy"
	scaler_path = tmp_path / "sup_scaler.json"
	model.save(model_path)
	data["scaler"].save(scaler_path)

	predictor = MarketPredictor.from_files(model_path, scaler_path)
	out = predictor.predict_window(X_val[0], is_scaled=True)

	assert set(out.keys()) == {"bearish", "neutral", "bullish"}
	assert np.isclose(sum(out.values()), 1.0)
	assert all(0.0 <= v <= 1.0 for v in out.values())
