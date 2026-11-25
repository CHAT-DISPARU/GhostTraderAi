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
# | File    : test_network_gru.py      |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 25/11/2026 13:09:09      |
# | Updated : 25/11/2026 13:09:09      |
# | END HEADER                         |
# +------------------------------------+

import numpy as np
from src.neural_network.network import Network
from src.neural_network.losses import categorical_cross_entropy
from src.neural_network.optimizers import Adam
from src.preprocessing.dataset import prepare_supervised_datasets
from src.supervised.model import SupervisedMarketModel
from src.supervised.predictor import MarketPredictor
from tests.test_gradients import _numerical_gradient_check
from tests.test_supervised import _make_synthetic_klines


def test_network_gru_gradients_match_numerical():
	"""Gradient de TOUT le réseau GRU -> Dense(tanh) -> softmax, via backward() du Network (couche GRU incluse)."""
	rng = np.random.default_rng(11)
	X = rng.normal(size=(4, 6, 3))  # (N, T, D)
	y = np.eye(3)[np.array([0, 2, 1, 2])]
	net = Network([4, 5, 3], ["tanh", "softmax"], seed=11, gru_in=(3, 4))
	net.loss = "categoricalCrossentropy"
	# eps=1e-4 : avec 1e-6 l'arrondi de la différence finie domine sur les très petits gradients (~1e-5) et fausse le test
	rel_err = _numerical_gradient_check(net, X, y, categorical_cross_entropy, eps=1e-4)
	assert rel_err < 1e-6, f"Erreur relative trop élevée : {rel_err}"


def test_network_gru_without_dense_hidden_layer():
	"""GRU reliée directement au softmax (liste de couches denses vide)."""
	rng = np.random.default_rng(5)
	X = rng.normal(size=(4, 5, 3))
	y = np.eye(3)[np.array([0, 2, 1, 2])]
	net = Network([4, 3], ["softmax"], seed=5, gru_in=(3, 4))
	assert _numerical_gradient_check(net, X, y, categorical_cross_entropy, eps=1e-4) < 1e-6


def test_network_gru_predict_batched_matches_forward_and_rejects_2d():
	net = Network([6, 3], ["softmax"], seed=1, gru_in=(5, 6), dtype=np.float32)
	X = np.random.default_rng(2).normal(size=(50, 8, 5)).astype(np.float32)
	full = net.forward(X)
	chunked = net.predict_batched(X, chunk_size=7)
	assert np.allclose(full, chunked, atol=1e-6)
	assert net.training is True  # l'état est bien restauré après predict_batched
	try:
		net.forward(X.reshape(50, -1))
		raise AssertionError("une entrée 2D aurait dû être refusée")
	except ValueError:
		pass


def test_network_gru_save_load_roundtrip(tmp_path):
	net = Network([6, 4, 3], ["relu", "softmax"], seed=3, gru_in=(5, 6), dtype=np.float32)
	X = np.random.default_rng(4).normal(size=(10, 8, 5)).astype(np.float32)
	before = net.predict_batched(X)
	net.save(tmp_path / "n.npy")
	loaded = Network.load(tmp_path / "n.npy")
	assert loaded.sequence_input and loaded.layers[0].n_in == 5 and loaded.layers[0].n_out == 6
	assert np.allclose(before, loaded.predict_batched(X), atol=1e-6)


def test_supervised_gru_end_to_end_and_predictor(tmp_path):
	raw_df = _make_synthetic_klines(n_rows=450)
	data = prepare_supervised_datasets(raw_df, window_size=12, horizon=3)
	X_train, y_train_oh = data["X_train"], data["y_train_onehot"]
	X_val, y_val_oh = data["X_val"], data["y_val_onehot"]

	model = SupervisedMarketModel(window_size=12, n_features=X_train.shape[2], hidden_layers=[8], seed=42, architecture="gru", gru_units=8)
	model.thresholds = data["thresholds"]
	model.feature_columns = data["feature_columns"]
	history = model.fit(X_train, y_train_oh, X_val, y_val_oh, optimizer=Adam(model.network.layers, lr=0.005), epochs=3, batch_size=16)
	assert len(history["loss"]) == 3 and np.isfinite(history["val_loss"]).all()

	model.save(tmp_path / "gru_model.npy")
	data["scaler"].save(tmp_path / "gru_scaler.json")
	predictor = MarketPredictor.from_files(tmp_path / "gru_model.npy", tmp_path / "gru_scaler.json")
	assert predictor.model.architecture == "gru" and predictor.model.gru_units == 8
	out = predictor.predict_window(X_val[0], is_scaled=True)
	assert np.isclose(sum(out.values()), 1.0)
	# le modèle rechargé donne les mêmes probabilités que l'original
	assert np.allclose(model.predict_proba(X_val[:5]), predictor.model.predict_proba(X_val[:5]), atol=1e-6)


def test_supervised_default_is_still_mlp():
	m = SupervisedMarketModel(window_size=12, n_features=13, seed=1)
	assert m.architecture == "mlp" and not m.network.sequence_input and m.hidden_layers == [128, 64]
