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
# | File    : test_layers.py           |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 24/11/2026 12:46:24      |
# | Updated : 24/11/2026 12:46:24      |
# | END HEADER                         |
# +------------------------------------+

import numpy as np
from src.neural_network.activations import softmax
from src.neural_network.network import Network
from src.neural_network.optimizers import Adam


def test_softmax_numerical_stability():
	z = np.array([[1000.0, 1001.0, 999.0]])
	probs = softmax(z)
	assert np.isfinite(probs).all()
	assert np.isclose(np.sum(probs), 1.0)


def test_network_3d_input_and_save_load(tmp_path):
	X = np.random.default_rng(0).normal(size=(8, 48, 13))
	net = Network([48 * 13, 128, 64, 3], ["relu", "relu", "softmax"], seed=42)
	out = net.predict(X)
	assert out.shape == (8, 3)
	assert np.allclose(np.sum(out, axis=1), 1.0)

	save_path = tmp_path / "model.npy"
	net.save(save_path)
	loaded = Network.load(save_path)
	np.testing.assert_allclose(out, loaded.predict(X))


def test_adam_decreases_loss():
	rng = np.random.default_rng(7)
	X = rng.normal(size=(32, 10))
	y = np.eye(3)[rng.integers(0, 3, size=32)]

	net = Network([10, 16, 3], ["tanh", "softmax"], seed=7)
	opt = Adam(net.layers, lr=0.01)

	from src.neural_network.losses import categorical_cross_entropy
	loss_before = categorical_cross_entropy(net.predict(X), y)
	for _ in range(30):
		preds = net.forward(X)
		net.backward(preds, y)
		opt.step()
	loss_after = categorical_cross_entropy(net.predict(X), y)
	assert loss_after < loss_before
