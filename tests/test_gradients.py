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
# | File    : test_gradients.py        |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 24/11/2026 12:46:36      |
# | Updated : 24/11/2026 12:46:36      |
# | END HEADER                         |
# +------------------------------------+

import numpy as np
import pytest
from src.neural_network.losses import (
	categorical_cross_entropy,
	focal_loss,
	huber_loss,
	label_smoothing_cross_entropy,
	mse_loss,
)
from src.neural_network.network import Network


def _numerical_gradient_check(net: Network, X: np.ndarray, y: np.ndarray, loss_fn, eps: float = 1e-6) -> float:
	"""Compare les gradients analytiques (dW et db) aux gradients numériques par différences finies."""
	preds = net.forward(X)
	net.backward(preds, y)

	max_rel_error = 0.0
	for layer in net.layers:
		analytic_dW = layer.dW.copy()
		analytic_db = layer.db.copy()

		# 1. Vérification des poids W
		for i in range(layer.W.shape[0]):
			for j in range(layer.W.shape[1]):
				orig = layer.W[i, j]

				layer.W[i, j] = orig + eps
				loss_plus = loss_fn(net.forward(X), y)

				layer.W[i, j] = orig - eps
				loss_minus = loss_fn(net.forward(X), y)

				layer.W[i, j] = orig
				num_grad = (loss_plus - loss_minus) / (2.0 * eps)
				ana_grad = analytic_dW[i, j]

				denom = max(abs(num_grad) + abs(ana_grad), 1e-12)
				rel_error = abs(num_grad - ana_grad) / denom
				max_rel_error = max(max_rel_error, rel_error)

		# 2. Vérification des biais b
		for i in range(layer.b.shape[0]):
			orig = layer.b[i]

			layer.b[i] = orig + eps
			loss_plus = loss_fn(net.forward(X), y)

			layer.b[i] = orig - eps
			loss_minus = loss_fn(net.forward(X), y)

			layer.b[i] = orig
			num_grad = (loss_plus - loss_minus) / (2.0 * eps)
			ana_grad = analytic_db[i]

			denom = max(abs(num_grad) + abs(ana_grad), 1e-12)
			rel_error = abs(num_grad - ana_grad) / denom
			max_rel_error = max(max_rel_error, rel_error)

	return max_rel_error


@pytest.mark.parametrize(
	"loss_name, loss_fn",
	[
		("categoricalCrossentropy", categorical_cross_entropy),
		("labelSmoothingCrossentropy", label_smoothing_cross_entropy),
		("focal", focal_loss),
	],
)
def test_gradients_classification_losses(loss_name: str, loss_fn):
	rng = np.random.default_rng(123)
	X = rng.normal(size=(5, 6))
	y = np.eye(3)[np.array([0, 2, 1, 0, 1])]

	net = Network([6, 5, 3], ["tanh", "softmax"], seed=123)
	net.loss = loss_name

	rel_err = _numerical_gradient_check(net, X, y, loss_fn)
	assert rel_err < 1e-7, f"[{loss_name}] Erreur relative trop élevée : {rel_err}"


@pytest.mark.parametrize(
	"loss_name, loss_fn",
	[
		("mse", mse_loss),
		("huber", huber_loss),
	],
)
def test_gradients_regression_dqn_losses(loss_name: str, loss_fn):
	rng = np.random.default_rng(456)
	# Échelle * 2.0 pour tester à la fois la zone quadratique (|err| <= 1) et linéaire (|err| > 1) de Huber
	X = rng.normal(size=(5, 6)) * 2.0
	y = rng.normal(size=(5, 4)) * 2.0

	net = Network([6, 5, 4], ["sigmoid", "linear"], seed=456)
	net.loss = loss_name

	rel_err = _numerical_gradient_check(net, X, y, loss_fn)
	assert rel_err < 1e-7, f"[{loss_name}] Erreur relative trop élevée : {rel_err}"