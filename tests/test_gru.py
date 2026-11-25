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
# | File    : test_gru.py              |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 25/11/2026 13:03:24      |
# | Updated : 25/11/2026 13:03:24      |
# | END HEADER                         |
# +------------------------------------+

import numpy as np
from src.neural_network.gru import GRU
from src.neural_network.layer import Layer
from src.neural_network.optimizers import Adam


def _loss_and_dh(h: np.ndarray, target: np.ndarray):
	"""Loss simple (0.5 * erreur^2 moyennée sur le batch) et son gradient par rapport à h."""
	return 0.5 * np.mean(np.sum((h - target) ** 2, axis=1)), (h - target)


def test_gru_shapes_and_dtype():
	for dtype in (np.float64, np.float32):
		gru = GRU(n_in=5, n_hidden=7, rng=np.random.default_rng(0), dtype=dtype)
		X = np.random.default_rng(1).normal(size=(4, 9, 5)).astype(dtype)
		h = gru.forward(X)
		assert h.shape == (4, 7) and h.dtype == dtype
		dX = gru.backward(np.ones_like(h))
		assert dX.shape == X.shape and dX.dtype == dtype
		assert gru.dW.shape == gru.W.shape and gru.dW.dtype == dtype
		assert gru.db.shape == gru.b.shape


def test_gru_gradients_match_numerical():
	"""Gradients analytiques (BPTT) vs différences finies : W (entrée + récurrent), b et X."""
	rng = np.random.default_rng(7)
	N, T, D, H = 3, 5, 4, 3
	gru = GRU(D, H, rng=rng)
	gru.W += rng.normal(scale=0.3, size=gru.W.shape)  # biais/poids non triviaux
	gru.b += rng.normal(scale=0.3, size=gru.b.shape)
	X = rng.normal(size=(N, T, D))
	target = rng.normal(size=(N, H))

	_, dh = _loss_and_dh(gru.forward(X), target)
	dX = gru.backward(dh)
	ana_dW, ana_db, ana_dX = gru.dW.copy(), gru.db.copy(), dX / N  # dX n'est pas divisé par N dans backward

	def loss():
		return _loss_and_dh(gru.forward(X), target)[0]

	eps, worst = 1e-6, 0.0

	def rel(a, b):
		return abs(a - b) / max(abs(a) + abs(b), 1e-12)

	for arr, ana in ((gru.W, ana_dW), (gru.b, ana_db), (X, ana_dX)):
		for idx in np.ndindex(arr.shape):
			orig = arr[idx]
			arr[idx] = orig + eps
			lp = loss()
			arr[idx] = orig - eps
			lm = loss()
			arr[idx] = orig
			worst = max(worst, rel((lp - lm) / (2 * eps), ana[idx]))
	assert worst < 1e-6, f"Erreur relative max trop élevée : {worst}"


def test_gru_learns_a_memory_task():
	"""Tâche-jouet qui exige de la mémoire : la somme de la feature 0 sur toute la fenêtre est-elle > 0 ?"""
	rng = np.random.default_rng(3)
	N, T, D, H = 600, 12, 3, 16
	X = rng.normal(size=(N, T, D))
	labels = (X[:, :, 0].sum(axis=1) > 0).astype(int)
	Y = np.eye(2)[labels]

	gru = GRU(D, H, rng=rng)
	head = Layer(H, 2, activation="softmax", rng=rng)
	opt = Adam([gru, head], lr=0.01)  # les optimiseurs existants marchent tels quels avec la GRU

	for _ in range(60):
		for i in range(0, N, 50):
			xb, yb = X[i : i + 50], Y[i : i + 50]
			p = head.forward(gru.forward(xb))
			gru.backward(head.backward(p - yb))
			opt.step()
	acc = np.mean(np.argmax(head.forward(gru.forward(X, training=False)), axis=1) == labels)
	assert acc > 0.9, f"La GRU n'apprend pas la tâche-jouet (acc={acc:.2f})"
