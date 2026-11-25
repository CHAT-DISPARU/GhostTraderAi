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
# | File    : gru.py                   |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 25/11/2026 15:00:09      |
# | Updated : 25/11/2026 15:00:09      |
# | END HEADER                         |
# +------------------------------------+

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
	"""Sigmoïde stable (clip à ±30 : exp(30) passe encore en float32, exp(500) non)."""
	x = np.clip(x, -30.0, 30.0)
	return 1.0 / (1.0 + np.exp(-x))


class GRU:
	"""
	Couche récurrente GRU (Gated Recurrent Unit), forward + rétropropagation dans le temps (BPTT) à la main.

	Entrée  : X de forme (N, T, D)  -> N fenêtres, T pas de temps (bougies), D features par bougie.
	Sortie  : h_T de forme (N, H)   -> le dernier état caché, résumé de toute la fenêtre.
	"""

	def __init__(self, n_in: int, n_hidden: int, rng: np.random.Generator | None = None, dtype=np.float64):
		rng = rng if rng is not None else np.random.default_rng()
		D, H = n_in, n_hidden

		self.n_in = D
		self.n_out = H
		self.activation = "gru"
		self.dtype = np.dtype(dtype)

		limite = np.sqrt(6.0 / (D + H))
		Wx = rng.uniform(-limite, limite, size=(3 * H, D))
		Wh = np.concatenate([self._orthogonal(rng, H) for _ in range(3)], axis=0)

		self.W = np.concatenate([Wx, Wh], axis=1).astype(self.dtype)
		self.b = np.zeros(3 * H, dtype=self.dtype)

		self.dW: np.ndarray | None = None
		self.db: np.ndarray | None = None
		self._cache: dict | None = None

	@staticmethod
	def _orthogonal(rng: np.random.Generator, size: int) -> np.ndarray:
		q, r = np.linalg.qr(rng.normal(size=(size, size)))
		return q * np.sign(np.diag(r))

	def forward_sequence(self, X: np.ndarray) -> np.ndarray:
		"""Retourne tous les états cachés h_t de forme (N, T, H) (utile pour la visualisation Cerveau)."""
		N, T, D = X.shape
		H = self.n_out
		Wx, Wh = self.W[:, :D], self.W[:, D:]
		Wh_zr, Wh_n = Wh[: 2 * H], Wh[2 * H :]
		XW = (X.reshape(N * T, D) @ Wx.T + self.b).reshape(N, T, 3 * H)
		h = np.zeros((N, H), dtype=self.dtype)
		H_seq = np.empty((N, T, H), dtype=self.dtype)
		for t in range(T):
			g = XW[:, t, :]
			zr = _sigmoid(g[:, : 2 * H] + h @ Wh_zr.T)
			z, r = zr[:, :H], zr[:, H:]
			n = np.tanh(g[:, 2 * H :] + (r * h) @ Wh_n.T)
			h = (1.0 - z) * n + z * h
			H_seq[:, t, :] = h
		return H_seq

	def forward(self, X: np.ndarray, training: bool = True) -> np.ndarray:
		"""training=False : on ne garde pas le cache nécessaire au backward (économise beaucoup de RAM en prédiction)."""
		N, T, D = X.shape
		H = self.n_out
		Wx, Wh = self.W[:, :D], self.W[:, D:]
		Wh_zr, Wh_n = Wh[: 2 * H], Wh[2 * H :]

		XW = (X.reshape(N * T, D) @ Wx.T + self.b).reshape(N, T, 3 * H)

		h = np.zeros((N, H), dtype=self.dtype)
		if training:
			Hprev = np.empty((T, N, H), dtype=self.dtype)
			Z, R, Nn, RH = (np.empty((T, N, H), dtype=self.dtype) for _ in range(4))

		for t in range(T):
			g = XW[:, t, :]
			zr = _sigmoid(g[:, : 2 * H] + h @ Wh_zr.T)
			z, r = zr[:, :H], zr[:, H:]
			rh = r * h
			n = np.tanh(g[:, 2 * H :] + rh @ Wh_n.T)
			if training:
				Hprev[t], Z[t], R[t], Nn[t], RH[t] = h, z, r, n, rh
			h = (1.0 - z) * n + z * h

		self._cache = {"X": X, "Hprev": Hprev, "Z": Z, "R": R, "N": Nn, "RH": RH} if training else None
		return h

	def backward(self, dh: np.ndarray, compute_dx: bool = True) -> np.ndarray | None:
		"""
		dh : gradient de la loss par rapport au dernier état caché h_T, forme (N, H).
		Calcule self.dW / self.db (moyennés sur le batch, comme Layer) et renvoie dX (N, T, D).
		"""
		if self._cache is None:
			raise RuntimeError("backward() impossible : forward() a été appelé avec training=False.")
		c = self._cache
		X, Hprev, Z, R, Nn, RH = c["X"], c["Hprev"], c["Z"], c["R"], c["N"], c["RH"]
		N, T, D = X.shape
		H = self.n_out
		Wx, Wh = self.W[:, :D], self.W[:, D:]
		Wh_zr, Wh_n = Wh[: 2 * H], Wh[2 * H :]

		dG = np.empty((N, T, 3 * H), dtype=self.dtype)
		dWh = np.zeros_like(Wh)

		for t in range(T - 1, -1, -1):
			z, r, n, hp, rh = Z[t], R[t], Nn[t], Hprev[t], RH[t]

			dn = dh * (1.0 - z)
			dz = dh * (hp - n)
			dh_prev = dh * z

			dn_pre = dn * (1.0 - n * n)
			dz_pre = dz * z * (1.0 - z)

			d_rh = dn_pre @ Wh_n
			dr = d_rh * hp
			dh_prev = dh_prev + d_rh * r
			dr_pre = dr * r * (1.0 - r)

			dzr_pre = np.concatenate([dz_pre, dr_pre], axis=1)
			dh_prev = dh_prev + dzr_pre @ Wh_zr

			dWh[: 2 * H] += dzr_pre.T @ hp
			dWh[2 * H :] += dn_pre.T @ rh
			dG[:, t, : 2 * H] = dzr_pre
			dG[:, t, 2 * H :] = dn_pre
			dh = dh_prev

		dG2 = dG.reshape(N * T, 3 * H)
		dWx = dG2.T @ X.reshape(N * T, D)
		self.dW = np.concatenate([dWx, dWh], axis=1) / N
		self.db = dG2.sum(axis=0) / N
		return dG @ Wx if compute_dx else None
