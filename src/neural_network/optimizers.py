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
# | File    : optimizers.py            |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 24/11/2026 12:45:45      |
# | Updated : 24/11/2026 12:45:45      |
# | END HEADER                         |
# +------------------------------------+

import numpy as np

class SGD:
	def __init__(self, layers, lr: float = 0.01, momentum: float = 0.0):
		self.layers = layers
		self.lr = lr
		self.momentum = momentum
		self.vW = [np.zeros_like(l.W) for l in layers]
		self.vb = [np.zeros_like(l.b) for l in layers]

	def step(self) -> None:
		for i, layer in enumerate(self.layers):
			if self.momentum > 0.0:
				self.vW[i] = self.momentum * self.vW[i] - self.lr * layer.dW
				self.vb[i] = self.momentum * self.vb[i] - self.lr * layer.db
				layer.W += self.vW[i]
				layer.b += self.vb[i]
			else:
				layer.W -= self.lr * layer.dW
				layer.b -= self.lr * layer.db


class RMSprop:
	"""Optimiseur adaptatif sans inertie, particulièrement stable pour le DQN."""

	def __init__(self, layers, lr: float = 0.0005, alpha: float = 0.99, eps: float = 1e-8):
		self.layers = layers
		self.lr = lr
		self.alpha = alpha
		self.eps = eps
		self.sq_W = [np.zeros_like(l.W) for l in layers]
		self.sq_b = [np.zeros_like(l.b) for l in layers]

	def step(self) -> None:
		for i, layer in enumerate(self.layers):
			self.sq_W[i] = self.alpha * self.sq_W[i] + (1.0 - self.alpha) * (layer.dW ** 2)
			self.sq_b[i] = self.alpha * self.sq_b[i] + (1.0 - self.alpha) * (layer.db ** 2)

			layer.W -= self.lr * layer.dW / (np.sqrt(self.sq_W[i]) + self.eps)
			layer.b -= self.lr * layer.db / (np.sqrt(self.sq_b[i]) + self.eps)


class Adam:
	def __init__(self, layers, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
		self.layers = layers
		self.lr = lr
		self.beta1 = beta1
		self.beta2 = beta2
		self.eps = eps
		self.t = 0

		self.mW = [np.zeros_like(l.W) for l in layers]
		self.vW = [np.zeros_like(l.W) for l in layers]
		self.mb = [np.zeros_like(l.b) for l in layers]
		self.vb = [np.zeros_like(l.b) for l in layers]

	def step(self) -> None:
		self.t += 1
		for i, layer in enumerate(self.layers):
			self.mW[i] = self.beta1 * self.mW[i] + (1.0 - self.beta1) * layer.dW
			self.mb[i] = self.beta1 * self.mb[i] + (1.0 - self.beta1) * layer.db

			self.vW[i] = self.beta2 * self.vW[i] + (1.0 - self.beta2) * (layer.dW ** 2)
			self.vb[i] = self.beta2 * self.vb[i] + (1.0 - self.beta2) * (layer.db ** 2)

			mW_hat = self.mW[i] / (1.0 - self.beta1 ** self.t)
			mb_hat = self.mb[i] / (1.0 - self.beta1 ** self.t)
			vW_hat = self.vW[i] / (1.0 - self.beta2 ** self.t)
			vb_hat = self.vb[i] / (1.0 - self.beta2 ** self.t)

			layer.W -= self.lr * mW_hat / (np.sqrt(vW_hat) + self.eps)
			layer.b -= self.lr * mb_hat / (np.sqrt(vb_hat) + self.eps)


class AdamW(Adam):
	"""Adam avec découplage du Weight Decay (régularisation L2 directe sur les poids)."""

	def __init__(
		self,
		layers,
		lr: float = 0.001,
		beta1: float = 0.9,
		beta2: float = 0.999,
		eps: float = 1e-8,
		weight_decay: float = 0.01,
	):
		super().__init__(layers, lr=lr, beta1=beta1, beta2=beta2, eps=eps)
		self.weight_decay = weight_decay

	def step(self) -> None:
		# Applique la décroissance des poids avant la mise à jour Adam (on ne régularise pas les biais)
		for layer in self.layers:
			layer.W *= 1.0 - self.lr * self.weight_decay
		super().step()