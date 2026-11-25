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
# | File    : model.py                 |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 23/11/2026 19:31:18      |
# | Updated : 23/11/2026 19:31:18      |
# | END HEADER                         |
# +------------------------------------+


from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SUPERVISED_MODELS_DIR = ROOT_DIR / "models" / "supervised"

SUPERVISED_CONFIG = {
	"seed": 42,
	"window_size": 48,  # 48 bougies de 5m = 4h historique
	"prediction_horizon": 3,  # predict 3 bougies = 15 minutes
	"hidden_layers": [128, 64],  # architecture dense
	"num_classes": 3,  # 0: Baisse (Bearish), 1: Neutre, 2: Hausse (Bullish)
	"learning_rate": 0.0005,
	"batch_size": 256,  # Moins de lots, souvent plus efficace sur CPU
	"epochs": 20,  # Point de départ plus raisonnable pour un premier entraînement
	"patience": 5,  # early stop
	"architecture": "conv_gru",  # "mlp", "gru", "conv_gru" ou "conv"
	"gru_units": 32,  # taille de la mémoire de la GRU
	"conv_filters": 32,  # nombre de filtres Conv1D (si conv_gru / conv)
	"conv_kernel_size": 3,  # taille du noyau temporel Conv1D
	"target_mode": "triple_barrier",  # "triple_barrier", "atr" ou "return"
	"atr_multiplier": None,  # None = calibration auto sur train, sinon float (ex: 1.0)
	"confidence_threshold": 0.50,  # seuil de confiance par défaut pour le mini-backtest
	"max_grad_norm": 1.0,  # clipping de gradient pour stabiliser Conv1D -> GRU
	"dtype": "float32",  # float32 = 2x plus rapide et 2x moins de RAM que float64
	"train_eval_samples": 5000,  # échantillon de suivi train par epoch (pas la taille utilisée pour apprendre)
}
