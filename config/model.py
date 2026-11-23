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
	"window_size": 48,#48 bougies de 5m = 4h historique
	"prediction_horizon": 3,#predict 3 bougies = 15 minutes
	"hidden_layers": [128, 64],# architecture
	"num_classes": 3,# 0: Baisse (Bearish), 1: Neutre, 2: Hausse (Bullish)
	"learning_rate": 0.001,
	"batch_size": 64,
	"epochs": 50,
	"patience": 10,# early stop
}
