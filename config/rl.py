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
# | File    : rl.py                    |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 23/11/2026 21:27:54      |
# | Updated : 23/11/2026 21:27:54      |
# | END HEADER                         |
# +------------------------------------+

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DQN_MODELS_DIR = ROOT_DIR / "models" / "dqn"

DQN_CONFIG = {
	"seed": 42,
	"hidden_layers": [128, 64],
	"num_actions": 4,# 0: HOLD, 1: LONG, 2: SHORT, 3: CLOSE
	"learning_rate": 0.0001,
	"gamma": 0.99,# Facteur d'actualisation (discount factor) poid accorde aux recompense futur par rapport au gain immedia valorise la renta
	"batch_size": 64,
	"replay_buffer_size": 50000,#memoire circulaoire 50k dernieres transition 
	"target_update_frequency": 1000, # Fréquence de copie vers le Target Network
	"epsilon_start": 1.0,# 100% exploration au début
	"epsilon_end": 0.05,# 5% exploration minimum
	"epsilon_decay": 0.9995, #chaque pas epsilon est multiplie par 0.9995 jusqu a atteindre 0.05
	"episodes": 100,
	"risk_penalty_lambda": 0.1,# Coefficient lambda de la fonction de récompense penalise la prise de risque
}