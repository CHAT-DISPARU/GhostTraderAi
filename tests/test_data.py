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
# | File    : test_data.py             |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 23/11/2026 21:29:19      |
# | Updated : 23/11/2026 21:29:19      |
# | END HEADER                         |
# +------------------------------------+

import numpy as np
from config.data import TRAIN_RATIO, VAL_RATIO, TEST_RATIO, SYMBOL, INTERVAL
from config.model import SUPERVISED_CONFIG
from config.rl import DQN_CONFIG
from config.simulator import SIMULATOR_CONFIG
from src.utils.seed import set_seed


def test_split_ratios_sum_to_one():
	"""verif que le decoup couvre toute les donn ca sert a rien"""
	total = TRAIN_RATIO + VAL_RATIO + TEST_RATIO
	assert np.isclose(total, 1.0), f"La somme des ratios vaut {total} au lieu de 1.0"


def test_configs_loaded():
	"""verif que les truc principale sont coherent"""
	assert SYMBOL == "BTCUSDT"
	assert INTERVAL == "5m"
	assert SUPERVISED_CONFIG["num_classes"] == 3
	assert DQN_CONFIG["num_actions"] == 4
	assert SIMULATOR_CONFIG["initial_balance"] > 0


def test_seed_reproducibility():
	"""verif que le random produit la meme chose aussi inutile mais bon"""
	set_seed(42)
	draw_1 = np.random.randn(5)

	set_seed(42)
	draw_2 = np.random.randn(5)

	assert np.array_equal(draw_1, draw_2)
