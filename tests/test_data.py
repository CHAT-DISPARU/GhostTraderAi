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

import pandas as pd
import pytest
from src.data.historical import HistoricalDataFetcher
from src.data.storage import DataStorage


def test_validate_klines_valid():
    df = pd.DataFrame({
        "timestamp": [1704067200000, 1704067500000],
        "open": [42000.0, 42100.0],
        "high": [42200.0, 42300.0],
        "low": [41900.0, 42050.0],
        "close": [42100.0, 42250.0],
        "volume": [10.5, 12.0],
        "close_time": [1704067499999, 1704067799999],
        "quote_volume": [441000.0, 506000.0],
        "trades": [150, 180],
    })
    HistoricalDataFetcher.validate_klines(df, interval="5m")


def test_validate_klines_invalid_ohlc():
    df = pd.DataFrame({
        "timestamp": [1704067200000],
        "open": [42000.0],
        "high": [41000.0],  # Impossible : high < open
        "low": [41900.0],
        "close": [42100.0],
        "volume": [10.5],
        "close_time": [1704067499999],
        "quote_volume": [441000.0],
        "trades": [150],
    })
    with pytest.raises(ValueError, match="Incohérence OHLC"):
        HistoricalDataFetcher.validate_klines(df, interval="5m")


def test_storage_save_and_load(tmp_path):
    df = pd.DataFrame({
        "timestamp": [1704067200000, 1704067500000],
        "open": [42000.0, 42100.0],
        "high": [42200.0, 42300.0],
        "low": [41900.0, 42050.0],
        "close": [42100.0, 42250.0],
        "volume": [10.5, 12.0],
        "close_time": [1704067499999, 1704067799999],
        "quote_volume": [441000.0, 506000.0],
        "trades": [150, 180],
    })
    storage = DataStorage(raw_dir=tmp_path)
    storage.save_raw(df, symbol="BTCUSDT", interval="5m")
    loaded = storage.load_raw(symbol="BTCUSDT", interval="5m")
    pd.testing.assert_frame_equal(df, loaded)
