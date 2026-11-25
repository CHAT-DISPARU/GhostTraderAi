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
# | File    : volatility.py            |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 24/11/2026 11:48:28      |
# | Updated : 24/11/2026 11:48:28      |
# | END HEADER                         |
# +------------------------------------+

import numpy as np
import pandas as pd


def add_volatility_indicators(df: pd.DataFrame) -> pd.DataFrame:
	"""Calcule la volatilité, l'ATR 14, Bollinger et la microstructure des bougies normalisée par l'ATR."""
	out = df.copy()
	open_ = out["open"]
	high = out["high"]
	low = out["low"]
	close = out["close"]
	prev_close = close.shift(1)

	# Volatilité glissante sur 20 bougies + ratio de régime de volatilité
	returns = close.pct_change(1)
	out["volatility"] = returns.rolling(window=20, min_periods=20).std()
	vol_baseline = out["volatility"].rolling(window=50, min_periods=20).mean().replace(0.0, np.nan)
	out["volatility_ratio"] = out["volatility"] / vol_baseline

	# Average True Range (ATR 14)
	tr1 = high - low
	tr2 = (high - prev_close).abs()
	tr3 = (low - prev_close).abs()
	true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
	out["ATR_14"] = true_range.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
	out["ATR_14_ratio"] = out["ATR_14"] / close

	# Microstructure de bougie normalisée par l'ATR (invariante aux régimes)
	safe_atr = out["ATR_14"].replace(0.0, np.nan)
	body_top = np.maximum(open_, close)
	body_bot = np.minimum(open_, close)
	out["candle_body_atr"] = (close - open_) / safe_atr
	out["candle_range_atr"] = (high - low) / safe_atr
	out["upper_wick_atr"] = (high - body_top) / safe_atr
	out["lower_wick_atr"] = (body_bot - low) / safe_atr

	# Largeur des bandes de Bollinger (20 périodes, 2 écarts-types)
	sma_20 = close.rolling(window=20, min_periods=20).mean()
	std_20 = close.rolling(window=20, min_periods=20).std()
	upper_band = sma_20 + 2.0 * std_20
	lower_band = sma_20 - 2.0 * std_20
	out["BB_width"] = (upper_band - lower_band) / sma_20

	return out