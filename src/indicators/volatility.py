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

import pandas as pd


def add_volatility_indicators(df: pd.DataFrame) -> pd.DataFrame:
	"""Calcule la volatilité l'ATR 14 et la largeur des bandes de Bollinger."""
	out = df.copy()
	high = out["high"]
	low = out["low"]
	close = out["close"]
	prev_close = close.shift(1)
	#volatilite glissante sur 20 bougies des rendements 1 bougie
	returns = close.pct_change(1)
	out["volatility"] = returns.rolling(window=20, min_periods=20).std()
	# Average True Range (ATR 14)
	tr1 = high - low
	tr2 = (high - prev_close).abs()
	tr3 = (low - prev_close).abs()
	true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
	out["ATR_14"] = true_range.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
	out["ATR_14_ratio"] = out["ATR_14"] / close
	# Largeur des bandes de Bollinger (20 périodes, 2 écarts-types)
	sma_20 = close.rolling(window=20, min_periods=20).mean()
	std_20 = close.rolling(window=20, min_periods=20).std()
	upper_band = sma_20 + 2.0 * std_20
	lower_band = sma_20 - 2.0 * std_20
	out["BB_width"] = (upper_band - lower_band) / sma_20

	return out
