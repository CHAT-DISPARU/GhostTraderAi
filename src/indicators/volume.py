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
# | File    : volume.py                |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 24/11/2026 11:49:09      |
# | Updated : 24/11/2026 11:49:09      |
# | END HEADER                         |
# +------------------------------------+

import numpy as np
import pandas as pd


def add_volume_indicators(df: pd.DataFrame) -> pd.DataFrame:
	"""Calcule les variations et ratios de volume."""
	out = df.copy()
	volume = out["volume"]
	out["volume_change"] = volume.pct_change(1).replace([np.inf, -np.inf], np.nan)
	rolling_vol = volume.rolling(window=20, min_periods=20).mean()
	out["volume_ratio"] = volume / rolling_vol.replace(0.0, np.nan)

	return out
