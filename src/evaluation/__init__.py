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
# | File    : __init__.py              |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 25/11/2026 15:01:26      |
# | Updated : 25/11/2026 15:01:26      |
# | END HEADER                         |
# +------------------------------------+


from .backtester import run_mini_backtest, sweep_confidence_thresholds
from .metrics import compute_brier_score, compute_confidence_metrics, compute_ece
from .reports import evaluate_trading_model

__all__ = [
	"compute_brier_score",
	"compute_confidence_metrics",
	"compute_ece",
	"evaluate_trading_model",
	"run_mini_backtest",
	"sweep_confidence_thresholds",
]
