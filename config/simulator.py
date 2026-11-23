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
# | File    : simulator.py             |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 23/11/2026 21:28:34      |
# | Updated : 23/11/2026 21:28:34      |
# | END HEADER                         |
# +------------------------------------+

SIMULATOR_CONFIG = {
	"initial_balance": 1000.0,# Capital virtuel en USDT
	"leverage": 1,# Levier 1x au départ (sécurité)
	"position_size_pct": 0.95,# Part du capital engagée par trade (garde une marge pour les frais)
	"maker_fee": 0.0002,# 0.02% (standard Binance Futures)
	"taker_fee": 0.0005,# 0.05% (ordres au marché)
	"slippage": 0.0001,# 0.01% de glissement simulé à l'exécution
	"default_funding_rate": 0.0001,# 0.01% toutes les 8h si historique absent
	"maintenance_margin_rate": 0.005,# 0.5% pour le calcul pédagogique de liquidation
}