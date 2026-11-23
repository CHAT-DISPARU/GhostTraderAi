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
# | File    : data.py                  |
# | Login   : CHAT-DISPARU             |
# | Email   : gaetanfranca@proton.me   |
# | Created : 23/11/2026 19:26:40      |
# | Updated : 23/11/2026 19:26:40      |
# | END HEADER                         |
# +------------------------------------+

from pathlib import Path

#chemein racine
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DATASETS_DIR = DATA_DIR / "datasets"

#param binance
SYMBOL = "BTCUSDT"
INTERVAL = "5m"
BINANCE_FUTURES_BASE_URL = "https://fapi.binance.com"
API_LIMIT = 1500 #max requette bougie future binance

RAW_COLUMNS = [
	"timestamp",#date ouverture
	"open",#prix ouverture
	"high",#prix le plus haut
	"low",#prix le plus bas
	"close",#prix fermeture
	"volume",#quantite de btc echange
	"close_time",##date fermeture
	"quote_volume",#valeur echanger en usdt approx volume x prix
	"trades",#nb de transaction individuel
]

#decoupage strict (70% train / 15% validation / 15% test)
TRAIN_RATIO = 0.70#apprendre
VAL_RATIO = 0.15#regle hyperparametre et early stop
TEST_RATIO = 0.15# simule futur
