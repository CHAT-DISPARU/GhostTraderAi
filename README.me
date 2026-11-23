# Neural Futures AI

> Cahier des charges technique et plan de développement --- Version 1.0

Un système expérimental de trading algorithmique combinant **Deep
Learning supervisé** et **Reinforcement Learning**, développé en Python
avec NumPy.

L'objectif est de construire un agent capable d'analyser le marché
BTC/USDT sur des chandeliers de 5 minutes, d'évaluer les conditions du
marché et de prendre des décisions LONG, SHORT ou HOLD dans un
environnement Futures simulé.

------------------------------------------------------------------------

## 1. Spécifications générales

  Paramètre                   Choix
  --------------------------- ------------------------
  Langage                     Python 3
  Actif                       BTCUSDT
  Marché cible                Futures USDT-M
  Timeframe                   5 minutes
  Apprentissage               Hybride
  Réseaux neuronaux           NumPy fait maison
  Modèle prédictif            Supervised Learning
  Agent décisionnel           Reinforcement Learning
  Algorithme RL initial       DQN
  Exchange de test envisagé   Binance Demo Futures
  Interface                   PySide6
  Stockage                    SQLite + CSV
  Visualisation               Matplotlib
  Tests                       Pytest

### Philosophie du projet

1.  **Modularité :** chaque composant doit être indépendant.
2.  **Reproductibilité :** une expérience doit pouvoir être reproduite
    avec les mêmes données, paramètres et seeds.
3.  **Évaluation honnête :** aucune donnée future ne doit être
    accessible au modèle.
4.  **Séparation des responsabilités :** le réseau prédictif estime le
    marché, l'agent décide et le simulateur applique les actions.
5.  **Sécurité :** le développement commence et reste en
    simulation/paper trading. Aucun ordre réel n'est nécessaire au
    projet.

## 2. Architecture globale

Le système est organisé autour de sept composants principaux :

1.  **Data Engine :** récupération et stockage des données.
2.  **Feature Engineering :** calcul des indicateurs et préparation des
    entrées.
3.  **Supervised Neural Network :** estimation de la direction probable
    du marché.
4.  **RL Agent :** choix d'une action à partir de l'observation.
5.  **Futures Simulator :** simulation du portefeuille et des coûts.
6.  **Training Pipeline :** entraînement, validation et checkpoints.
7.  **Evaluation & Dashboard :** statistiques, rapports et
    visualisation.

``` text
             DATA ENGINE
       Binance / Historical / WS
                    |
                    v
          FEATURE ENGINEERING
        OHLCV / Indicators / Scaling
                    |
          +---------+---------+
          |                   |
          v                   |
   SUPERVISED NN               |
  Probabilités marché          |
          |                   |
          +---------+---------+
                    |
                    v
                 RL AGENT
            Décision LONG/SHORT/
                HOLD/CLOSE
                    |
                    v
             FUTURES SIMULATOR
       Positions / Fees / Funding / PnL
                    |
                    v
          EVALUATION & DASHBOARD
```

Le Supervised NN fournit des informations au RL Agent. Le RL Agent les
combine avec les features du marché et l'état du portefeuille pour
choisir une action.

## 3. Data Engine

Le Data Engine est responsable de la récupération, de la validation et
du stockage des données.

### 3.1 Données historiques

Source principale : chandeliers BTCUSDT Futures en 5 minutes.

  Champ            Description
  ---------------- ------------------------
  `timestamp`      Heure d'ouverture
  `open`           Prix d'ouverture
  `high`           Prix maximum
  `low`            Prix minimum
  `close`          Prix de clôture
  `volume`         Volume échangé
  `close_time`     Heure de clôture
  `quote_volume`   Volume en USDT
  `trades`         Nombre de transactions

Données complémentaires envisagées :

-   Funding rate.
-   Open interest.
-   Taker buy volume.
-   Données de volatilité.

### 3.2 Fonctionnalités

-   [ ] Télécharger les données historiques.
-   [ ] Gérer la pagination de l'API.
-   [ ] Détecter les chandeliers manquants.
-   [ ] Détecter les doublons.
-   [ ] Vérifier la cohérence OHLC.
-   [ ] Vérifier la chronologie.
-   [ ] Sauvegarder les données brutes sans les modifier.
-   [ ] Permettre une mise à jour incrémentale.
-   [ ] Gérer les erreurs réseau.
-   [ ] Journaliser les téléchargements.
-   [ ] Documenter la source et l'heure de récupération des données.

**Règle :** les données brutes ne doivent jamais être modifiées par les
étapes de preprocessing. Les données transformées sont enregistrées
séparément.

## 4. Feature Engineering

Le réseau recevra des caractéristiques calculées à partir des données
historiques.

### 4.1 Features initiales

  Feature           Description
  ----------------- ---------------------------------
  `return_1`        Variation sur 1 bougie
  `return_3`        Variation sur 3 bougies
  `return_12`       Variation sur 12 bougies
  `volatility`      Volatilité récente
  `RSI_14`          Relative Strength Index
  `MACD`            Indicateur MACD
  `MACD_signal`     Signal MACD
  `ATR_14`          Average True Range
  `SMA_20`          Moyenne mobile
  `EMA_50`          Moyenne exponentielle
  `BB_width`        Largeur des bandes de Bollinger
  `volume_change`   Variation du volume
  `volume_ratio`    Volume relatif
  `funding_rate`    Taux de financement

Les indicateurs doivent uniquement utiliser les données disponibles à
leur timestamp.

### 4.2 Preprocessing

-   [ ] Normalisation Z-score.
-   [ ] Gestion des valeurs NaN.
-   [ ] Gestion des valeurs infinies.
-   [ ] Découpage en fenêtres temporelles.
-   [ ] Sauvegarde des paramètres de normalisation.
-   [ ] Application des mêmes paramètres en validation et en test.
-   [ ] Vérification des timestamps et des décalages.
-   [ ] Tests empêchant toute fuite de données futures.

Fenêtre initiale proposée : **48 bougies**, soit 4 heures d'historique.

La forme d'une observation temporelle est :

``` text
X ∈ R^(48 × F)
```

où `F` représente le nombre de features.

Le scaler est ajusté uniquement sur le jeu d'entraînement. Les données
de validation et de test utilisent les paramètres déjà appris.

## 5. Supervised Learning

Le premier réseau neuronal estime la direction du marché. Il ne prend
pas directement de position : il fournit des probabilités au RL Agent.

### 5.1 Objectif

Prédire la direction du rendement futur sur un horizon initial de 3
bougies, soit 15 minutes.

Trois classes :

-   Hausse.
-   Neutre.
-   Baisse.

Les seuils définissant ces classes doivent être déterminés à l'avance et
sélectionnés à partir des données d'entraînement/validation, sans
utiliser le jeu de test.

### 5.2 Architecture initiale

MLP entièrement développé avec NumPy :

``` text
Input : 48 × F
       |
     Flatten
       |
Dense : 128 neurons + ReLU
       |
Dense : 64 neurons + ReLU
       |
Dense : 3 neurons + Softmax
       |
Hausse / Neutre / Baisse
```

### 5.3 Implémentation NumPy

À développer :

-   [ ] Classe `Layer`.
-   [ ] Initialisation Xavier / He.
-   [ ] Forward propagation.
-   [ ] Backpropagation.
-   [ ] ReLU.
-   [ ] Softmax stable numériquement.
-   [ ] Cross Entropy.
-   [ ] Gradient Descent.
-   [ ] Adam.
-   [ ] Mini-batch training.
-   [ ] Shuffle des données d'entraînement uniquement.
-   [ ] Sauvegarde des poids.
-   [ ] Chargement des poids.
-   [ ] Vérification numérique des gradients.

Les poids et biais seront stockés dans des tableaux NumPy.

Exemple indicatif de dimensions :

``` python
W1 = np.random.randn(128, 48 * n_features)
b1 = np.zeros((128, 1))

W2 = np.random.randn(64, 128)
b2 = np.zeros((64, 1))

W3 = np.random.randn(3, 64)
b3 = np.zeros((3, 1))
```

Les matrices doivent être initialisées avec une mise à l'échelle
adaptée, par exemple He pour les couches ReLU. Les tirages non mis à
l'échelle ci-dessus ne sont qu'une illustration des dimensions.

### 5.4 Résultat attendu

Le modèle retourne trois probabilités, par exemple :

``` python
{
    "bearish": 0.20,
    "neutral": 0.25,
    "bullish": 0.55
}
```

Une probabilité élevée de hausse n'est pas une garantie de rendement
positif. Il faudra mesurer la qualité des probabilités, notamment leur
calibration et leur performance hors échantillon.

## 6. Reinforcement Learning

Le deuxième réseau apprend à prendre des décisions dans le simulateur.

Algorithme initial recommandé : **DQN (Deep Q-Network)**, implémenté
avec NumPy.

DQN convient à un espace d'actions discret et permet d'étudier plusieurs
mécanismes fondamentaux : replay buffer, target network et équation de
Bellman. PPO pourra être étudié dans une version ultérieure.

### 6.1 Observation

L'agent reçoit notamment :

  Donnée                  Origine
  ----------------------- ----------------
  Features du marché      Feature Engine
  Probabilité de hausse   Supervised NN
  Probabilité de baisse   Supervised NN
  Probabilité neutre      Supervised NN
  Position actuelle       Simulator
  PnL latent              Simulator
  Capital disponible      Simulator
  Drawdown actuel         Simulator

L'observation doit être construite exclusivement à partir d'informations
disponibles au moment de la décision.

### 6.2 Actions

  Action          Fonction
  --------------- --------------------------------------
  `0` --- HOLD    Ne pas changer la position
  `1` --- LONG    Demander une position longue
  `2` --- SHORT   Demander une position courte
  `3` --- CLOSE   Demander la fermeture de la position

Les actions sont interprétées selon l'état actuel du portefeuille. Les
règles de transition doivent être explicites : par exemple, une demande
LONG lorsque la position est déjà longue ne doit pas ouvrir
involontairement une deuxième position.

### 6.3 Architecture DQN

``` text
Input
  |
Dense (128) + ReLU
  |
Dense (64) + ReLU
  |
Dense (4) + Linear
  |
Q-values
```

### 6.4 Composants à implémenter

-   [ ] Classe `DQNAgent`.
-   [ ] Classe `ReplayBuffer`.
-   [ ] Classe `QNetwork`.
-   [ ] Classe `TargetNetwork`.
-   [ ] Politique epsilon-greedy.
-   [ ] Experience replay.
-   [ ] Équation de Bellman.
-   [ ] Mise à jour du réseau cible.
-   [ ] Learning rate.
-   [ ] Discount factor gamma.
-   [ ] Sauvegarde des checkpoints.
-   [ ] Reprise d'un entraînement interrompu.
-   [ ] Masquage ou traitement explicite des actions invalides, si
    nécessaire.

### 6.5 Reward Function

La récompense est calculée à partir de l'évolution nette du portefeuille
simulé.

Forme de départ :

``` text
reward_t = variation_equity_t - lambda * penalite_risque_t
```

Où :

-   `variation_equity_t` représente la variation nette de l'equity.
-   `penalite_risque_t` représente une pénalité définie et documentée.
-   `lambda` représente le coefficient de pénalité.

Les frais, le funding et le slippage doivent déjà être intégrés dans
l'évolution de l'equity afin de ne pas les compter deux fois dans la
récompense.

Il faudra comparer plusieurs fonctions de récompense et vérifier
qu'elles n'encouragent pas des comportements artificiels du simulateur.

## 7. Futures Simulator

Le simulateur est le composant central du projet. Il fournit un
environnement simplifié, déterministe et testable.

Il ne doit pas prétendre reproduire parfaitement le moteur d'exécution
ou de liquidation de Binance.

### 7.1 État du portefeuille

Exemple indicatif :

``` python
portfolio = {
    "balance": 1000.0,
    "equity": 1000.0,
    "position": 0,
    "entry_price": 0.0,
    "quantity": 0.0,
    "unrealized_pnl": 0.0,
    "realized_pnl": 0.0,
    "fees_paid": 0.0,
    "funding_paid": 0.0,
    "max_drawdown": 0.0
}
```

Ce portefeuille est fictif et sert uniquement aux simulations.

### 7.2 Fonctionnalités

-   [ ] Ouverture de positions simulées.
-   [ ] Fermeture de positions simulées.
-   [ ] Calcul du PnL.
-   [ ] Calcul de l'equity.
-   [ ] Calcul des frais.
-   [ ] Calcul du funding.
-   [ ] Modélisation du slippage.
-   [ ] Suivi de la marge.
-   [ ] Modélisation pédagogique des liquidations.
-   [ ] Historique des transactions.
-   [ ] Vérification de la cohérence des soldes.
-   [ ] Gestion des ordres non exécutés, si le niveau de simulation le
    permet.

### 7.3 Paramètres initiaux

  Paramètre                                      Valeur initiale
  -------------------- -----------------------------------------
  Capital virtuel                                     1 000 USDT
  Levier simulé                                               1x
  Taille de position             Configurable dans le simulateur
  Frais                                            Configurables
  Slippage                                          Configurable
  Funding                Données historiques lorsque disponibles
  Timeframe                                            5 minutes

Les paramètres de frais, funding et exécution doivent être documentés et
configurables. Le simulateur doit pouvoir tester des hypothèses plus
défavorables que les conditions historiques observées.

## 8. Training Pipeline

Le pipeline doit permettre de lancer les étapes d'entraînement de
manière reproductible.

### 8.1 Entraînement supervisé

``` text
Historical Data
      |
Preprocessing
      |
Chronological Train / Validation / Test
      |
Supervised Training
      |
Validation
      |
Best Model Checkpoint
```

### 8.2 Entraînement RL

``` text
Load Supervised Model
        |
Initialize Simulator
        |
Initialize DQN Agent
        |
      Episode
        |
    Observe State
        |
     Choose Action
        |
 Execute in Simulator
        |
   Calculate Reward
        |
  Store Experience
        |
 Update Neural Network
        |
    Next Step
```

### 8.3 Fonctionnalités

-   [ ] Configurer les hyperparamètres.
-   [ ] Lancer un entraînement supervisé.
-   [ ] Lancer un entraînement DQN.
-   [ ] Configurer le nombre d'épisodes.
-   [ ] Configurer le learning rate.
-   [ ] Configurer le batch size.
-   [ ] Configurer gamma.
-   [ ] Configurer epsilon et son calendrier de décroissance.
-   [ ] Enregistrer les métriques.
-   [ ] Enregistrer les checkpoints.
-   [ ] Reprendre un entraînement.
-   [ ] Comparer plusieurs expériences.
-   [ ] Définir des seeds reproductibles.

### 8.4 Configuration initiale indicative

``` python
SUPERVISED_CONFIG = {
    "window_size": 48,
    "prediction_horizon": 3,
    "hidden_layers": [128, 64],
    "learning_rate": 0.001,
    "batch_size": 64,
    "epochs": 50
}

DQN_CONFIG = {
    "hidden_layers": [128, 64],
    "learning_rate": 0.0001,
    "gamma": 0.99,
    "batch_size": 64,
    "replay_buffer_size": 50000,
    "target_update_frequency": 1000
}
```

Ces paramètres constituent un point de départ expérimental, pas des
hyperparamètres optimaux.

## 9. Backtesting et évaluation

Le backtesting doit être indépendant de l'entraînement. Le modèle
entraîné est chargé puis évalué sur des périodes historiques qu'il n'a
jamais vues.

### 9.1 Indicateurs de performance

  Indicateur      Objectif
  --------------- ---------------------------------------
  Total Return    Rendement total
  Max Drawdown    Baisse maximale depuis un sommet
  Sharpe Ratio    Rendement ajusté au risque
  Sortino Ratio   Rendement ajusté au risque baissier
  Win Rate        Pourcentage de transactions gagnantes
  Profit Factor   Gains bruts / pertes brutes
  Trade Count     Nombre de transactions
  Exposure        Temps passé en position

Les métriques doivent préciser leur méthode de calcul, leur fréquence
d'annualisation et le traitement des périodes sans position.

### 9.2 Comparaisons obligatoires

-   [ ] Agent DQN.
-   [ ] Agent aléatoire avec seed fixée.
-   [ ] Agent toujours neutre.
-   [ ] Stratégie simple basée sur des moyennes mobiles.
-   [ ] Modèle supervisé seul, avec règle de décision documentée.
-   [ ] Agent hybride complet.

### 9.3 Validation temporelle

Découpage initial proposé :

-   Train : 70 %.
-   Validation : 15 %.
-   Test : 15 %.

Le découpage est chronologique, sans mélange aléatoire entre les
périodes.

Précautions contre les fuites temporelles :

-   Les labels ne doivent pas chevaucher les périodes de validation ou
    de test.
-   Les indicateurs utilisent uniquement les informations disponibles à
    leur timestamp.
-   Le scaler est ajusté sur le train uniquement.
-   Les décisions sont exécutées après la disponibilité du signal, avec
    une hypothèse d'exécution réaliste et explicite.
-   Les hyperparamètres ne sont pas sélectionnés à partir du jeu de
    test.
-   Les éventuels épisodes RL doivent respecter les frontières
    temporelles définies.

## 10. Interface graphique

L'application sera développée avec PySide6 et séparée du moteur de
calcul.

### 10.1 Pages

-   [ ] Dashboard général.
-   [ ] Live Market --- données publiques en lecture seule.
-   [ ] Neural Network.
-   [ ] RL Agent.
-   [ ] Training.
-   [ ] Backtesting.
-   [ ] Portfolio Simulator.
-   [ ] Logs.
-   [ ] Configuration.

### 10.2 Fonctionnalités

-   [ ] Afficher le prix et les chandeliers.
-   [ ] Afficher les indicateurs techniques.
-   [ ] Afficher les probabilités du modèle supervisé.
-   [ ] Afficher les décisions de l'agent.
-   [ ] Afficher le portefeuille virtuel.
-   [ ] Afficher le PnL et le drawdown.
-   [ ] Afficher l'historique des transactions.
-   [ ] Afficher les récompenses et pertes d'entraînement.
-   [ ] Afficher la courbe d'equity.
-   [ ] Sélectionner un modèle.
-   [ ] Lancer et arrêter un entraînement.
-   [ ] Lancer une simulation.
-   [ ] Modifier les paramètres autorisés.

La GUI ne doit pas exécuter les calculs lourds dans le thread principal.
Utiliser des workers ou des threads adaptés et prévoir une communication
sûre entre l'interface et les tâches de calcul.

## 11. Structure du repository

``` text
neural-futures-ai/
│
├── config/
│   ├── data.py
│   ├── model.py
│   ├── rl.py
│   └── simulator.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── datasets/
│
├── models/
│   ├── supervised/
│   └── dqn/
│
├── src/
│   ├── data/
│   │   ├── binance_client.py
│   │   ├── historical.py
│   │   ├── websocket.py
│   │   └── storage.py
│   │
│   ├── indicators/
│   │   ├── momentum.py
│   │   ├── volatility.py
│   │   └── volume.py
│   │
│   ├── preprocessing/
│   │   ├── cleaner.py
│   │   ├── scaler.py
│   │   └── dataset.py
│   │
│   ├── neural_network/
│   │   ├── layer.py
│   │   ├── activations.py
│   │   ├── losses.py
│   │   ├── optimizers.py
│   │   ├── network.py
│   │   └── trainer.py
│   │
│   ├── supervised/
│   │   ├── model.py
│   │   ├── labels.py
│   │   └── predictor.py
│   │
│   ├── reinforcement_learning/
│   │   ├── agent.py
│   │   ├── q_network.py
│   │   ├── replay_buffer.py
│   │   ├── environment.py
│   │   └── trainer.py
│   │
│   ├── simulator/
│   │   ├── portfolio.py
│   │   ├── position.py
│   │   ├── execution.py
│   │   ├── fees.py
│   │   ├── funding.py
│   │   └── liquidation.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── backtester.py
│   │   └── reports.py
│   │
│   ├── gui/
│   │   ├── main_window.py
│   │   ├── dashboard.py
│   │   ├── training.py
│   │   └── backtesting.py
│   │
│   └── utils/
│       ├── logger.py
│       ├── checkpoints.py
│       └── seed.py
│
├── tests/
│   ├── test_layers.py
│   ├── test_gradients.py
│   ├── test_indicators.py
│   ├── test_simulator.py
│   ├── test_environment.py
│   └── test_data.py
│
├── scripts/
│   ├── download_data.py
│   ├── train_supervised.py
│   ├── train_dqn.py
│   └── run_backtest.py
│
├── gui.py
├── train.py
├── backtest.py
├── requirements.txt
├── README.md
└── .gitignore
```

Les dossiers `data/` et `models/` contiendront potentiellement des
fichiers volumineux et seront généralement exclus de Git. Prévoir des
exemples de configuration et des instructions pour recréer les données
et modèles localement.

## 12. Plan de développement

Développer et valider chaque étape avant de commencer la suivante.

  ------------------------------------------------------------------------
                         Étape Phase                 Livrable principal
  ---------------------------- --------------------- ---------------------
                            01 Initialisation        Structure,
                                                     environnement Python,
                                                     configuration et
                                                     tests

                            02 Data Engine           Téléchargement et
                                                     stockage des
                                                     chandeliers BTCUSDT

                            03 Feature Engineering   Indicateurs,
                                                     normalisation et
                                                     datasets

                            04 Neural Network NumPy  MLP, forward,
                                                     backward et
                                                     optimiseur Adam

                            05 Supervised Learning   Labels, entraînement
                                                     et prédictions

                            06 Futures Simulator     Portefeuille,
                                                     positions, frais et
                                                     funding

                            07 DQN Agent             Replay Buffer,
                                                     Q-Network et
                                                     apprentissage

                            08 Hybrid Learning       Connexion entre les
                                                     deux réseaux

                            09 Backtesting           Évaluation historique
                                                     et comparaisons

                            10 Monitoring            Logs, métriques et
                                                     sauvegardes

                            11 GUI PySide6           Dashboard et contrôle
                                                     des expériences

                            12 Paper Trading         Flux réel en lecture
                                                     seule et
                                                     environnement démo
  ------------------------------------------------------------------------

### Critères de validation par phase

  Phase         Condition de réussite
  ------------- --------------------------------------------------------
  Data Engine   Données cohérentes et reproductibles
  Features      Aucun NaN inattendu ni fuite future
  NumPy NN      Gradients vérifiés numériquement
  Supervised    Entraînement et inférence fonctionnels
  Simulator     PnL vérifié avec des cas calculés à la main
  DQN           Apprentissage fonctionnel dans un environnement simple
  Hybrid        Les prédictions alimentent correctement le DQN
  Backtest      Résultats reproductibles
  GUI           Aucun blocage pendant l'entraînement
  Paper         Synchronisation et logs fiables

## 13. Tests unitaires obligatoires

Les tests doivent être écrits dès le début du projet.

-   [ ] Vérifier les dimensions des matrices.
-   [ ] Vérifier les fonctions d'activation.
-   [ ] Vérifier la stabilité numérique de Softmax.
-   [ ] Comparer les gradients analytiques aux gradients numériques.
-   [ ] Vérifier l'optimiseur Adam.
-   [ ] Vérifier le chargement et la sauvegarde des poids.
-   [ ] Vérifier le calcul des rendements.
-   [ ] Vérifier le calcul du PnL LONG.
-   [ ] Vérifier le calcul du PnL SHORT.
-   [ ] Vérifier les frais.
-   [ ] Vérifier le funding.
-   [ ] Vérifier les transitions d'état.
-   [ ] Vérifier les récompenses.
-   [ ] Vérifier l'absence de données futures.
-   [ ] Vérifier la reproductibilité avec une seed fixée.

## 14. Contraintes et décisions techniques

### 14.1 NumPy pour le Deep Learning

Pas de PyTorch, TensorFlow ou Keras pour les réseaux neuronaux du
projet.

Les mécanismes seront implémentés explicitement : propagation avant,
dérivées, gradients, optimisation et apprentissage par renforcement.

Les bibliothèques utilitaires comme Pandas, Matplotlib et PySide6
restent autorisées.

### 14.2 Indépendance des réseaux

Le Supervised NN et le DQN sont deux modèles indépendants. Ils doivent
pouvoir être entraînés, sauvegardés, chargés et évalués séparément.

### 14.3 Indépendance du simulateur

Le simulateur ne connaît pas l'architecture des réseaux. Il reçoit une
action et retourne une observation, une récompense et les informations
nécessaires sur le portefeuille.

### 14.4 Reproductibilité

Chaque expérience doit enregistrer :

-   Les paramètres utilisés.
-   La version ou l'empreinte du dataset.
-   La seed.
-   Les poids du modèle.
-   Les métriques.
-   La date de l'expérience.
-   La version du code, idéalement via le commit Git.

### 14.5 Sécurité et périmètre

Le projet est un travail de recherche et d'apprentissage. Il ne doit pas
être considéré comme un conseil financier ni comme une garantie de
rentabilité.

Le développement et les tests se font en simulation, avec des données
publiques et, éventuellement, un environnement démo. Ne pas intégrer de
trading réel dans cette première version. Ne jamais enregistrer de clés
API ou secrets dans Git ; si une connexion démo est ajoutée, utiliser
des identifiants dédiés, des permissions minimales et un stockage local
sécurisé.

------------------------------------------------------------------------

# 15. Première tâche concrète --- Phase 01

Avant de développer le moindre réseau, mettre en place une base de
projet propre.

-   [ ] Créer le repository `neural-futures-ai`.
-   [ ] Créer l'environnement virtuel Python.
-   [ ] Créer `requirements.txt`.
-   [ ] Créer l'arborescence `src/`.
-   [ ] Créer les fichiers de configuration.
-   [ ] Créer le système de logs.
-   [ ] Configurer Pytest.
-   [ ] Créer le README.
-   [ ] Créer le `.gitignore`.
-   [ ] Vérifier que le projet démarre correctement.

### Critère de fin

La phase 01 est terminée lorsque le projet peut être installé dans un
environnement propre, que les tests s'exécutent et que les commandes
principales disposent d'un point d'entrée documenté.

------------------------------------------------------------------------

## 16. Stack technique récapitulative

  Besoin                        Technologie
  ----------------------------- ------------------------------------------------
  Langage                       Python
  Calcul numérique et réseaux   NumPy
  Dataframes                    Pandas
  Graphiques                    Matplotlib
  Indicateurs                   NumPy / Pandas
  Données Binance               API officielle / CCXT
  Environnement RL              Gymnasium-compatible, développé dans le projet
  Stockage                      SQLite / CSV
  GUI                           PySide6
  Tests                         Pytest

## 17. Principes de développement

1.  Ne pas commencer une nouvelle phase tant que la précédente n'a pas
    ses tests.
2.  Garder les données brutes intactes.
3.  Documenter les hypothèses du simulateur.
4.  Tester les calculs financiers avec des exemples simples vérifiés à
    la main.
5.  Comparer les modèles à des stratégies de référence.
6.  Évaluer les modèles sur des périodes jamais vues.
7.  Ne jamais conclure à une performance robuste sur la seule base des
    données d'entraînement.
8.  Conserver une trace de chaque expérience.

**Objectif final :** disposer d'un système modulaire, reproductible et
testable qui combine un réseau supervisé NumPy et un agent DQN NumPy
pour expérimenter des décisions de trading BTCUSDT sur des données
Futures en 5 minutes, dans un environnement simulé.
