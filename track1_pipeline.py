# %% [markdown]
# # ReHAct · Track 1 – Capteurs inertiels portés et rééducation
#
# **Tâche :** reconnaître 7 exercices de physiothérapie (labels 1 à 7) à partir de deux accéléromètres
# triaxiaux (poignet, cuisse ; 100 Hz annoncés, 96 à 103 Hz mesurés, voir section 2), **une prédiction par
# fenêtre de 5 s** (chevauchement 50 %).
# **Métrique :** macro F1 sur les fenêtres de test (départage : balanced accuracy).
# **Règles :** ML classique uniquement. Aucun réseau de neurones (MLP compris), aucun modèle pré-entraîné,
# aucune donnée externe, rien d'ajusté sur le test.
#
# ### Sommaire et critères d'évaluation
# | Section | Contenu | Critère principal |
# |---|---|---|
# | Résumé (ci-dessous) | résultats, choix, d'où vient la performance | clarté (10 %) |
# | 1. Chargement et exploration | données, durées, fréquences, signaux par exercice | prétraitement et features (15 %) |
# | 2. Prétraitement | chaque étape liée à un constat mesuré, équilibre des classes | prétraitement et features (15 %) |
# | 3. Feature engineering | 187 features, familles testées puis écartées | prétraitement et features (15 %) |
# | Protocole de validation | GroupKFold par sujet, tout l'apprentissage dans le Pipeline | protocole (15 %) |
# | 4. Sélection de features | impact du nombre de features K, 3 méthodes comparées | prétraitement et features (15 %) |
# | 5. Modélisation | 5 familles, HyperOpt par sujet, règle de décision 5 graines + LOSO | protocole (15 %) |
# | 6. Résultats et analyse des erreurs | F1 par exercice et par sujet, 3 erreurs expliquées, limites | protocole (15 %) |
# | 7. Fichier de soumission | réentraînement sur tout le train, `submission.csv` | score (60 %) |
# | 8. Interprétabilité | modèle lisible, explications globale et locales, stabilité, raccourcis, conclusion clinique | bonus Track 4 |
#
# Chaque section commence par une ligne **« À retenir »**.
#
# **Reproductibilité :** exécution de bout en bout sans intervention, à partir des données brutes (`data/` ou
# `REHACT_DATA`), `SEED` fixé ; régénère `submission.csv`, identique à notre meilleure soumission (public 0,98365).
# **Durée : environ 1 h 30**, dont 53 min de recherche HyperOpt (200 essais ; ne pas réduire `N_EVALS`, les réglages
# et donc la soumission changeraient). Vérifié dans un environnement Python neuf : 0 erreur, soumission identique.
# `hyperopt` (autorisé par les organisateurs) est installé automatiquement s'il manque.
#
# ### Résumé
# | | |
# |---|---|
# | **Score** | validation par sujet : macro F1 **0,977**, **3 enregistrements mal classés sur 176** ; classement public 0,98365 |
# | **Protocole** | GroupKFold par sujet (5 plis), contrôle Leave-One-Subject-Out et 5 graines ; tout ce qui est appris l'est dans les plis ; rien n'est ajusté sur le test |
# | **Prétraitement** | chaque étape justifiée par un constat mesuré (section 2) : rééchantillonnage à 100 Hz, fenêtres sur la même grille que le test, gravité conservée |
# | **Features** | 187 features par fenêtre : posture, amplitude et forme, fréquentiel (FFT), coordination ; familles testées puis écartées documentées |
# | **Optimisation** | HyperOpt (TPE) sur un espace arborescent : normalisation + nombre de features + famille de modèle + hyperparamètres |
# | **Modèle** | moyenne LogReg + RandomForest + ExtraTrees (configurations HyperOpt), plus un modèle au niveau de l'enregistrement entier |
# | **Décisions** | une règle fixée à l'avance (5 graines **et** LOSO) pour adopter ou rejeter chaque changement |
# | **Limites** | les erreurs restantes viennent de 2 sujets à l'exécution atypique (S02, S29) ; le modèle dépend de l'orientation des capteurs |
#
# **D'où vient la performance** (même protocole, validation par sujet, F1 des fenêtres) : baseline officielle
# (24 features, LogReg) 0,678 → nos 187 features 0,888 → sélection de 40 features 0,923 → lissage sur
# l'enregistrement 0,949 → ensemble 0,956 → modèle de l'enregistrement 0,964 → **réglages HyperOpt 0,977**.
# L'essentiel du gain (+0,245 sur +0,30) vient du feature engineering et de la sélection.

# %%
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.signal import butter, filtfilt

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler
from sklearn.model_selection import GroupKFold
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import (f1_score, balanced_accuracy_score, ConfusionMatrixDisplay,
                             classification_report, confusion_matrix)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.inspection import permutation_importance
import lightgbm as lgb

# HyperOpt (optimisation des hyperparamètres, section 5) : installé automatiquement s'il manque,
# pour que le notebook s'exécute sans intervention.
try:
    import hyperopt
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "hyperopt==0.3.0"])
    import hyperopt

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

# Emplacement des données brutes : même convention que la baseline officielle (variable REHACT_DATA, par défaut data/)
DATA_DIR = Path(os.environ.get("REHACT_DATA", "data"))      # train/, test/, sample_submission.csv
assert (DATA_DIR / "train").exists(), f"Dossier {DATA_DIR.resolve()} introuvable : décompressez les archives dans data/"
FS = 100                    # Hz (indiqué par les organisateurs)
WIN_S, STEP_S = 5.0, 2.5    # même découpage que les fenêtres de test
L = int(WIN_S * FS)         # 500 échantillons par fenêtre
SENSORS, AXES = ["wrist", "thigh"], ["x", "y", "z"]
N_SPLITS = 5
t_global = time.time()

# %% [markdown]
# ## 1. Chargement et exploration
#
# **À retenir :** 22 sujets et 176 enregistrements en train, 63 enregistrements (1 375 fenêtres) à prédire en test.
# Les signaux montrent que chaque exercice a sa posture propre : l'orientation des capteurs est une information à garder.

# %%
RAW_STATS = {"lignes": 0, "retirées (doublons/NaN)": 0, "non triées": 0}


def load_recording(split, rec_id):
    """Les deux capteurs d'un enregistrement, triés par temps, sans doublons ni NaN."""
    out = {}
    for s in SENSORS:
        d = pd.read_csv(DATA_DIR / split / s / f"{rec_id}.csv")
        RAW_STATS["lignes"] += len(d)
        RAW_STATS["non triées"] += int((np.diff(d.timestamp.values) < 0).sum())
        out[s] = d.sort_values("timestamp").drop_duplicates("timestamp").dropna()
        RAW_STATS["retirées (doublons/NaN)"] += len(d) - len(out[s])
    return out


meta = pd.read_csv(DATA_DIR / "train" / "metadata.csv")
test_windows = pd.read_csv(DATA_DIR / "test" / "windows.csv")
sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

train_recs = {r: load_recording("train", r) for r in meta.recording_id}
test_recs = {r: load_recording("test", r) for r in test_windows.recording_id.unique()}

print(f"Train : {meta.subject_id.nunique()} sujets, {len(meta)} enregistrements")
print(f"Test  : {len(test_recs)} enregistrements, {len(test_windows)} fenêtres à prédire")

# %%
def rec_summary(recs):
    rows = []
    for r, d in recs.items():
        row = {"recording_id": r}
        for s in SENSORS:
            ts = d[s].timestamp.values
            row[f"{s}_dur"] = ts[-1] - ts[0]
            row[f"{s}_fs"] = 1 / np.median(np.diff(ts))
            row[f"{s}_n"] = len(ts)
        rows.append(row)
    return pd.DataFrame(rows)


summ = rec_summary(train_recs).merge(meta, on="recording_id")
print("Durée des enregistrements (s) :\n", summ[["wrist_dur", "thigh_dur"]].describe().round(1).T)
print("\nFréquence (Hz), médiane des pas de temps :", summ.wrist_fs.median().round(1), "/", summ.thigh_fs.median().round(1),
      "| moyenne réelle (échantillons / durée) :", round(summ.wrist_n.sum() / summ.wrist_dur.sum(), 1), "/",
      round(summ.thigh_n.sum() / summ.thigh_dur.sum(), 1))
print("Écart de durée poignet-cuisse max (s) :", (summ.wrist_dur - summ.thigh_dur).abs().max().round(2))

fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
meta.label.value_counts().sort_index().plot.bar(ax=ax[0], title="Enregistrements par exercice")
meta.groupby("subject_id").size().plot.bar(ax=ax[1], title="Enregistrements par sujet")
plt.tight_layout(); plt.show()

# %%
# Un exemple par exercice : magnitude du poignet et de la cuisse sur 20 s
fig, axes = plt.subplots(7, 1, figsize=(11, 13), sharex=True)
for ax, (lab, grp) in zip(axes, meta.groupby("label")):
    d = train_recs[grp.recording_id.iloc[0]]
    for s, c in zip(SENSORS, ["tab:blue", "tab:orange"]):
        x = d[s][d[s].timestamp < 20]
        ax.plot(x.timestamp, np.linalg.norm(x[AXES].values, axis=1), c=c, lw=0.8, label=s)
    ax.set_ylabel(f"ex. {lab}", rotation=0, labelpad=20)
axes[0].legend(loc="upper right"); axes[-1].set_xlabel("temps (s) — norme de l'accélération (g)")
plt.tight_layout(); plt.show()

# %%
# Posture : orientation moyenne (gravité) de chaque capteur par exercice.
# Les exercices se font allongé : l'orientation des segments est sans doute très informative.
post = []
for r in meta.itertuples():
    row = {"label": r.label}
    for s in SENSORS:
        m = train_recs[r.recording_id][s][AXES].mean()
        row.update({f"{s}_{a}": m[a] for a in AXES})
    post.append(row)
post = pd.DataFrame(post)
pm = post.groupby("label").mean()
plt.figure(figsize=(7, 3.5)); plt.imshow(pm.values, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
plt.xticks(range(pm.shape[1]), pm.columns, rotation=45); plt.yticks(range(len(pm)), [f"ex{l}" for l in pm.index])
for (i, j), v in np.ndenumerate(pm.values):
    plt.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
plt.colorbar(label="g moyen"); plt.title("Orientation moyenne des capteurs par exercice"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 2. Prétraitement
#
# **À retenir :** les données sont propres ; la seule correction nécessaire est le rééchantillonnage à 100 Hz (fréquences
# réelles 96,4 et 102,9 Hz), sur la même grille de fenêtres que le test. La gravité est conservée : elle porte la posture.
#
# Chaque étape répond à un constat mesuré sur les données brutes. La cellule ci-dessous recalcule ces
# vérifications (audit complet : `experiments/audit_preprocessing.py`).
#
# | Constat sur les données | Étape de prétraitement | Justification |
# |---|---|---|
# | 0 NaN, 0 doublon, 0 ligne mal triée sur 2,7 millions de lignes | tri par `timestamp`, suppression des doublons et NaN | données déjà propres ; l'étape est gardée par sécurité, elle ne coûte rien |
# | Fréquence réelle **différente de 100 Hz** et différente entre capteurs : 96,4 Hz en moyenne au poignet, 102,9 Hz à la cuisse (train) ; pas de temps jusqu'à 21 ms, aucun trou > 50 ms | **rééchantillonnage par interpolation linéaire** sur une grille régulière de 100 Hz, fenêtre par fenêtre | toujours exactement 500 points, poignet et cuisse **alignés dans le temps** ; sans trou, l'interpolation entre deux points distants d'au plus 21 ms ne crée pas de signal artificiel |
# | Poignet et cuisse commencent et finissent ensemble (décalage ≤ 10 ms) | une seule grille de temps pour les deux capteurs | pas de recalage nécessaire |
# | Les fenêtres de test font 5 s, commencent à t = 0, avancent de 2,5 s et sont toutes **à l'intérieur** de leur enregistrement | fenêtres d'entraînement construites sur **la même grille** (5 s, pas de 2,5 s, à partir du début) | le modèle apprend sur exactement le type d'échantillon qu'il devra prédire ; pas d'extrapolation au bord |
# | Activité des 5 premières et 5 dernières secondes égale à celle du milieu (rapport médian 1,03 et 1,02 ; aucun enregistrement sous 30 %) | **pas** de découpe du début et de la fin | le conseil de la page ne s'applique pas ici : il n'y a pas de période d'inactivité à retirer |
# | Poignet limité à ±8 g : seulement 55 échantillons (0,004 %) atteignent la limite, dans 6 enregistrements ; aucun pour la cuisse | pas de correction de la saturation | effet négligeable, ce sont des chocs ponctuels |
# | Norme au repos de 0,998 g au poignet et de 0,961 g à la cuisse | pas de recalibration | léger biais de la cuisse (−4 %), le même pour tout le jeu de données ; le corriger demanderait des hypothèses sur chaque capteur |
# | L'orientation des capteurs porte l'information de posture (section 1) | signal gardé **en g, avec la gravité**, sans normalisation du signal brut, et ajout de la **norme** ‖a‖ | la norme est indépendante de l'orientation et donne une vue robuste du mouvement ; les axes gardent la posture |
# | Les échelles des features vont de 0,01 à plus de 10 | **standardisation dans le Pipeline**, ajustée uniquement sur les sujets d'entraînement de chaque pli | évite toute fuite ; jamais ajustée sur le test |
# | Fenêtres chevauchantes à 50 % : deux fenêtres voisines partagent la moitié du signal | validation **par sujet** (GroupKFold), voir « Protocole » | un sujet n'est jamais des deux côtés : pas de score gonflé par des quasi-doublons |
# | Le contenu fréquentiel est décrit par bandes (section 3) | pas de filtrage passe-bas des signaux | le bruit haute fréquence est isolé dans la bande 6–12 Hz plutôt que supprimé |

# %%
# Vérifications des hypothèses du prétraitement (recalculées sur les données chargées)
print("Fichiers bruts :", RAW_STATS)
for s in SENSORS:
    dts = np.concatenate([np.diff(train_recs[r][s].timestamp.values) for r in train_recs])
    allv = np.concatenate([d[s][AXES].values for recs in (train_recs, test_recs) for d in recs.values()])
    print(f"{s:5s} : pas de temps max = {dts.max() * 1000:.0f} ms | trous > 50 ms : {(dts > 0.05).sum()} | "
          f"échantillons à ±7,95 g ou plus : {(np.abs(allv) >= 7.95).any(1).sum()}")
off = [abs(d["wrist"].timestamp.iloc[0] - d["thigh"].timestamp.iloc[0]) for d in train_recs.values()]
print(f"Décalage de départ poignet/cuisse max : {max(off) * 1000:.0f} ms")
bounds = {r: (max(d[s].timestamp.iloc[0] for s in SENSORS), min(d[s].timestamp.iloc[-1] for s in SENSORS))
          for r, d in test_recs.items()}
outside = sum((w.t_start < bounds[w.recording_id][0] - 0.02) or (w.t_end > bounds[w.recording_id][1] + 0.02)
              for w in test_windows.itertuples())
steps = test_windows.sort_values(["recording_id", "t_start"]).groupby("recording_id").t_start.diff().dropna().round(2)
print(f"Fenêtres de test hors de leur enregistrement : {outside}/{len(test_windows)} | "
      f"durée : {sorted((test_windows.t_end - test_windows.t_start).round(2).unique())} s | pas : {steps.unique()} s")

# %%
def train_window_table(meta, recs):
    """Fenêtres de 5 s (pas 2,5 s) entièrement contenues dans chaque enregistrement d'entraînement."""
    rows = []
    for r in meta.itertuples():
        d = recs[r.recording_id]
        t_lo = max(d[s].timestamp.iloc[0] for s in SENSORS)
        t_hi = min(d[s].timestamp.iloc[-1] for s in SENSORS)
        starts = np.arange(t_lo, t_hi - WIN_S + 1e-9, STEP_S)
        if len(starts) == 0:
            starts = np.array([t_lo])
        for i, t0 in enumerate(starts):
            rows.append((f"{r.recording_id}_w{i:03d}", r.recording_id, t0, t0 + WIN_S))
    return pd.DataFrame(rows, columns=["window_id", "recording_id", "t_start", "t_end"])


def window_tensors(windows, recs):
    """→ {capteur: array (n_fenêtres, 500, 3)} rééchantillonné sur une grille régulière."""
    out = {s: np.empty((len(windows), L, 3)) for s in SENSORS}
    offs = np.arange(L) / FS
    for i, w in enumerate(windows.itertuples()):
        grid = w.t_start + offs
        for s in SENSORS:
            d = recs[w.recording_id][s]
            ts = d.timestamp.values
            for j, a in enumerate(AXES):
                out[s][i, :, j] = np.interp(grid, ts, d[a].values)
    return out


train_windows = train_window_table(meta, train_recs).merge(meta, on="recording_id")
train_windows = train_windows.sort_values(["recording_id", "t_start"]).reset_index(drop=True)
test_windows_sorted = test_windows.sort_values(["recording_id", "t_start"]).reset_index(drop=True)

t0 = time.time()
W_train = window_tensors(train_windows, train_recs)
W_test = window_tensors(test_windows_sorted, test_recs)
print(f"{len(train_windows)} fenêtres train, {len(test_windows_sorted)} fenêtres test ({time.time() - t0:.0f}s)")
print("Fenêtres par exercice :\n", train_windows.label.value_counts().sort_index().to_dict())
_n = train_windows.label.value_counts()
print(f"Écart entre la classe la plus et la moins représentée : {_n.max() / _n.min() - 1:.0%}")

# %% [markdown]
# **Équilibre des classes.** Les enregistrements ont des durées variables, mais le nombre de fenêtres par exercice
# reste équilibré : de 498 (ex6) à 550 (ex3), soit 10 % d'écart seulement. Aucun rééchantillonnage des classes
# n'est donc nécessaire ; les modèles utilisent tout de même `class_weight="balanced"` par précaution, et la
# métrique (macro F1) donne le même poids à chaque exercice.

# %% [markdown]
# ## 3. Feature engineering
#
# **À retenir :** 187 features par fenêtre (posture, temporel, fréquentiel, coordination). La famille « périodicité »
# semblait aider, mais le gain disparaît sur 5 graines : elle n'est pas retenue. Trois familles plus riches
# (relatives à l'enregistrement, biomécaniques, TSFEL) ne battent pas non plus le modèle final.
#
# Pour chaque capteur, on considère 4 canaux (x, y, z, norme) et 3 **domaines** de features :
# - **Posture** (gravité) : moyenne, médiane par axe, angles *pitch* et *roll*. Cela décrit l'orientation
#   du segment, qui est essentielle pour des exercices faits allongé.
# - **Temporel** (amplitude et forme du mouvement) : écart-type, min, max, amplitude crête à crête,
#   quantiles, IQR, RMS, asymétrie, kurtosis, taux de passage par zéro, variation moyenne (« jerk »),
#   corrélations entre axes.
# - **Fréquentiel** (rythme du mouvement, FFT avec fenêtre de Hann) : fréquence dominante, énergie,
#   proportion d'énergie dans 4 bandes, entropie spectrale, centroïde spectral.
#
# Il y a aussi une feature de **coordination** : la corrélation entre la norme du poignet et celle de la cuisse.
#
# **Périodicité** (testée puis non retenue ; conseil de la page du challenge) : un exercice de rééducation
# est une suite de répétitions. On sépare d'abord la gravité (filtre passe-bas Butterworth à 0,5 Hz) de la
# composante dynamique. Puis on calcule l'**autocorrélation** de la norme dynamique et de l'angle *pitch*
# (pitch = arctan2(−gx, √(gy²+gz²))). On en garde la hauteur du pic entre 0,4 et 4 s (à quel point le mouvement
# se répète) et son décalage (la durée d'une répétition). Cette famille fait passer les enregistrements mal
# classés de 5 à 4 sur 176 en GroupKFold, et de 6 à 4 en Leave-One-Subject-Out
# (`experiments/exp_features.py`). Les autres familles testées (gravité seule, ratio d'énergie poignet/cuisse,
# features invariantes à l'orientation) n'apportaient rien ou dégradaient le score.
#
# **Mais ce gain ne résiste pas au changement de graine aléatoire** (`experiments/exp_seeds.py`, 5 graines) :
# avec périodicité 4, 8, 6, 4, 5 enregistrements mal classés (moyenne des graines : 5) ; sans périodicité
# 5, 6, 6, 5, 5 (moyenne : 5). La différence de 1 enregistrement observée au départ venait de la graine, pas
# des features. **Famille non retenue** : on garde le modèle le plus simple. Le code reste disponible
# (`USE_PERIODICITY`).
#
# **Features plus riches** (testées après l'appel des organisateurs à « créer des features riches en information »,
# `experiments/exp_rich_features.py`). La référence est maintenant le modèle final (réglages HyperOpt, section 5) :
# 3, 3, 3, 3, 4 enregistrements mal classés sur 176 selon la graine (moyenne 3,2), et 3 en Leave-One-Subject-Out.
# Les chiffres de la périodicité ci-dessus (5 et 6) avaient été mesurés avec le modèle d'avant HyperOpt. Règle fixée
# avant les essais : une famille n'est adoptée que si elle fait moins d'erreurs **à la fois** en moyenne sur 5 graines
# et en LOSO. Chaque famille est ajoutée aux 187 features, et la sélection dans les plis choisit parmi l'ensemble.
#
# | Famille ajoutée | Idée | Features ajoutées | Mal classés sur 5 graines (moyenne) | LOSO | Décision |
# |---|---|---|---|---|---|
# | aucune (modèle final) | — | 0 | 3, 3, 3, 3, 4 (3,2) | 3 | référence |
# | relatives à l'enregistrement | valeur de la fenêtre moins la moyenne de son enregistrement | 187 | 3, 4, 4, 4, 3 (3,6) | 4 | rejetée : une nouvelle erreur (S19) |
# | biomécaniques | amplitude angulaire de chaque segment, direction du mouvement par rapport à la gravité, linéarité du geste, déphasage poignet-cuisse | 22 | 3, 3, 3, 3, 3 (3,0) | 3 | rejetée : pas de gain en LOSO, prédictions de test inchangées |
# | TSFEL (statistique, temporel, spectral) | features génériques sur les 8 canaux | 1 221 | 9, 9, 7, 9, 11 (9,0) | 9 | rejetée : nouvelles confusions ex4/ex5 et ex5/ex6 |
#
# Les 3 erreurs du modèle final (S02 ex3, S29 ex5, S29 ex2) restent présentes avec toutes ces familles : elles
# tiennent à l'exécution atypique de ces deux sujets (section 6) plutôt qu'à un manque d'information dans les
# features. Avec TSFEL, les nombreuses features génériques rendent la sélection moins stable et font apparaître de
# nouvelles erreurs. **Aucune famille n'est retenue** : on garde les 187 features.

# %%
BANDS = [(0.1, 1), (1, 3), (3, 6), (6, 12)]


def channel_features(sig, prefix):
    """sig : (n, L) → dict de features."""
    f = {}
    c = sig - sig.mean(1, keepdims=True)
    f["mean"], f["std"] = sig.mean(1), sig.std(1)
    f["min"], f["max"] = sig.min(1), sig.max(1)
    f["ptp"] = f["max"] - f["min"]
    q10, q25, q50, q75, q90 = np.percentile(sig, [10, 25, 50, 75, 90], axis=1)
    f["med"], f["q10"], f["q90"], f["iqr"] = q50, q10, q90, q75 - q25
    f["rms"] = np.sqrt((sig ** 2).mean(1))
    f["skew"] = np.nan_to_num(stats.skew(sig, axis=1))
    f["kurt"] = np.nan_to_num(stats.kurtosis(sig, axis=1))
    f["zcr"] = (np.diff(np.sign(c), axis=1) != 0).mean(1)
    f["jerk"] = np.abs(np.diff(sig, axis=1)).mean(1)
    spec = np.abs(np.fft.rfft(c * np.hanning(sig.shape[1]), axis=1)) ** 2
    freqs = np.fft.rfftfreq(sig.shape[1], 1 / FS)
    total = spec[:, 1:].sum(1) + 1e-12
    f["domfreq"] = freqs[spec[:, 1:].argmax(1) + 1]
    f["specenergy"] = np.log1p(total)
    for lo, hi in BANDS:
        m = (freqs >= lo) & (freqs < hi)
        f[f"band{lo}-{hi}"] = spec[:, m].sum(1) / total
    p = spec[:, 1:] / total[:, None]
    f["specentropy"] = -(p * np.log(p + 1e-12)).sum(1)
    f["speccentroid"] = (p * freqs[1:]).sum(1)
    return {f"{prefix}_{k}": v for k, v in f.items()}


def corr_rows(a, b):
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / (np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1)) + 1e-12)


USE_PERIODICITY = False   # testée : gain non robuste au seed (voir ci-dessus), désactivée


def lowpass(w, fc=0.5):
    b, a = butter(2, fc / (FS / 2))
    return filtfilt(b, a, w, axis=1)


def autocorr_feats(sig):
    """sig : (n, L) → hauteur du pic d'autocorrélation entre 0,4 et 4 s, et son décalage (s)."""
    c = sig - sig.mean(1, keepdims=True)
    n = c.shape[1]
    F = np.fft.rfft(c, 2 * n, axis=1)
    ac = np.fft.irfft(F * np.conj(F), axis=1)[:, :n]
    ac = ac / (ac[:, :1] + 1e-12)
    lo, hi = int(0.4 * FS), int(4 * FS)
    seg = ac[:, lo:hi]
    return seg.max(1), (seg.argmax(1) + lo) / FS


def extract_features(W):
    f = {}
    for s in SENSORS:
        w = W[s]
        mag = np.linalg.norm(w, axis=2)
        for j, a in enumerate(AXES):
            f.update(channel_features(w[:, :, j], f"{s}_{a}"))
        f.update(channel_features(mag, f"{s}_mag"))
        m = w.mean(1)
        f[f"{s}_posture_pitch"] = np.arctan2(m[:, 0], np.sqrt(m[:, 1] ** 2 + m[:, 2] ** 2))
        f[f"{s}_posture_roll"] = np.arctan2(m[:, 1], m[:, 2])
        for (i, a), (j, b) in [((0, "x"), (1, "y")), ((0, "x"), (2, "z")), ((1, "y"), (2, "z"))]:
            f[f"{s}_corr_{a}{b}"] = corr_rows(w[:, :, i], w[:, :, j])
    f["coord_wristthigh_magcorr"] = corr_rows(np.linalg.norm(W["wrist"], axis=2),
                                              np.linalg.norm(W["thigh"], axis=2))
    for s in (SENSORS if USE_PERIODICITY else []):      # périodicité : testée, non retenue (voir §3)
        g = lowpass(W[s])
        dyn = np.linalg.norm(W[s] - g, axis=2)
        pitch = np.arctan2(-g[..., 0], np.sqrt(g[..., 1] ** 2 + g[..., 2] ** 2))
        f[f"{s}_dyn_acpeak"], f[f"{s}_dyn_aclag"] = autocorr_feats(dyn)
        f[f"{s}_pitch_acpeak"], f[f"{s}_pitch_aclag"] = autocorr_feats(pitch)
    return pd.DataFrame(f)


def feature_domain(name):
    stat = name.split("_")[-1]
    if "posture" in name or stat in ("mean", "med"):
        return "posture"
    if stat.startswith(("domfreq", "band", "spec")):
        return "fréquentiel"
    if stat.startswith("ac"):
        return "périodicité"
    if name.startswith("coord"):
        return "coordination"
    return "temporel"


X = extract_features(W_train)
X_test = extract_features(W_test)
le = LabelEncoder().fit(meta.label)
y = le.transform(train_windows.label)
groups = train_windows.subject_id.values
rec_ids = train_windows.recording_id.values
print(X.shape[1], "features :", pd.Series([feature_domain(c) for c in X.columns]).value_counts().to_dict())

# %% [markdown]
# ## Protocole de validation
#
# **À retenir :** aucun sujet n'est à la fois en entraînement et en validation, tout ce qui est appris est ré-ajusté
# dans chaque pli, et rien n'est ajusté sur le test.
#
# - **GroupKFold par `subject_id`** (5 plis). Les sujets du test sont absents du train, donc un sujet n'est
#   jamais à la fois en entraînement et en validation.
# - Toute étape apprise (standardisation, sélection, modèle) est dans un **Pipeline** ré-ajusté à chaque pli.
# - **Lissage contextuel** (autorisé par le règlement) : un enregistrement correspond à un seul exercice.
#   On moyenne donc les probabilités des fenêtres d'un même enregistrement. On compare trois variantes :
#   aucun lissage, moyenne glissante, moyenne sur l'enregistrement entier.

# %%
gkf = GroupKFold(n_splits=N_SPLITS)
FOLDS = list(gkf.split(X, y, groups))


def smooth(P, rec_ids, mode="recording"):
    """Lisse les probabilités dans chaque enregistrement (fenêtres triées par t_start)."""
    if mode == "none":
        return P
    g = pd.DataFrame(P).groupby(np.asarray(rec_ids), sort=False)
    if mode == "recording":
        return g.transform("mean").to_numpy()
    k = int(mode.replace("roll", ""))
    return g.transform(lambda s: s.rolling(k, center=True, min_periods=1).mean()).to_numpy()


def oof_proba(model, Xd=None):
    Xd = X if Xd is None else Xd
    P = np.zeros((len(Xd), len(le.classes_)))
    for tr, va in FOLDS:
        m = clone(model).fit(Xd.iloc[tr], y[tr])
        P[va] = m.predict_proba(Xd.iloc[va])
    return P


def scores(P, mode="recording"):
    pred = smooth(P, rec_ids, mode).argmax(1)
    return {"F1": f1_score(y, pred, average="macro"), "BalAcc": balanced_accuracy_score(y, pred)}


def report(name, P):
    r = {f"{k}_{m}": v for m in ["none", "roll5", "recording"] for k, v in scores(P, m).items()}
    print(f"{name:22s} F1 brut={r['F1_none']:.4f} | roll5={r['F1_roll5']:.4f} | enregistrement={r['F1_recording']:.4f}")
    return r


# %% [markdown]
# ## 4. Sélection de features
#
# **À retenir :** le bon nombre de features dépend du modèle : 30 pour la régression logistique, toutes (187) pour les arbres.
# Le SVM L1 sélectionne le mieux à petit K (0,917 contre 0,897 à K = 40) mais le moins stablement ; à K ≥ 80 les
# trois méthodes se valent.
#
# Méthode : `SelectFromModel(ExtraTrees)` placé **dans le Pipeline**, donc ré-ajusté à chaque pli
# (pas de fuite). On mesure l'impact du nombre de features K sur le score de validation,
# avec LightGBM comme modèle de référence. Ce K (règle de parcimonie : le plus petit K à moins de 0,005 du
# meilleur) sert aux modèles « par défaut ».
#
# **Le K optimal dépend du modèle.** En section 5, HyperOpt choisit K **pour chaque famille** en même temps que
# ses hyperparamètres : il garde **toutes les features (K = 187) pour les modèles d'arbres** et seulement
# **30 pour la régression logistique**. C'est cohérent : un modèle linéaire souffre des features redondantes
# ou bruitées, alors qu'une forêt choisit elle-même ses variables à chaque coupure et tire parti de la diversité.

# %%
def selector(k):
    return SelectFromModel(ExtraTreesClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
                           max_features=k, threshold=-np.inf)


LGB_BASE = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, class_weight="balanced", random_state=SEED, verbose=-1, n_jobs=-1)
sel_res = {}
for k in [20, 40, 80, 120, X.shape[1]]:
    pipe = Pipeline([("sel", selector(k)), ("clf", lgb.LGBMClassifier(**LGB_BASE))])
    sel_res[k] = report(f"K={k}", oof_proba(pipe))
sel_df = pd.DataFrame(sel_res).T
# Règle de parcimonie : le plus petit K dont le score est à moins de 0,005 du meilleur.
# Des écarts plus petits sont du bruit de validation (22 sujets) et ne justifient pas plus de features.
K_TOL = 0.005
K_BEST = int(min(k for k, v in sel_df["F1_recording"].items() if v >= sel_df["F1_recording"].max() - K_TOL))
print("\nK retenu :", K_BEST)
sel_df[["F1_none", "F1_recording"]].plot(marker="o", title="Impact du nombre de features (validation par sujet)")
plt.xlabel("K"); plt.ylabel("macro F1"); plt.show()

# %%
# Stabilité de la sélection : fréquence de chaque feature parmi les K retenues, pli par pli
sel_count = pd.Series(0, index=X.columns)
for tr, va in FOLDS:
    s = selector(K_BEST).fit(X.iloc[tr], y[tr])
    sel_count[X.columns[s.get_support()]] += 1
stable = sel_count[sel_count == N_SPLITS].index.tolist()
print(f"{len(stable)} features retenues dans les {N_SPLITS} plis sur {K_BEST}")
print("Domaines des features stables :", pd.Series([feature_domain(c) for c in stable]).value_counts().to_dict())

# %% [markdown]
# ### Comparaison de trois méthodes de sélection
# Les méthodes suggérées pour la sélection sont de trois types : **filtres** (une statistique calculée feature par
# feature, sans modèle), **wrappers** (on réentraîne un modèle pour chaque sous-ensemble) et méthodes **embarquées**
# (le modèle mesure lui-même l'utilité des features). On compare, avec le même LightGBM et les mêmes plis :
# - l'**importance ExtraTrees** (embarquée), notre méthode ;
# - l'**information mutuelle** (filtre) : ce que chaque feature, prise seule, apprend sur l'exercice ;
# - un **SVM linéaire avec pénalité L1** (embarquée) : la pénalité L1 ramène à zéro le coefficient des features
#   inutiles ; on classe les features par leur plus grand coefficient (en valeur absolue) sur les 7 exercices.
#
# Chaque classement est calculé **sur le pli d'entraînement seulement**, puis on garde les K premières features.
# Nous n'avons pas utilisé de wrapper (RFECV) : avec 187 features et une validation par sujet, il faudrait des
# centaines de réentraînements par pli, et HyperOpt joue déjà ce rôle en choisissant K avec le modèle (section 5).

# %%
from sklearn.feature_selection import mutual_info_classif
from sklearn.svm import LinearSVC


def rank_et(Xt, yt):
    return pd.Series(ExtraTreesClassifier(n_estimators=200, random_state=SEED, n_jobs=-1).fit(Xt, yt)
                     .feature_importances_, Xt.columns)


def rank_mi(Xt, yt):
    return pd.Series(mutual_info_classif(Xt, yt, random_state=SEED), Xt.columns)


def rank_l1(Xt, yt):
    svm = LinearSVC(penalty="l1", dual=False, C=0.01, class_weight="balanced", max_iter=5000)
    return pd.Series(np.abs(svm.fit(StandardScaler().fit_transform(Xt), yt).coef_).max(0), Xt.columns)


SEL_METHODS = {"importance ExtraTrees": rank_et, "information mutuelle": rank_mi, "SVM linéaire L1": rank_l1}
t0 = time.time()
SEL_RANKS = {n: [f(X.iloc[tr], y[tr]).sort_values(ascending=False).index for tr, _ in FOLDS]
             for n, f in SEL_METHODS.items()}
sel_cmp = {}
for n in SEL_METHODS:
    for k in [20, 40, 80, 120]:
        P = np.zeros((len(X), len(le.classes_)))
        for (tr, va), rk in zip(FOLDS, SEL_RANKS[n]):
            P[va] = lgb.LGBMClassifier(**LGB_BASE).fit(X.iloc[tr][rk[:k]], y[tr]).predict_proba(X.iloc[va][rk[:k]])
        sel_cmp[(n, k)] = {"F1_brut": scores(P, "none")["F1"], "F1_enregistrement": scores(P, "recording")["F1"]}
sel_cmp = pd.DataFrame(sel_cmp).T
print(f"Comparaison des méthodes de sélection : {time.time() - t0:.0f}s")
print(sel_cmp["F1_brut"].unstack(0).round(4).to_string())
for n in SEL_METHODS:
    print(f"{n:22s} : {len(set.intersection(*[set(r[:40]) for r in SEL_RANKS[n]]))} features du top 40 communes aux 5 plis")
top40 = {n: set(SEL_RANKS[n][0][:40]) for n in SEL_METHODS}
print("Features communes au top 40 des trois méthodes (pli 1) :", len(set.intersection(*top40.values())))
sel_cmp["F1_brut"].unstack(0).plot(marker="o", title="Méthode de sélection et nombre de features (LightGBM, par sujet)")
plt.xlabel("K"); plt.ylabel("macro F1 (fenêtres)"); plt.show()

# %% [markdown]
# **Lecture.**
# - **Avec peu de features, la méthode compte.** À K = 40, le SVM L1 donne 0,917, l'importance ExtraTrees 0,897
#   et l'information mutuelle 0,870. L'information mutuelle juge chaque feature **seule** : elle retient
#   plusieurs features qui disent la même chose (par exemple la moyenne, la médiane et le RMS d'un même axe) et
#   laisse de côté des features peu informatives seules mais utiles en combinaison. Le L1 fait l'inverse : entre
#   deux features redondantes, il en garde une.
# - **Avec beaucoup de features, les trois méthodes se valent** : 0,909 à 0,913 à K = 120. Or nos modèles
#   d'arbres finaux utilisent toutes les features (section 5) : pour eux, le choix de la méthode ne change rien.
# - **Stabilité.** Sur les 40 premières features, 33 sont communes aux 5 plis avec l'information mutuelle, 27
#   avec ExtraTrees et 21 seulement avec le L1. La méthode la plus performante est aussi la moins stable : entre
#   deux features corrélées, le L1 en choisit une un peu au hasard d'un pli à l'autre. Et les trois méthodes ne
#   s'accordent que sur 7 features de leur top 40 : il n'existe pas un « bon » petit ensemble de features, mais
#   plusieurs ensembles équivalents.
# - **Ce que nous en faisons.** Le L1 serait une piste pour la régression logistique de l'ensemble, qui utilise
#   30 features classées par ExtraTrees. Nous ne l'avons pas adoptée : le gain est de 0,019 avec un seul modèle et
#   une seule graine, ce qui n'a pas été validé par notre règle de décision (5 graines et LOSO, section 5). C'est
#   une perspective d'amélioration.

# %% [markdown]
# ## 5. Modélisation
#
# **À retenir :** HyperOpt règle le prétraitement et le modèle ensemble, avec la même validation par sujet. La configuration
# retenue (LogReg + RandomForest + ExtraTrees, plus un modèle de l'enregistrement entier) fait 3,2 erreurs sur 176
# en moyenne sur 5 graines contre 5,4, et 3 contre 6 en LOSO.
#
# Cinq familles de modèles : linéaire (régression logistique), à noyau (SVM RBF), à instances (k-NN),
# bagging d'arbres (Random Forest, Extra Trees) et boosting (LightGBM).
#
# ### Optimisation conjointe du prétraitement et du modèle avec HyperOpt
#
# **Pourquoi pas une recherche aléatoire ou une grille ?** Elles tirent les essais à l'aveugle (aléatoire) ou
# les essaient tous (grille, force brute). HyperOpt utilise **TPE** (*Tree-structured Parzen Estimator*) : après
# quelques essais, il sépare les meilleurs essais des autres, **estime la distribution** des hyperparamètres dans
# chacun des deux groupes, et propose le prochain essai là où le rapport « bons / mauvais » est le plus élevé.
# C'est-à-dire là où **la probabilité d'améliorer le score** (l'amélioration espérée) est la plus forte. Les essais
# se concentrent donc progressivement dans la bonne direction.
#
# **Un seul espace de recherche, arborescent.** HyperOpt choisit en même temps :
# - le **prétraitement** : la normalisation (`hp.choice` : standard, robuste aux valeurs extrêmes, ou aucune) et
#   le **nombre de features K** (`hp.choice` parmi 20, 30, 40, 60, 80, 120 et 187) ;
# - la **famille de modèle** (`hp.choice` parmi les 5) ;
# - les **hyperparamètres de cette famille**, dans un sous-espace qui n'est exploré que si la famille est choisie :
#   `hp.loguniform` pour les grandeurs sur plusieurs ordres de grandeur (C, gamma, taux d'apprentissage),
#   `hp.quniform` pour les entiers entre un minimum et un maximum (taille des feuilles, nombre d'arbres),
#   `hp.uniform` pour une proportion continue (part des features par arbre), `hp.choice` pour une liste de valeurs
#   (profondeur, `max_features`).
#
# **Objectif :** macro F1 des fenêtres, *out-of-fold*, avec **les mêmes plis GroupKFold par sujet** que partout
# ailleurs. On prend le score par fenêtre, plus continu que le score par enregistrement, qui avance par paliers.
# **Sans fuite :** pour chaque pli, l'importance des features (ExtraTrees) est calculée une seule fois sur les
# sujets d'entraînement, puis on garde les K premières, quel que soit K. C'est exactement ce que fait
# `SelectFromModel(max_features=K)` dans le Pipeline. `N_EVALS` = 200 essais, graine fixée.

# %%
from hyperopt import fmin, tpe, hp, STATUS_OK, Trials, space_eval

N_EVALS = int(os.environ.get("N_EVALS", 200))
K_GRID = [20, 30, 40, 60, 80, 120, X.shape[1]]
SCALERS = {"standard": StandardScaler, "robust": RobustScaler, "none": None}


def make_pipe(clf, k=None, scaler="standard"):
    steps = [("sel", selector(k or K_BEST))]
    if SCALERS[scaler] is not None:
        steps.append(("scale", SCALERS[scaler]()))
    return Pipeline(steps + [("clf", clf)])


def build(m, n_trees=300, proba=False):
    """Modèle d'une famille à partir d'un point de l'espace de recherche."""
    t = m["type"]
    if t == "logreg":
        return LogisticRegression(C=m["C"], max_iter=5000, class_weight="balanced")
    if t == "svm":
        return SVC(C=m["C"], gamma=m["gamma"], class_weight="balanced", probability=proba, random_state=SEED)
    if t in ("rf", "et"):
        cls, cw = (RandomForestClassifier, "balanced_subsample") if t == "rf" else (ExtraTreesClassifier, "balanced")
        return cls(n_estimators=n_trees, max_depth=m["max_depth"], min_samples_leaf=int(m["min_samples_leaf"]),
                   max_features=m["max_features"], class_weight=cw, n_jobs=-1, random_state=SEED)
    return lgb.LGBMClassifier(num_leaves=int(m["num_leaves"]), learning_rate=m["learning_rate"],
                              n_estimators=int(m["n_estimators"]), min_child_samples=int(m["min_child_samples"]),
                              colsample_bytree=m["colsample_bytree"], reg_lambda=m["reg_lambda"], subsample=0.8,
                              subsample_freq=1, class_weight="balanced", random_state=SEED, verbose=-1, n_jobs=-1)


# importance des features par pli, calculée sur les sujets d'entraînement uniquement
RANK = [np.argsort(-ExtraTreesClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
                   .fit(X.iloc[tr], y[tr]).feature_importances_, kind="stable") for tr, va in FOLDS]


def objective(cfg):
    pred = np.zeros(len(y), dtype=int)
    for (tr, va), rank in zip(FOLDS, RANK):
        cols = X.columns[rank[:cfg["K"]]]
        Xtr, Xva = X.iloc[tr][cols].values, X.iloc[va][cols].values
        if SCALERS[cfg["scaler"]] is not None:
            sc = SCALERS[cfg["scaler"]]().fit(Xtr)
            Xtr, Xva = sc.transform(Xtr), sc.transform(Xva)
        pred[va] = build(cfg["model"]).fit(Xtr, y[tr]).predict(Xva)
    return {"loss": -f1_score(y, pred, average="macro"), "status": STATUS_OK}


def tree_space(p):
    return {"max_depth": hp.choice(f"{p}_depth", [None, 6, 10, 16, 24]),
            "min_samples_leaf": hp.quniform(f"{p}_leaf", 1, 20, 1),
            "max_features": hp.choice(f"{p}_mf", ["sqrt", "log2", 0.3, 0.5])}


SPACE = {
    "scaler": hp.choice("scaler", ["standard", "robust", "none"]),
    "K": hp.choice("K", K_GRID),
    "model": hp.choice("model", [
        {"type": "logreg", "C": hp.loguniform("lr_C", np.log(1e-3), np.log(100))},
        {"type": "svm", "C": hp.loguniform("svm_C", np.log(0.1), np.log(300)),
         "gamma": hp.loguniform("svm_g", np.log(1e-4), np.log(0.3))},
        {"type": "rf", **tree_space("rf")},
        {"type": "et", **tree_space("et")},
        {"type": "lgb", "num_leaves": hp.quniform("lgb_nl", 4, 64, 1),
         "learning_rate": hp.loguniform("lgb_lr", np.log(0.01), np.log(0.2)),
         "n_estimators": hp.quniform("lgb_ne", 100, 600, 50),
         "min_child_samples": hp.quniform("lgb_mcs", 5, 80, 5),
         "colsample_bytree": hp.uniform("lgb_cs", 0.4, 1.0),
         "reg_lambda": hp.loguniform("lgb_l2", np.log(1e-3), np.log(10))},
    ]),
}

t0 = time.time()
trials = Trials()
fmin(objective, SPACE, algo=tpe.suggest, max_evals=N_EVALS, trials=trials,
     rstate=np.random.default_rng(SEED), show_progressbar=False)
print(f"HyperOpt : {N_EVALS} essais en {(time.time() - t0) / 60:.0f} min")

FAM_NAME = {"logreg": "LogReg", "svm": "SVM", "rf": "RandomForest", "et": "ExtraTrees", "lgb": "LightGBM"}
rows = []
for t in trials.trials:
    cfg = space_eval(SPACE, {a: b[0] for a, b in t["misc"]["vals"].items() if b})
    rows.append({"essai": t["tid"], "F1": -t["result"]["loss"], "scaler": cfg["scaler"], "K": cfg["K"],
                 "famille": FAM_NAME[cfg["model"]["type"]], "cfg": cfg})
T = pd.DataFrame(rows)
BEST_CFG = {fam: g.loc[g.F1.idxmax(), "cfg"] for fam, g in T.groupby("famille")}

fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
for fam, g in T.groupby("famille"):
    ax[0].scatter(g.essai, g.F1, s=12, label=fam)
ax[0].plot(T.essai, T.F1.cummax(), c="k", lw=1.5, label="meilleur jusqu'ici")
ax[0].set_ylim(T.F1.quantile(0.1), T.F1.max() + 0.005); ax[0].set_xlabel("essai"); ax[0].set_ylabel("macro F1 (OOF)")
ax[0].legend(fontsize=8); ax[0].set_title("Convergence de TPE")
pd.crosstab(T.essai // 50 * 50, T.famille).plot.bar(stacked=True, ax=ax[1], title="Familles essayées, par tranche de 50 essais")
plt.tight_layout(); plt.show()
top = T.nlargest(len(T) // 5, "F1")
print(f"Dans les {len(top)} meilleurs essais : normalisation {top.scaler.value_counts().to_dict()} | "
      f"K {top.K.value_counts().to_dict()} | famille {top.famille.value_counts().to_dict()}")
pd.DataFrame({fam: {"F1": round(g.F1.max(), 4), "essais": len(g), "normalisation": BEST_CFG[fam]["scaler"],
                    "K": BEST_CFG[fam]["K"],
                    "hyperparamètres": {k: (round(v, 4) if isinstance(v, float) else v)
                                        for k, v in BEST_CFG[fam]["model"].items() if k != "type"}}
              for fam, g in T.groupby("famille")}).T.sort_values("F1", ascending=False)

# %%
def tuned_pipe(fam, proba=False):
    c = BEST_CFG[fam]
    return make_pipe(build(c["model"], n_trees=500, proba=proba), k=c["K"], scaler=c["scaler"])


MODELS = {
    # paramètres par défaut, sélection K = K_BEST (section 4)
    "LogReg": make_pipe(LogisticRegression(C=0.5, max_iter=5000, class_weight="balanced")),
    "RandomForest": make_pipe(RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                                     class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)),
    "ExtraTrees": make_pipe(ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced",
                                                 n_jobs=-1, random_state=SEED)),
    "kNN": make_pipe(KNeighborsClassifier(n_neighbors=15, weights="distance")),
    # meilleure configuration HyperOpt de chaque famille (normalisation, K et hyperparamètres)
    **{f"{fam} (HyperOpt)": tuned_pipe(fam, proba=(fam == "SVM")) for fam in BEST_CFG},
}
OOF, RES = {}, {}
for name, model in MODELS.items():
    OOF[name] = oof_proba(model)
    RES[name] = report(name, OOF[name])

res = pd.DataFrame(RES).T.sort_values("F1_recording", ascending=False)
# Membres de l'ensemble : les familles LogReg + RandomForest + ExtraTrees (composition figée depuis la soumission 1 :
# un modèle linéaire et deux bagging d'arbres, qui se trompent différemment), dans leur configuration HyperOpt.
# On ne re-choisit pas les membres au classement : les écarts entre modèles voisins sont dans le bruit.
TOP = ["LogReg (HyperOpt)", "RandomForest (HyperOpt)", "ExtraTrees (HyperOpt)"]
print("Classement automatique (pour information) :", res.index[:3].tolist(), "| ensemble retenu :", TOP)
OOF["Ensemble top-3"] = np.mean([OOF[m] for m in TOP], axis=0)
RES["Ensemble top-3"] = report(f"Ensemble {TOP}", OOF["Ensemble top-3"])
res = pd.DataFrame(RES).T.sort_values("F1_recording", ascending=False)

# %% [markdown]
# ### Modèle au niveau de l'enregistrement
# Un enregistrement = un seul exercice. En plus des fenêtres, on décrit donc chaque **enregistrement entier**
# par la moyenne et l'écart-type de ses features de fenêtre (176 lignes en train), puis on entraîne les mêmes
# 3 modèles dessus. Les plis sont **les mêmes sujets** que pour les fenêtres.
# La prédiction finale est la moyenne de deux avis : « fenêtres lissées » (A) et « enregistrement entier » (B).
# Le règlement autorise explicitement d'exploiter le contexte de l'enregistrement entier.
#
# Unité qui compte vraiment : le **nombre d'enregistrements mal classés**, car le lissage rend toutes les
# fenêtres d'un enregistrement identiques.

# %%
W_REC = 0.5   # poids de l'avis « enregistrement entier » (fixé à 0,5, sans optimisation, pour limiter le sur-ajustement)


def rec_table(Xw, ids):
    g = Xw.groupby(np.asarray(ids), sort=False)
    return pd.concat([g.mean().add_suffix("__rmean"), g.std().fillna(0).add_suffix("__rstd")], axis=1)


R = rec_table(X, rec_ids)
r_index = R.index.to_numpy()
rec_first = train_windows.groupby("recording_id", sort=False)[["label", "subject_id"]].first().loc[r_index]
r_y = le.transform(rec_first.label)
row_of = {r: i for i, r in enumerate(r_index)}
win_to_rec = np.array([row_of[r] for r in rec_ids])
R_FOLDS = [(np.where(~rec_first.subject_id.isin(groups[va]))[0], np.where(rec_first.subject_id.isin(groups[va]))[0])
           for tr, va in FOLDS]                                   # mêmes sujets de validation que FOLDS

P_B = np.zeros((len(R), len(le.classes_)))
for tr, va in R_FOLDS:
    P_B[va] = np.mean([clone(MODELS[m]).fit(R.iloc[tr], r_y[tr]).predict_proba(R.iloc[va]) for m in TOP], axis=0)

OOF["Ensemble + enregistrement"] = (1 - W_REC) * smooth(OOF["Ensemble top-3"], rec_ids, "recording") + W_REC * P_B[win_to_rec]
RES["Ensemble + enregistrement"] = report("Ensemble + enregistrement", OOF["Ensemble + enregistrement"])


def n_wrong_recordings(P):
    d = pd.DataFrame({"rec": rec_ids, "y": y, "p": smooth(P, rec_ids, "recording").argmax(1)}).groupby("rec").first()
    return int((d.y != d.p).sum())


for name in ["Ensemble top-3", "Ensemble + enregistrement"]:
    RES[name]["Enreg_mal_classés"] = n_wrong_recordings(OOF[name])
    print(f"{name:28s} enregistrements mal classés : {RES[name]['Enreg_mal_classés']}/{len(R)}")
res = pd.DataFrame(RES).T.sort_values("F1_recording", ascending=False)

best_cfg = res[["F1_none", "F1_roll5", "F1_recording"]].stack().idxmax()
FINAL_MODEL, SMOOTH = best_cfg[0], best_cfg[1].replace("F1_", "")
print(f"\n→ Configuration finale : {FINAL_MODEL}, lissage = {SMOOTH}")
res.round(4)

# %% [markdown]
# ### Règle de décision : la configuration HyperOpt est-elle vraiment meilleure ?
# Fixée **avant** de voir les résultats : la recette complète (ensemble des fenêtres + modèle de l'enregistrement)
# avec les membres HyperOpt ne remplace la version par défaut que si elle fait moins d'erreurs **à la fois** en
# moyenne sur 5 graines (GroupKFold par sujet) **et** en Leave-One-Subject-Out (22 plis). Le LOSO est un découpage
# différent de celui sur lequel HyperOpt a été réglé : c'est le contrôle le plus important contre le
# sur-ajustement de la recherche. Unité : enregistrements mal classés sur 176.

# %%
from sklearn.model_selection import LeaveOneGroupOut


def wrong_recordings(member_names, folds, seed):
    """Recette complète (A + B, W_REC) avec une graine donnée → nombre d'enregistrements mal classés."""
    def seeded(name):
        m = clone(MODELS[name])
        m.set_params(sel__estimator__random_state=seed)
        if "random_state" in m.named_steps["clf"].get_params():
            m.set_params(clf__random_state=seed)
        return m
    P_A = np.zeros((len(X), len(le.classes_)))
    for tr, va in folds:
        P_A[va] = np.mean([seeded(n).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va]) for n in member_names], 0)
    P_Bs = np.zeros((len(R), len(le.classes_)))
    for tr, va in folds:
        vs = np.unique(groups[va])
        rtr, rva = np.where(~rec_first.subject_id.isin(vs))[0], np.where(rec_first.subject_id.isin(vs))[0]
        P_Bs[rva] = np.mean([seeded(n).fit(R.iloc[rtr], r_y[rtr]).predict_proba(R.iloc[rva]) for n in member_names], 0)
    P = (1 - W_REC) * smooth(P_A, rec_ids, "recording") + W_REC * P_Bs[win_to_rec]
    return n_wrong_recordings(P)


t0 = time.time()
LOSO_FOLDS = list(LeaveOneGroupOut().split(X, y, groups))
decision = {}
for label, names in [("par défaut (soumission 2)", ["LogReg", "RandomForest", "ExtraTrees"]), ("HyperOpt", TOP)]:
    by_seed = [wrong_recordings(names, FOLDS, s) for s in [42, 0, 1, 2, 3]]
    decision[label] = {"GKF5, graines 42/0/1/2/3": by_seed, "moyenne": np.mean(by_seed),
                       "LOSO": wrong_recordings(names, LOSO_FOLDS, SEED)}
decision = pd.DataFrame(decision).T
d, h = decision.loc["par défaut (soumission 2)"], decision.loc["HyperOpt"]
ADOPT = (h["moyenne"] < d["moyenne"]) and (h["LOSO"] < d["LOSO"])
print(f"({(time.time() - t0) / 60:.0f} min) Décision :",
      "configuration HyperOpt ADOPTÉE" if ADOPT else "configuration par défaut CONSERVÉE")
decision

# %% [markdown]
# ### Lecture des résultats de HyperOpt
#
# - **TPE a bien « choisi une direction ».** Les 20 premiers essais sont tirés au hasard, puis la recherche se
#   concentre : ExtraTrees reçoit 108 essais sur 200, et 39 des 40 meilleurs essais sont des ExtraTrees.
#   La convergence est rapide : 0,934 après 25 essais et 0,935 après 100.
# - **Prétraitement.** HyperOpt garde K = 187 pour les arbres et K = 30 avec une standardisation pour la
#   régression logistique (voir section 4). Pour les arbres, il a souvent retenu la normalisation « robuste »,
#   mais ce choix est **sans effet réel** : un arbre ne fait que comparer une feature à des seuils, et un
#   changement d'échelle ne modifie pas l'ordre des valeurs. Nous ne l'interprétons donc pas.
# - **Modèles.** Seul, l'ExtraTrees réglé atteint 0,969 après lissage sur l'enregistrement, contre 0,941 avec
#   les réglages par défaut : profondeur limitée à 16, `max_features = log2` et toutes les features.
# - **Limite de la recherche conjointe.** La régression logistique n'a reçu que 25 essais, et son meilleur réglage
#   (0,912 sur les fenêtres) est même en dessous du réglage par défaut (0,923). TPE a misé sur les familles les plus
#   prometteuses. On la garde dans l'ensemble pour la diversité (un modèle linéaire se trompe autrement que des
#   arbres), et c'est l'ensemble complet qui est jugé par la règle de décision.
# - **Décision.** La configuration HyperOpt fait **3,2 erreurs en moyenne sur 5 graines contre 5,4**, et
#   **3 contre 6 en LOSO** : mieux avec chaque graine, et sur un découpage où HyperOpt n'a pas été réglé.
#   **Elle est adoptée.** Le score reste un peu optimiste, puisque le réglage et la mesure utilisent les mêmes
#   plis GroupKFold : c'est pourquoi la décision exige aussi le LOSO.
# - **Sur le test**, cette configuration donne **exactement les mêmes prédictions** que notre soumission 2
#   (`experiments/exp_sub3_candidate.py`). Elle les rend en plus **stables** : avec 5 graines, plus aucun
#   enregistrement de test ne change d'étiquette, alors qu'un enregistrement hésitait avant (ex3 0,36 contre
#   ex5 0,38 ; maintenant ex3 0,35 contre 0,27).

# %% [markdown]
# ## 6. Résultats et analyse des erreurs
#
# **À retenir :** macro F1 0,977 en validation par sujet ; les exercices 1, 4, 6 et 7 sont parfaits. Les 3 enregistrements mal
# classés viennent de 2 sujets à l'exécution atypique (S29, S02) ; les 20 autres sujets ont un F1 de 1,000.

# %%
P_final = smooth(OOF[FINAL_MODEL], rec_ids, SMOOTH)
pred_final = P_final.argmax(1)
print(classification_report(y, pred_final, target_names=[f"ex{c}" for c in le.classes_], digits=3))
ConfusionMatrixDisplay.from_predictions(y, pred_final, display_labels=[f"ex{c}" for c in le.classes_],
                                        normalize="true", values_format=".2f", cmap="Blues")
plt.title(f"Matrice de confusion normalisée (OOF par sujet) — {FINAL_MODEL}"); plt.tight_layout(); plt.show()

cm = confusion_matrix(y, pred_final, normalize="true"); np.fill_diagonal(cm, 0)
pairs = sorted(((cm[i, j], le.classes_[i], le.classes_[j]) for i in range(len(cm)) for j in range(len(cm))), reverse=True)[:5]
print("Confusions les plus fréquentes (vrai → prédit) :")
for v, a, b in [q for q in pairs if q[0] > 0] or [(0, "-", "-")]:
    print(f"  ex{a} → ex{b} : {v:.1%}")

# %%
per_subj = pd.DataFrame({"subject": groups, "y": y, "p": pred_final}).groupby("subject").apply(
    lambda d: f1_score(d.y, d.p, average="macro")).sort_values()
print("F1 macro par sujet :", per_subj.describe().round(3).to_dict())
print("Sujets les plus faibles :", per_subj.head(5).round(3).to_dict())
per_subj.plot.bar(figsize=(11, 3), title="Macro F1 par sujet (validation)"); plt.axhline(per_subj.mean(), c="r", ls="--")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### Limites identifiées
#
# **1. Les erreurs se concentrent sur trois exercices.** Les exercices 1, 4, 6 et 7 sont reconnus sans erreur
# (F1 = 1,000). Les erreurs restantes concernent les exercices 2, 3 et 5 : ex5 → ex3 (6,6 % des fenêtres ex5),
# ex2 → ex3 (5,7 %) et ex3 → ex5 (4,2 %). L'ex3 et l'ex5 ont les F1 les plus bas (0,922 et 0,945). Comme le
# lissage rend toutes les fenêtres d'un enregistrement identiques, ces pourcentages correspondent en fait à
# **3 enregistrements mal classés sur 176**.
#
# **2. Ce ne sont pas des features manquantes, ce sont des exécutions atypiques**
# (`experiments/analyse_ex3_ex5.py`). Entre ex3 et ex5, la feature la plus discriminante est `wrist_y_rms`
# (d de Cohen = −4,5) : le poignet est presque immobile en ex3 et nettement actif en ex5. À l'intérieur d'un
# même sujet, cet ordre est respecté par **22 sujets sur 22**. Les 3 erreurs viennent de 2 sujets qui sortent de
# la norme du groupe :
# - **S02** fait l'ex3 avec un poignet aussi actif que son ex5 (`wrist_y_rms` 0,594 contre 0,599) : ces deux
#   enregistrements sont indiscernables avec ces capteurs ;
# - **S29** fait l'ex5 avec une amplitude de poignet faible (0,488, parmi les plus basses du groupe), et son
#   ex2 en bougeant à peine la cuisse (section 8.3) : les deux sont classés ex3.
#
# Ces 2 sujets ont les F1 les plus faibles (S29 : 0,642 ; S02 : 0,810). Les **20 autres sujets ont un F1 de
# 1,000**. Le réglage HyperOpt a corrigé les deux autres erreurs de la soumission 2 (S27 et S16, un ex5 chacun).
# La seule vraie parade serait de normaliser les signaux par sujet. Mais le test ne fournit pas l'identifiant du
# sujet, et regrouper les enregistrements de test pour le retrouver reviendrait à ajuster quelque chose sur le
# test, ce que le règlement interdit.
#
# **3. Variabilité attendue sur le test.** Le F1 par sujet a une médiane de 1,000 mais une moyenne de 0,975
# (écart-type 0,085) : le score global dépend surtout de la présence, ou non, de sujets atypiques dans le test.
# Avec environ 8 sujets de test (63 enregistrements, 8 par sujet en train), un ou deux enregistrements suffisent
# à déplacer le score de 1 à 2 points. C'est ce qu'on a observé : la validation donnait 0,956 et 0,964 pour les
# soumissions 1 et 2, le classement public 0,966 et 0,984.
#
# **4. Robustesse au tirage aléatoire.** Le tableau de décision (section 5) montre la variation due à la graine :
# 5 à 6 enregistrements mal classés pour la configuration par défaut, 3 à 4 pour la configuration HyperOpt.
# Une amélioration d'**un seul** enregistrement est donc dans le bruit. C'est pour cela que la famille
# « périodicité » (section 3) n'a pas été retenue malgré un premier résultat favorable, alors que le passage de
# 5,4 à 3,2 erreurs, confirmé en LOSO, l'a été.
#
# **5. Choix de configuration protégés contre le bruit.** Pour la même raison, le K des modèles par défaut suit
# une règle de parcimonie (section 4), la composition de l'ensemble est figée (section 5) et chaque changement
# passe par une règle de décision écrite à l'avance. Sans ces règles, des écarts de 0,0001 à 0,0002 suffisaient
# à changer toute la configuration.

# %% [markdown]
# ## 7. Fichier de soumission
#
# **À retenir :** le fichier produit est identique à notre meilleure soumission publique (0,98365).
#
# Réentraînement de la configuration finale sur **tout** le train, puis prédiction et lissage des fenêtres de test.

# %%
test_rec_ids = test_windows_sorted.recording_id.values
members = TOP if FINAL_MODEL in ("Ensemble top-3", "Ensemble + enregistrement") else [FINAL_MODEL]
P_test = np.mean([clone(MODELS[m]).fit(X, y).predict_proba(X_test) for m in members], axis=0)
if FINAL_MODEL == "Ensemble + enregistrement":
    R_test = rec_table(X_test, test_rec_ids)[R.columns]
    P_B_test = np.mean([clone(MODELS[m]).fit(R, r_y).predict_proba(R_test) for m in TOP], axis=0)
    rt_row = {r: i for i, r in enumerate(R_test.index)}
    P_test = (1 - W_REC) * smooth(P_test, test_rec_ids, "recording") + W_REC * P_B_test[[rt_row[r] for r in test_rec_ids]]
P_test = smooth(P_test, test_rec_ids, SMOOTH)

sub = pd.DataFrame({"window_id": test_windows_sorted.window_id, "label": le.inverse_transform(P_test.argmax(1))})
sub = sample_sub[["window_id"]].merge(sub, on="window_id", how="left")   # ordre officiel

assert sub.window_id.is_unique, "window_id dupliqués"
assert set(sub.window_id) == set(sample_sub.window_id), "fenêtres manquantes ou en trop"
assert sub.label.notna().all() and sub.label.isin(range(1, 8)).all(), "labels invalides"
sub.to_csv("submission.csv", index=False)
print("submission.csv :", sub.shape, "| distribution des prédictions :", sub.label.value_counts().sort_index().to_dict())
print(f"Temps total : {(time.time() - t_global) / 60:.1f} min")

# %% [markdown]
# ## 8. Interprétabilité (Track 4)
#
# **À retenir :** le modèle s'appuie surtout sur la cuisse (chute de F1 de 0,61 sans elle, 0,38 sans le poignet) et sur
# l'orientation des segments ; cette explication est stable sur 5 plis et 22 sujets. Une régression logistique L1
# lisible atteint 0,928 contre 0,977. Risque principal en usage réel : le placement des capteurs.
#
# ### 8.1 Modèle interprétable vs meilleur modèle
# Un arbre de décision peu profond et une régression logistique L1 (parcimonieuse) : combien de performance
# perd-on en échange d'un modèle lisible ? Le « meilleur modèle » de référence est la configuration finale
# (ensemble + modèle de l'enregistrement). Les explications portent sur l'**ExtraTrees
# réglé par HyperOpt** (sections 8.2 à 8.4) : c'est le meilleur modèle seul (0,969 après lissage) et un membre de
# l'ensemble final.

# %%
interp_models = {
    "Arbre (profondeur 4)": DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=SEED),
    "LogReg L1": Pipeline([("scale", StandardScaler()),
                           ("clf", LogisticRegression(penalty="l1", C=0.05, solver="saga", max_iter=5000,
                                                      class_weight="balanced"))]),
}
for name, m in interp_models.items():
    OOF[name] = oof_proba(m)
    RES[name] = report(name, OOF[name])
pd.DataFrame(RES).T.loc[[FINAL_MODEL, *interp_models], ["F1_none", "F1_recording"]].round(4)

# %%
tree = clone(interp_models["Arbre (profondeur 4)"]).fit(X, y)
print(export_text(tree, feature_names=list(X.columns), class_names=[f"ex{c}" for c in le.classes_]))

# %% [markdown]
# ### 8.2 Explication globale : permutation importance par groupe, sur les sujets de validation
# Principe : on mélange une information entre les fenêtres et on mesure la chute du macro F1 sur des **sujets non
# vus**. Plus la chute est forte, plus le modèle dépend de cette information.
#
# **Pourquoi par groupe ?** Nos features sont très corrélées (par exemple `wrist_y_mean`, `wrist_y_med` et
# `wrist_y_rms`). Si on n'en mélange qu'une, ses « jumelles » portent encore la même information et le score ne
# bouge presque pas : la permutation feature par feature sous-estime tout ce qui est redondant. On mélange donc
# **tout un groupe à la fois**, avec la même permutation des lignes pour garder la cohérence interne du groupe :
# un capteur entier, un axe, ou un domaine (posture, temporel, fréquentiel). On répond ainsi aux questions
# cliniques : que vaut le capteur de cuisse ? et le rythme du mouvement ?

# %%
# Modèle expliqué : ExtraTrees réglé par HyperOpt, le meilleur modèle seul et un membre de l'ensemble final.
# Sa configuration utilise K = 187 (toutes les features) ; la normalisation est sans effet sur des arbres.
EXPL = build(BEST_CFG["ExtraTrees"]["model"], n_trees=500)
t0 = time.time()
GROUPS = {}
for c in X.columns:
    sensor = c.split("_")[0]
    axis = c.split("_")[1] if c.split("_")[1] in ("x", "y", "z", "mag") else None
    for kind, val in [("capteur", sensor), ("axe", axis), ("domaine", feature_domain(c))]:
        if val is not None:
            GROUPS.setdefault((kind, val), []).append(c)

rng = np.random.default_rng(SEED)
drops = {g: [] for g in GROUPS}
FOLD_MODELS = []                       # gardés pour l'analyse de stabilité (section 8.4)
for tr, va in FOLDS:
    m = clone(EXPL).fit(X.iloc[tr], y[tr])
    FOLD_MODELS.append(m)
    Xva = X.iloc[va]
    base = f1_score(y[va], m.predict(Xva), average="macro")
    for g, cols in GROUPS.items():
        for _ in range(3):
            Xp = Xva.copy()
            Xp[cols] = Xva[cols].to_numpy()[rng.permutation(len(Xva))]     # même permutation pour tout le groupe
            drops[g].append(base - f1_score(y[va], m.predict(Xp), average="macro"))
gimp = pd.Series({g: np.mean(v) for g, v in drops.items()})
print(f"Permutation importance par groupe : {time.time() - t0:.0f}s")
for kind in ["capteur", "axe", "domaine"]:
    print(f"Chute de F1 en mélangeant chaque {kind} :",
          {k[1]: round(v, 3) for k, v in gimp[[g for g in gimp.index if g[0] == kind]].sort_values(ascending=False).items()},
          f"({', '.join(f'{k[1]}: {len(GROUPS[k])} features' for k in GROUPS if k[0] == kind)})")
fig, ax = plt.subplots(1, 3, figsize=(14, 3.5))
for a, kind in zip(ax, ["capteur", "axe", "domaine"]):
    sub = gimp[[g for g in gimp.index if g[0] == kind]]
    sub.index = [g[1] for g in sub.index]
    sub.sort_values().plot.barh(ax=a, title=f"Chute de macro F1 en mélangeant chaque {kind}")
plt.tight_layout(); plt.show()

# %%
m_full = clone(EXPL).fit(X, y)          # modèle sur tout le train : SHAP, PDP et ICE
try:
    import shap
    # TreeSHAP sur 500 arbres profonds est coûteux : échantillon de 50 fenêtres par exercice (graine fixée)
    shap_idx = train_windows.groupby("label").sample(50, random_state=SEED).index
    sv = shap.TreeExplainer(m_full).shap_values(X.loc[shap_idx])
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else sv          # (n, features, classes)
    mean_abs = pd.DataFrame(np.abs(sv).mean(0), index=X.columns, columns=[f"ex{c}" for c in le.classes_])
    print("Top 5 features (|SHAP| moyen) par exercice :")
    for c in mean_abs.columns:
        print(f"  {c}: {', '.join(mean_abs[c].nlargest(5).index)}")
    HAS_SHAP = True
except ImportError:
    print("shap non installé (pip install shap) : explications locales en mode simplifié")
    HAS_SHAP = False

# %% [markdown]
# **Dépendance partielle (PDP) et courbes ICE.** Les SHAP disent *quelles* features comptent ; la PDP dit
# *comment* : on fait varier une feature sur toute sa plage, à valeurs des autres features fixées, et on trace la
# probabilité moyenne de chaque exercice. Les courbes **ICE** font la même chose fenêtre par fenêtre : si elles
# sont parallèles, l'effet est le même pour tous ; si elles divergent, il dépend du contexte (sujet, autres
# features). On les trace pour les deux features clés : `wrist_y_rms` (orientation et activité du poignet) et
# `thigh_z_rms` (orientation de la cuisse).

# %%
from sklearn.inspection import partial_dependence

PDP_FEATS = ["wrist_y_rms", "thigh_z_rms"]
t0 = time.time()
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for a, f in zip(ax, PDP_FEATS):
    pdp = partial_dependence(m_full, X, [f], kind="average", grid_resolution=25)
    for c, curve in enumerate(pdp["average"]):
        a.plot(pdp["grid_values"][0], curve, label=f"ex{le.classes_[c]}")
    a.set(title=f"PDP : probabilité de chaque exercice selon {f}", xlabel=f, ylabel="probabilité moyenne")
ax[0].legend(ncol=2, fontsize=8)
plt.tight_layout(); plt.show()

# ICE : probabilité de l'ex5 selon wrist_y_rms, pour les fenêtres ex3 et ex5 (la confusion principale)
i35 = np.where(np.isin(le.classes_[y], [3, 5]))[0]
ice = partial_dependence(m_full, X.iloc[i35], ["wrist_y_rms"], kind="individual", grid_resolution=25)
c5 = int(np.where(le.classes_ == 5)[0][0])
curves, grid = ice["individual"][c5], ice["grid_values"][0]
fig, a = plt.subplots(figsize=(7, 4))
for lab, col in [(3, "tab:blue"), (5, "tab:orange")]:
    sel = le.classes_[y[i35]] == lab
    a.plot(grid, curves[sel][::5].T, color=col, alpha=0.15, lw=0.8)
    a.plot(grid, curves[sel].mean(0), color=col, lw=3, label=f"fenêtres ex{lab} (moyenne)")
a.set(title="ICE : P(ex5) selon wrist_y_rms", xlabel="wrist_y_rms", ylabel="P(ex5)"); a.legend()
plt.show()
ice_df = pd.DataFrame({"sujet": groups[i35], "exercice": le.classes_[y[i35]],
                       "P_ex5_bas": curves[:, 0], "P_ex5_haut": curves[:, -1]})
print(f"PDP + ICE : {time.time() - t0:.0f}s")
print(f"P(ex5) quand wrist_y_rms passe de {grid[0]:.2f} à {grid[-1]:.2f}, médiane par exercice :")
print(ice_df.groupby("exercice")[["P_ex5_bas", "P_ex5_haut"]].median().round(3).to_string())

# %% [markdown]
# **Lecture des PDP et ICE.**
# - **Les courbes moyennes (PDP) sont presque plates.** Faire varier `thigh_z_rms` sur toute sa plage déplace peu
#   la probabilité moyenne des exercices (de 0,11 à 0,21 au plus) : seule celle de l'**ex4** monte nettement
#   quand la cuisse est très inclinée, ce qui correspond à sa posture (médiane de `thigh_z_rms` : 0,89 en ex4,
#   contre 0,08 à 0,47 ailleurs). Ce n'est pas que la feature est inutile : **la même information est portée par
#   d'autres features** (moyenne, médiane, angles de la cuisse), qu'une PDP laisse inchangées. Changer une seule
#   feature crée une fenêtre « incohérente » que l'ExtraTrees, qui répartit sa décision sur 187 features, juge
#   d'après toutes les autres. C'est la même redondance que celle qui rendait la permutation feature par feature
#   illisible (section 8.2) : **une PDP sur une feature isolée sous-estime son rôle**, et l'explication par
#   groupes reste la plus fiable ici.
# - **Les courbes individuelles (ICE) de `wrist_y_rms` montrent un effet qui dépend du reste de la fenêtre**, sur
#   la confusion principale ex3/ex5. Pour une fenêtre ex5, la probabilité de l'ex5 passe de 0,86 à 0,98 quand on
#   fait varier l'activité du poignet du minimum au maximum ; pour une fenêtre ex3, elle reste faible (de 0,005 à
#   0,06). Le modèle ne décide donc pas sur cette seule feature : les autres informations, en particulier celles
#   de la cuisse, maintiennent une fenêtre ex3 en ex3 même si le poignet bouge beaucoup.
# - **Conséquence clinique** : un patient qui bouge un peu plus le bras en ex3 ne sera pas reclassé pour autant.
#   Pour basculer, comme S02 (section 6), il faut que plusieurs informations s'écartent ensemble de la norme.
#   Le modèle est donc robuste à une petite variation isolée.

# %% [markdown]
# ### 8.3 Deux explications locales : une bonne prédiction et une erreur
# Pour chaque fenêtre, le modèle expliqué (ExtraTrees réglé, toutes features) est celui du pli où son sujet
# était **en validation**. Les fenêtres sont choisies à partir de ses propres prédictions out-of-fold.

# %%
P_raw = oof_proba(EXPL)
conf = P_raw.max(1)
ok_idx = int(np.where(P_raw.argmax(1) == y, conf, -1).argmax())
err_idx = int(np.where(P_raw.argmax(1) != y, conf, -1).argmax())

for title, idx in [("BONNE prédiction (très confiante)", ok_idx), ("ERREUR (la plus confiante)", err_idx)]:
    if P_raw.argmax(1)[idx] == y[idx] and "ERREUR" in title:
        print("Aucune erreur en validation."); continue
    fold = next(i for i, (tr, va) in enumerate(FOLDS) if idx in va)
    tr = FOLDS[fold][0]
    m = clone(EXPL).fit(X.iloc[tr], y[tr])
    pred = m.predict(X.iloc[[idx]])[0]
    print(f"\n=== {title} — fenêtre {train_windows.window_id[idx]}, sujet {groups[idx]} : "
          f"vrai ex{le.classes_[y[idx]]}, prédit ex{le.classes_[pred]} ===")
    if HAS_SHAP:
        s = shap.TreeExplainer(m).shap_values(X.iloc[[idx]])
        s = np.stack(s, axis=-1)[0] if isinstance(s, list) else s[0]
        contrib = pd.Series(s[:, pred], index=X.columns)
    else:   # repli : écart standardisé de la fenêtre par rapport à la moyenne de la classe prédite
        mu, sd = X.iloc[tr][y[tr] == pred].mean(), X.iloc[tr].std() + 1e-9
        contrib = -((X.iloc[idx] - mu) / sd).abs()
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)
    print(pd.DataFrame({"contribution": top.round(3), "valeur": X.iloc[idx][top.index].round(3)}))
    proba = pd.Series(m.predict_proba(X.iloc[[idx]])[0], index=[f"ex{c}" for c in le.classes_])
    print("Probabilités :", proba.sort_values(ascending=False).head(3).round(3).to_dict())
    # repère : valeur médiane de ces features pour la vraie classe et la classe prédite (train du pli)
    med = X.iloc[tr].groupby(y[tr])[top.index[:4]].median().round(3)
    print("Médianes par exercice (vraie / prédite) :\n",
          med.loc[[y[idx], pred]].rename(index=lambda c: f"ex{le.classes_[c]}").drop_duplicates())
    same_rec = rec_ids == rec_ids[idx]
    rec_pred = smooth(OOF[FINAL_MODEL], rec_ids, "recording")[same_rec].argmax(1)
    print(f"Modèle final, enregistrement {rec_ids[idx]} entier (lissé) : prédit ex{le.classes_[rec_pred[0]]}")

# %% [markdown]
# **Remarque de lecture.** Les contributions SHAP sont petites (environ 0,02 chacune) : un ExtraTrees de
# 500 arbres qui voit les 187 features répartit sa décision sur beaucoup de features voisines. On lit donc
# **le groupe** des premières contributions plutôt qu'une feature isolée.
#
# **Lecture de la bonne prédiction** (sujet S11, ex6, probabilité 0,979). Les contributions décrivent deux choses.
# D'abord **l'orientation de la cuisse** : `thigh_x_rms` = 0,932, presque toute la gravité sur l'axe x (médiane ex6 :
# 0,935), avec très peu sur y et z (0,074 et 0,047). Ensuite **une cuisse immobile et un poignet très actif** : à
# peine 2,9 % de l'énergie de la cuisse sous 1 Hz (`thigh_x_band0.1-1`, médiane ex6 : 0,087), mais une énergie du
# poignet élevée (`wrist_y_specenergy` = 9,86, médiane 8,57). Le modèle reconnaît l'ex6 à une posture précise
# de la cuisse combinée à un travail du bras, ce qu'un observateur décrirait de la même façon.
#
# **Lecture de l'erreur** (sujet S29, vrai ex2, prédit ex3 avec une probabilité de 0,81). Les features qui
# poussent vers l'ex3 décrivent une **cuisse presque immobile et orientée comme en ex3** :
# - `thigh_x_band0.1-1` = 0,145 : la cuisse n'a presque pas de mouvement lent, comme en ex3 (médiane 0,367),
#   alors que l'ex2 en a beaucoup (0,903) ; `thigh_x_std` = 0,009 confirme qu'elle bouge à peine ;
# - `thigh_x_rms` = 0,826 et `thigh_y_rms` = 0,559 : l'orientation est plus proche de l'ex3
#   (médianes 0,691 et 0,611) que de l'ex2 (0,554 et 0,748).
#
# Autrement dit, **S29 fait l'ex2 en bougeant à peine la cuisse**, et ce qu'il fait ressemble réellement à
# l'ex3. Le contexte ne corrige pas cette erreur : le modèle final classe l'enregistrement entier
# (`rec_e78f1f1a6f`) en ex3. C'est l'un des 3 enregistrements mal classés de la section 6.
#
# **Ce que l'erreur enseigne.** L'erreur n'est pas un défaut de feature, c'est la conséquence d'une exécution
# atypique, la même tout au long de la séance. Cliniquement, c'est le cas le plus important : un patient qui
# n'arrive pas à mobiliser sa cuisse dans un exercice qui le demande. Le modèle ne le signale pas, il
# **reclasse** la séance dans un autre exercice. Un outil de suivi ne doit donc pas s'arrêter à l'étiquette
# prédite : une prédiction *différente de l'exercice prescrit* doit être vue comme une alerte
# (« exercice prescrit non reconnu ») à faire vérifier par un soignant.

# %% [markdown]
# ### 8.4 Stabilité des explications : d'un pli à l'autre et d'un sujet à l'autre
# Une explication n'est utile que si elle ne change pas avec les patients. On reprend la permutation par
# capteur de la section 8.2 avec les mêmes modèles (chacun entraîné sans les sujets qu'il évalue), et on la
# calcule **pli par pli**, puis **sujet par sujet** : pour chaque sujet, de combien chute la part de fenêtres
# bien classées si on mélange ses données de cuisse, ou de poignet ?

# %%
per_fold = pd.DataFrame({g[1]: np.reshape(drops[g], (len(FOLDS), -1)).mean(1)
                         for g in GROUPS if g[0] == "capteur"}, index=[f"pli {i + 1}" for i in range(len(FOLDS))])
print("Chute de macro F1 par capteur, pli par pli :\n", per_fold.round(3).to_string())

rng_s = np.random.default_rng(SEED + 1)
SENSOR_COLS = {g[1]: GROUPS[g] for g in GROUPS if g[0] == "capteur" and g[1] in ("thigh", "wrist")}
rows = []
for m, (tr, va) in zip(FOLD_MODELS, FOLDS):
    for sj in np.unique(groups[va]):
        idx = va[groups[va] == sj]
        Xs = X.iloc[idx]
        base = (m.predict(Xs) == y[idx]).mean()
        r = {"sujet": sj, "exactitude": base}
        for sname, cols in SENSOR_COLS.items():
            d = []
            for _ in range(3):
                Xp = Xs.copy()
                Xp[cols] = Xs[cols].to_numpy()[rng_s.permutation(len(Xs))]
                d.append(base - (m.predict(Xp) == y[idx]).mean())
            r[f"chute_{sname}"] = np.mean(d)
        rows.append(r)
subj_imp = pd.DataFrame(rows).set_index("sujet").sort_index()
print(f"\nLa cuisse compte plus que le poignet pour {(subj_imp.chute_thigh > subj_imp.chute_wrist).sum()} "
      f"sujets sur {len(subj_imp)}")
print(subj_imp.describe().loc[["mean", "std", "min", "max"]].round(3).to_string())
print("\nSujets les moins bien reconnus :\n", subj_imp.sort_values("exactitude").head(4).round(3).to_string())
subj_imp[["chute_thigh", "chute_wrist"]].plot.bar(figsize=(12, 3.5), title="Chute d'exactitude par sujet en mélangeant un capteur")
plt.ylabel("chute d'exactitude"); plt.tight_layout(); plt.show()

# %% [markdown]
# **Lecture.**
# - **D'un pli à l'autre, l'explication est stable.** Mélanger la cuisse coûte de 0,59 à 0,64 de macro F1 selon le
#   pli, le poignet de 0,35 à 0,42 : l'ordre est le même dans les 5 plis, avec des écarts faibles. La
#   coordination poignet-cuisse ne compte dans aucun pli.
# - **D'un sujet à l'autre aussi.** La cuisse compte plus que le poignet **pour les 22 sujets sur 22**. Le modèle
#   ne change pas de stratégie selon le patient : il applique la même logique à tous.
# - **Un sujet atypique fait-il basculer le modèle ?** Les sujets les moins bien reconnus (S29 : 79 % de fenêtres
#   justes avec l'ExtraTrees seul, S04 : 80 %, S19 : 84 %, S02 : 85 %) ne sont pas expliqués autrement : la cuisse
#   y reste la première information. Leurs erreurs ne viennent donc pas d'un modèle qui « change d'avis » pour
#   eux, mais de leur façon d'exécuter l'exercice (section 6). Pour S04 et S19, les erreurs sont isolées et le
#   lissage sur l'enregistrement les corrige toutes : leur F1 final est de 1,000. Pour S29, la chute due au
#   poignet est même plus faible que la moyenne (0,28 contre 0,38) : son poignet est peu informatif, ce qui
#   rejoint son ex5 exécuté avec un poignet peu actif.
# - **Limite** : 22 sujets, c'est peu pour conclure sur un patient très différent de tous ceux du train, par
#   exemple avec une pathologie. La stabilité mesurée ici vaut pour des sujets comparables à ceux de l'étude.

# %% [markdown]
# ### 8.5 Recherche de raccourcis : le modèle exploite-t-il un artefact ?
# Un modèle peut obtenir un bon score pour une mauvaise raison. Deux artefacts sont possibles ici :
# - **la durée de l'enregistrement** : si chaque exercice avait une durée typique, on pourrait le deviner sans
#   regarder le mouvement. Nos features sont calculées fenêtre par fenêtre et ne contiennent pas la durée, mais
#   on vérifie qu'elle ne porte pas d'information, et qu'aucune feature ne lui est liée par accident ;
# - **l'orientation du capteur** : traitée en section 8.6 (risque principal en usage réel).

# %%
rec_info = train_windows.groupby("recording_id").agg(n_fenetres=("label", "size"), exercice=("label", "first"),
                                                     sujet=("subject_id", "first"))
print("Nombre de fenêtres par enregistrement, par exercice :")
print(rec_info.groupby("exercice").n_fenetres.describe()[["min", "50%", "max"]].astype(int).T.to_string())
ry = rec_info.exercice.to_numpy()
pred_dur = np.empty_like(ry)
for tr, va in GroupKFold(n_splits=N_SPLITS).split(rec_info, ry, rec_info.sujet):
    t = DecisionTreeClassifier(max_depth=3, random_state=SEED).fit(rec_info[["n_fenetres"]].iloc[tr], ry[tr])
    pred_dur[va] = t.predict(rec_info[["n_fenetres"]].iloc[va])
print(f"\nPrédire l'exercice avec la seule durée (arbre, validation par sujet) : macro F1 = "
      f"{f1_score(ry, pred_dur, average='macro'):.3f} (hasard : {1 / len(le.classes_):.3f})")
n_win = train_windows.groupby("recording_id").label.transform("size")
corr_dur = X.corrwith(n_win).abs().sort_values(ascending=False)
print(f"Corrélation maximale entre une feature et la durée : {corr_dur.iloc[0]:.3f} ({corr_dur.index[0]})")
n_test = test_windows_sorted.groupby("recording_id").size()
print(f"Fenêtres par enregistrement : train médiane {int(rec_info.n_fenetres.median())}, "
      f"test médiane {int(n_test.median())} (min {n_test.min()}, max {n_test.max()})")

# %% [markdown]
# **Lecture.**
# - **La durée ne permet presque pas de deviner l'exercice** : macro F1 de 0,202 avec la durée seule, à peine
#   au-dessus du hasard (0,143). Six exercices sur sept ont la même durée typique (24 fenêtres, environ une
#   minute).
# - **Une exception : l'ex4.** Ses enregistrements sont nettement plus courts (11 fenêtres en médiane, environ
#   30 s). La durée seule ne reconnaît guère que lui (F1 de 0,83 pour l'ex4, 0,26 au mieux pour les autres).
# - **Le modèle ne peut pas exploiter cet indice.** Les features sont calculées fenêtre par fenêtre et ne
#   contiennent ni la durée ni la position de la fenêtre dans l'enregistrement. Le modèle de l'enregistrement
#   (section 5) n'utilise que des moyennes et des écarts-types de ces features, pas le nombre de fenêtres.
# - **La corrélation de 0,64 entre `thigh_z_rms` et la durée n'est pas une fuite.** Elle vient de l'ex4, à la
#   fois plus court et caractérisé par une cuisse très inclinée (médiane de `thigh_z_rms` : 0,89, contre 0,08 à
#   0,47 pour les autres exercices). Sans l'ex4, cette corrélation tombe à 0,02
#   (`experiments/exp_track4_extra.py`). C'est la posture qui reconnaît l'ex4, pas sa durée.
# - **Test** : 24 fenêtres par enregistrement en médiane, comme le train (23). Les enregistrements de test ne
#   présentent pas une structure de durée différente qui pourrait surprendre le modèle.

# %% [markdown]
# ### 8.6 Conclusion : quelle confiance accorder au modèle en contexte clinique ?
#
# **Ce sur quoi le modèle s'appuie** (permutation par groupe, section 8.2, sujets non vus). Sans le capteur de
# **cuisse**, le macro F1 chute de **0,61** ; sans le **poignet**, de **0,38**. Le modèle a donc besoin **des deux
# capteurs**, la cuisse portant l'essentiel. Par axe : z (−0,21), y (−0,16), x (−0,11), et seulement −0,03 pour la
# **norme**, qui ne dépend pas de l'orientation. Par domaine : temporel (−0,66), fréquentiel (−0,13), et
# « posture » presque nul. Ce dernier chiffre est trompeur : le RMS d'une accélération brute est dominé par la
# gravité (sur le train, `thigh_z_rms` est corrélé à 0,94 avec |`thigh_z_mean`|, `wrist_y_rms` à 0,97 avec
# |`wrist_y_mean`|). Quand on mélange le groupe « posture », les RMS, rangés dans « temporel », portent encore la
# même information. Les SHAP le confirment : `wrist_y_rms` et les RMS de la cuisse sont en tête pour presque
# tous les exercices. **Le modèle décide donc d'abord à partir de l'orientation des segments**, c'est-à-dire de
# la posture du patient, puis de l'intensité et du rythme du mouvement.
#
# **Ce qui est stable, et ce qui ne l'est pas.** Sur les trois modèles expliqués au cours du projet (deux
# LightGBM, puis cet ExtraTrees), la permutation **feature par feature** donnait des partages contradictoires entre
# capteurs (67/33, puis 34/66) : avec 187 features corrélées, mélanger une seule feature ne change presque rien.
# Seul point stable : `wrist_y_rms` et un RMS de la cuisse en tête. La permutation **par groupe** donne une réponse
# lisible et stable dans les 5 plis et pour les 22 sujets (section 8.4), et le modèle ne s'appuie pas sur la durée
# des enregistrements (section 8.5). Leçon : une explication globale n'est digne de confiance que si elle tient
# compte des corrélations entre features et reste stable quand on change de modèle ou de patients.
#
# **Est-ce cohérent avec la clinique ?** En grande partie, oui. Ce sont des exercices au sol, faits dans des
# positions de départ différentes : l'orientation de la cuisse et du poignet est un indice légitime, que
# l'on utiliserait aussi à l'œil. Le poignet sert ensuite à séparer des exercices que la cuisse ne suffit pas
# à distinguer : c'est exactement ce qui sépare l'ex3 (poignet presque immobile) de l'ex5 (poignet actif),
# avec un sens respecté chez les 22 sujets. L'arbre de profondeur 4 (section 8.1) raconte la même histoire
# avec des règles lisibles : sa première coupure est `thigh_z_rms`, et `wrist_y_rms` intervient aux niveaux
# suivants. Il atteint 0,80 de F1 (après lissage) contre 0,977 pour le modèle final : la lisibilité coûte
# 17 points. La régression logistique L1, lisible par ses coefficients, fait bien mieux : 0,928, soit 5 points
# seulement de moins que le modèle final. Si la lisibilité est prioritaire, c'est le compromis à retenir.
#
# **Le risque principal : le placement du capteur.** Une décision fondée sur l'orientation suppose que le
# capteur est posé comme dans le protocole d'acquisition. Les features dominantes mesurent l'inclinaison d'un
# axe du capteur par rapport à la gravité, et la permutation par groupe le chiffre : les axes pèsent bien plus
# que la norme (−0,21 pour z contre −0,03 pour la norme). Un capteur tourné, retourné ou mal fixé à domicile
# changerait ces valeurs sans que le patient change d'exercice. L'arbre lisible le montre aussi : une seule coupure sur
# `thigh_z_rms` sépare déjà deux groupes d'exercices. Nous avons testé des features invariantes à
# l'orientation (section 3) : elles dégradaient le score sur ce jeu de données (7 enregistrements mal classés
# contre 5), parce qu'ici le placement est standardisé. Elles redeviendraient pertinentes dans un déploiement
# réel.
#
# **Variabilité entre patients.** 20 sujets sur 22 sont reconnus sans erreur, mais 2 sujets concentrent toutes
# les erreurs (section 6), avec un F1 qui descend à 0,64. Le modèle reconnaît bien l'exercice *tel que la
# majorité l'exécute*. Il est moins fiable pour un patient qui l'exécute différemment, ce qui est justement le
# cas d'un patient en difficulté. L'erreur commentée en 8.3 en est l'exemple : S29 fait l'ex2 en mobilisant à
# peine la cuisse, et le modèle range la séance dans l'ex3 au lieu de signaler le problème.
#
# **Usage recommandé.**
# - **Oui** pour le *suivi de l'observance* : savoir si et combien de fois un patient fait ses exercices à
#   domicile, avec un taux d'erreur faible au niveau de la séance (3 enregistrements sur 176).
# - **Avec prudence** pour comparer les séances d'un même patient : il faut d'abord vérifier, en début de
#   suivi, que ses exercices sont bien reconnus.
# - **Non** pour une décision clinique sans supervision, ni pour juger la *qualité* d'exécution : le modèle
#   apprend à reconnaître l'exercice, pas à évaluer s'il est bien fait. Une exécution atypique peut même être
#   confondue avec un autre exercice, ce qui masquerait un problème au lieu de le signaler.
# - Prérequis : fixer et vérifier le placement des capteurs, et faire valider les erreurs par un soignant
#   pendant une phase pilote.
