# Détection du discours de haine et du langage offensant en arabe

**Projet 3 — NLP, Master Sciences et Ingénierie de Données (2026-2027)**
Équipe : Salma Charafi, Karima Zaou

Classifieur de tweets arabes en trois catégories — **normal**, **offensant**, **discours de haine** — avec une
application de modération interactive (Gradio). Le projet compare une approche classique
(TF-IDF + modèle linéaire) à un modèle pré-entraîné (AraBERT), analyse les erreurs et les biais,
et discute les limites éthiques de la modération automatique.

> ⚠️ Les prédictions du modèle **ne sont pas des jugements définitifs**. Elles peuvent être fausses
> (dialectes non vus, ironie, citations de propos haineux pour les dénoncer…) et ne doivent jamais servir
> à modérer de vrais utilisateurs sans relecture humaine. Voir [Éthique et limites](#éthique-et-limites).

---

## 1. Jeu de données

**OSACT 2022 Shared Task on Arabic Offensive Language and Hate Speech Detection** (proposé dans l'énoncé).

| Fichier | Tweets | Étiquettes |
|---|---|---|
| `data/raw/OSACT2022.txt` (entraînement) | 8 887 | oui |
| `data/raw/OSACT2022-sharedTask-dev.txt` (validation) | 1 270 | oui |
| `data/raw/OSACT2022-sharedTask-test-tweets.txt` (test) | 2 541 | **non** (étiquettes non fournies) |

Chaque tweet a 4 étiquettes : offensant (`OFF` / `NOT_OFF`), type de haine (`NOT_HS`, `HS1` race,
`HS2` religion, `HS3` idéologie, `HS4` handicap, `HS5` classe sociale, `HS6` genre), vulgaire, violence.
Les tweets sont déjà anonymisés (`@USER`, `URL`, `<LF>`). Ils sont majoritairement **saoudiens** (dialecte du Golfe).

Données **déséquilibrées** : 35,7 % de tweets offensants, **10,8 %** de tweets haineux
→ la métrique principale est le **macro-F1** (l'exactitude serait trompeuse : répondre toujours
« pas de haine » donne environ 90 % d'exactitude).

**Citation**

> Hamdy Mubarak, Hassan Al-Khalifa, AbdulMohsen Al-Thubaity. 2022. *Overview of OSACT5 Shared Task on
> Arabic Offensive Language and Hate Speech Detection.* Proceedings of the 5th Workshop on Open-Source
> Arabic Corpora and Processing Tools (OSACT 2022), LREC 2022, Marseille, pp. 162–166.

Les données appartiennent à leurs auteurs et sont fournies ici uniquement pour la reproductibilité
du projet académique ; consulter les conditions d'utilisation de l'atelier OSACT avant toute redistribution.

## 2. Pipeline NLP

```
texte brut ──► nettoyage ──► représentation ──► modèle ──► probabilités ──► verdict (seuil réglable)
```

1. **Prétraitement** (`src/preprocess.py`, même fonction partout) : suppression de `<LF>`, `RT`,
   `@USER`, `URL` ; hashtags découpés en mots ; suppression des diacritiques et du tatweel ;
   normalisation أ/إ/آ → ا et ى → ي ; réduction des lettres répétées (كوووول → كوول).
   Les emojis sont conservés : les retirer ne change pas le score (0,756 → 0,754).
2. **Représentation**
   - *Approche classique* : TF-IDF sur **n-grammes de caractères** (2 à 5). Plus robuste que les mots
     aux variations d'orthographe dialectale, aux préfixes collés (ال، و، ب) et aux fautes.
   - *Approche neuronale* : tokenisation sous-mots et représentations contextuelles d'**AraBERT**
     (`aubmindlab/bert-base-arabertv02-twitter`, pré-entraîné sur des tweets arabes) et **MARBERTv2**.
3. **Modèles** : LinearSVC et régression logistique (`class_weight="balanced"`) ; AraBERT / MARBERT
   affinés 3 époques avec une perte pondérée par classe. Hyperparamètres fixés à l'avance
   (pas de réglage sur le jeu de validation).
4. **Deux tâches binaires** : offensant / non offensant et haine / non haine. Verdict de l'application :
   *haine* si P(haine) ≥ seuil, sinon *offensant* si P(offensant) ≥ seuil, sinon *normal*.
   En bonus : classification fine du type de haine (HS1…HS6, sous-tâche C d'OSACT).

## 3. Résultats (jeu de validation, 1 270 tweets)

| Tâche | Modèle | macro-F1 | Précision (+) | Rappel (+) | F1 (+) |
|---|---|---|---|---|---|
| Offensant | TF-IDF + LinearSVC | 0,756 | 0,656 | 0,686 | 0,671 |
| Offensant | TF-IDF + régression logistique (démo) | 0,747 | 0,630 | 0,703 | 0,664 |
| Offensant | **AraBERT** (moyenne de 2 exécutions) | **0,830** | **0,742** | **0,806** | **0,772** |
| Haine | TF-IDF + LinearSVC | 0,750 | 0,516 | 0,578 | 0,545 |
| Haine | TF-IDF + régression logistique (démo) | 0,738 | 0,417 | 0,762 | 0,539 |
| Haine | **AraBERT** (moyenne de 2 exécutions) | **0,829** ± 0,016 | **0,621** | **0,789** | **0,692** |


Tableaux complets : `results/results_by_run.csv` (une ligne par exécution),
`results/results_summary.csv` (moyenne ± écart-type sur les seeds), matrices de confusion dans
`results/figures/`. Graphique de comparaison : `results/figures/comparison_models.png`.

![Comparaison des modèles](results/figures/comparison_models.png)

**Lecture.** AraBERT gagne environ **+7 points** de macro-F1 sur la détection du langage offensant et
**+9 points** sur la haine par rapport à la baseline TF-IDF. Le gain vient surtout de la classe minoritaire
(F1 haine : 0,55 → 0,69). AraBERT a été entraîné deux fois (deux seeds) : macro-F1 haine 0,841 et 0,818,
offensant 0,829 et 0,830. L'écart entre exécutions (±0,016) est bien plus petit que l'écart avec la baseline
(+8 à +9 points) : la supériorité d'AraBERT est solide.

## 4. Analyse des erreurs et des biais

- **Faux positifs liés aux emojis** : 😷 et 👎 apparaissent dans ~46 % de tweets offensants, mais les
  retirer ne change pas le score : le modèle ne s'appuie pas uniquement sur eux.
- **Biais du mot de groupe « البنات » (les filles)** : 59,5 % des tweets d'entraînement qui le contiennent
  sont étiquetés haine. Sur le jeu de validation, la baseline déclenche **10 fausses alarmes sur 17**
  tweets non haineux contenant ce mot, contre ~4 % pour les autres tweets. Le modèle apprend le mot, pas
  le sens. Taux de fausses alarmes sur ces 17 tweets : **94 %** (régression logistique), **59 %** (SVM), **29 % et 65 %** selon l'exécution d'AraBERT (moyenne 47 %) : le biais diminue mais reste instable, `results/group_word_test.csv` ; test interactif dans l'onglet
  « Erreurs et biais » de la plateforme.
- **Faux négatifs** : insultes implicites, ironie, mots rares ou mal orthographiés.
  Listes complètes : `results/errors_off_*.csv` et `results/errors_hs_*.csv`.
- **Cas difficiles réels** : un tweet de dégoût sans insulte classé offensant, une insulte implicite
  (comparaison avec un singe) non détectée, une critique des médias contenant « سعوديه » classée haineuse.

## 5. Application de démonstration

```bash
pip install -r requirements.txt
python src/evaluate.py      # (re)calcule tous les résultats et enregistre les modèles dans models/
python src/app.py           # ouvre http://127.0.0.1:7860
```

Onglets :
1. **Modération** : AraBERT (modèle principal) et TF-IDF côte à côte, probabilités, explication mot
   par mot (on retire chaque mot et on mesure l'effet), vrais tweets du jeu de validation avec leur étiquette humaine.
2. **Comparaison des modèles** : graphique et tableau des métriques (macro-F1, précision, rappel, F1),
   métriques recalculées en direct (avec temps par tweet) et matrices de confusion.
3. **Erreurs et biais** : test de biais en direct, biais « البنات » mesuré, faux positifs et faux négatifs.
4. **À propos et éthique**.

**Utiliser AraBERT dans la démo.** Exécuter `notebooks/03_train_arabert_colab.ipynb` sur Colab (GPU T4,
environ 20 minutes), décompresser `arabert_models.zip` dans le dossier du projet (dossiers `models/arabert_off`
et `models/arabert_hs`) et installer `torch` et `transformers` (version CUDA pour utiliser une carte NVIDIA).
Avec un GPU NVIDIA, `python src/train_arabert.py` entraîne aussi directement en local. L'application charge
AraBERT automatiquement (sur GPU si disponible) ; sinon elle utilise la baseline seule (forcer avec
`DEMO_BACKEND=tfidf`). Les modèles (~270 Mo chacun) ne sont pas versionnés sur GitHub.

## 6. Structure du dépôt

```
data/raw/                 OSACT 2022 (train, dev, test sans étiquettes)
data/processed/           textes nettoyés + étiquettes binaires (off, hs)
notebooks/01_explore.ipynb        exploration, prétraitement, baseline, analyse d'erreurs et de biais
notebooks/03_train_arabert_colab.ipynb  entraînement d'AraBERT sur Colab en un clic
notebooks/02_colab_pipeline.ipynb baselines + AraBERT + MARBERT (3 seeds), test de biais, export des modèles
src/preprocess.py         fonction de nettoyage partagée
src/evaluate.py           évaluation complète, figures, erreurs, biais, sauvegarde des modèles
src/app.py                plateforme Gradio (AraBERT + TF-IDF côte à côte)
src/train_arabert.py      entraînement d'AraBERT (offensant + haine) → models/
results/                  prédictions, tableaux et figures
```

## Éthique et limites

- **Pas un jugement définitif** : l'application affiche des probabilités et un avertissement permanent.
  Une décision de modération doit toujours être relue par un humain.
- **Biais envers les groupes** : un modèle qui associe un mot de groupe (femmes, nationalités, religions)
  à la haine peut censurer les conversations normales — voire celles des personnes visées.
- **Contre-discours** : citer un propos haineux pour le dénoncer est souvent classé comme haineux.
- **Couverture dialectale** : entraîné surtout sur des tweets saoudiens ; le comportement sur d'autres
  dialectes (maghrébins, levantins) et sur l'arabizi n'a pas été évalué.
- **Subjectivité des étiquettes** : ce qui est « offensant » dépend du contexte et de l'annotateur.
- **Évaluation** : pas d'étiquettes pour le jeu de test officiel, donc toutes les mesures portent sur le
  jeu de validation. Les hyperparamètres ont été fixés à l'avance pour limiter le sur-ajustement.
- **Pistes** : des données d'autres dialectes, annotation par plusieurs personnes avec mesure
  d'accord, calibration des probabilités, augmentation de données contre-factuelle pour réduire le biais
  des mots de groupe.
