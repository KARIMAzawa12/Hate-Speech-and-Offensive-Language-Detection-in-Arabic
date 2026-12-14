# Guide de la démo (présentation du 15 décembre 2026)

Durée : environ 4 minutes. Présentée par Karima, diapositive 15.

## Préparation (une seule fois)

1. **Entraîner AraBERT sur Colab** (GPU gratuit, environ 20 minutes) : ouvrir
   `notebooks/03_train_arabert_colab.ipynb` dans Colab, choisir le GPU T4, puis « Tout exécuter ».
   Dézipper le fichier `arabert_models.zip` téléchargé dans le dossier du projet.
2. Sur le PC :
   ```
   pip install -r requirements.txt
   pip install torch transformers
   python src/evaluate.py           # recalcule tous les résultats, figures et tests de biais
   ```

Sur un PC avec GPU NVIDIA, on peut aussi lancer directement `python src/train_arabert.py`
(sur processeur seul, compter 6 à 8 heures).
Sans AraBERT, la plateforme fonctionne avec la baseline TF-IDF seule et l'indique en haut de la page.

## Le jour J

- Lancer `python src/app.py` **10 minutes avant** (le chargement d'AraBERT prend un peu de temps),
  puis ouvrir http://127.0.0.1:7860.
- Zoom du navigateur à 125 % pour que la salle puisse lire.
- Garder des captures d'écran de chaque onglet en secours.

## La plateforme : 4 onglets

| Onglet | Exigence de l'énoncé |
|---|---|
| 1 · Modération | Interface qui prédit une catégorie pour un message ; prédictions non définitives |
| 2 · Évaluation | Métriques adaptées et comparaison des deux approches (TF-IDF contre AraBERT) |
| 3 · Erreurs et biais | Faux positifs, faux négatifs et biais potentiels |
| 4 · À propos et éthique | Données, pipeline, implications éthiques de la modération automatique |

## Scénario

### 1. Modération : un cas simple (1 min)
Onglet **1 · Modération** → cliquer l'exemple **Normal**, puis l'exemple **Discours de haine**.
Chaque clic analyse directement le message avec **les deux modèles côte à côte** :
- à gauche, **AraBERT** (modèle principal) ;
- à droite, **TF-IDF** (baseline, pour comparaison).

À dire : « Le modèle donne des probabilités, pas un jugement. L'étiquette humaine est affichée pour comparer. »

### 2. Pourquoi ce verdict ? (30 s)
Montrer « Quels mots ont pesé ? » : rouge = pousse vers « oui », bleu = vers « non ».
On retire chaque mot et on mesure l'effet sur la probabilité.

### 3. Un cas difficile (1 min)
Cliquer **cas difficile : insulte implicite** (`ابتلشت بالقرد…`) ou **dégoût sans insulte**.

À dire : « Le modèle s'appuie sur des indices de surface ; l'implicite et l'intention restent difficiles.
C'est pour cela qu'un humain doit valider. »

### 4. Évaluation (30 s)
Onglet **2 · Évaluation** : tableau des macro-F1. AraBERT gagne 7 à 9 points sur la baseline.

### 5. Biais (1 min)
Onglet **3 · Erreurs et biais** → **Lancer le test**. La phrase est neutre ; comparer le score de البنات
avec les autres groupes, pour les deux modèles. Puis montrer le tableau du biais mesuré sur le jeu de
validation (fausses alarmes sur les tweets normaux contenant « البنات »).

À dire : « Le modèle classique réagit au mot ; AraBERT, qui lit le contexte, réduit ce biais sans le supprimer. »

### 6. Conclusion (15 s)
Onglet **4 · À propos et éthique** : « Le modèle propose, l'humain décide. »

## Si quelque chose ne marche pas

- L'application ne démarre pas : vérifier qu'on est dans le dossier du projet, relancer `python src/app.py`.
  Si Windows bloque une bibliothèque (« Application Control policy »), relancer la commande.
- AraBERT ne se charge pas : la plateforme passe sur TF-IDF seul ; le dire et montrer l'onglet Évaluation.
- Un résultat inattendu : l'expliquer calmement (« c'est justement une limite que nous discutons »).
