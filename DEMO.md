# Guide de la démo (présentation du 15 décembre 2026)

Durée : environ 4 minutes. Présentée par Karima, diapositive 15.

## La veille

1. Installer les dépendances (une seule fois) :
   ```
   pip install -r requirements.txt
   ```
2. Lancer une fois l'évaluation, qui enregistre les modèles dans `models/` et remplit l'onglet « Résultats » :
   ```
   python src/evaluate.py
   ```
3. Lancer l'application et **tester tout le scénario ci-dessous**, en notant les verdicts obtenus :
   ```
   python src/app.py
   ```
4. Faire des **captures d'écran** de chaque onglet (plan B si l'ordinateur pose problème).
5. Garder ce fichier ouvert pour copier-coller les exemples : ne pas taper l'arabe en direct.

## Le jour J

- Lancer `python src/app.py` **10 minutes avant** et ouvrir http://127.0.0.1:7860 dans le navigateur.
- Zoom du navigateur à 125 % pour que la salle puisse lire.
- Pendant la présentation, basculer sur cet onglet à la diapositive 15, puis revenir aux diapositives.

## Scénario

### 1. Un tweet normal, puis un tweet haineux (1 min)
Onglet **Analyser** → liste « Ou charger un vrai tweet du jeu de validation » → **Tweet normal** →
« Charger un exemple aléatoire » → **Analyser**. Lire à voix haute l'étiquette humaine affichée.
Refaire avec **Tweet de haine**.

À dire : « Le modèle donne une probabilité pour chaque tâche, pas un jugement définitif. »

### 2. Pourquoi ce verdict ? (30 s)
Montrer le bloc « Pourquoi ce verdict ? » : les mots en rouge poussent vers « oui », en bleu vers « non ».
Choisir « Discours de haine » dans « Expliquer la décision pour » et relancer.

### 3. Le seuil (30 s)
Sur le même tweet, baisser le seuil à 0,3 puis le monter à 0,7.

À dire : « Plus bas, on détecte plus, mais avec plus de fausses alarmes. Ce choix appartient à l'humain. »

### 4. Le test de biais (1 min)
Onglet **Test de biais** → garder la phrase neutre `رأيت {X} في السوق اليوم` → **Lancer le test**.

À dire : « La phrase est neutre. Si le score change selon le groupe, le modèle réagit au mot et pas au sens.
C'est le biais du mot البنات que nous avons mesuré : 10 fausses alarmes sur 17 tweets normaux. »

### 5. Une erreur réelle (1 min)
Onglet **Analyser**, coller l'un de ces tweets du jeu de validation :

| Tweet | Étiquette humaine | Erreur de la baseline |
|---|---|---|
| `ابتلشت بالقرد 🐒 😅 القرد عاد نفسه فرد من العائله ! 😬` | Offensant | classé normal : insulte implicite |
| `داليا مبارك مادري ليش تقرفت😷` | Normal | classé offensant : dégoût sans insulte |
| `وانا وين ماروح الاقي سيرة راعي الكليجا😭 حتي بالدوام البنات يتكلمون فيه خلااص😖😤🔪.` | Normal | à vérifier la veille : mot « البنات » |

Ou choisir **Tweet avec le mot «البنات» (faiblesse connue)** dans la liste.

À dire : « Nous montrons volontairement une erreur : le modèle s'appuie sur des indices de surface. C'est
pour cela qu'un humain doit valider. »

## Si quelque chose ne marche pas

- L'application ne démarre pas : vérifier qu'on est dans le dossier du projet (`python src/app.py`), puis
  montrer les captures d'écran.
- Un exemple donne un résultat différent de ce qui est prévu : le dire calmement et l'expliquer
  (« le modèle est probabiliste ; c'est justement une limite que nous discutons »).
