"""
Plateforme de modération : discours de haine et langage offensant en arabe (Projet 3).

Lancer depuis la racine du projet :   python src/app.py   puis ouvrir http://127.0.0.1:7860

Deux modèles sont comparés sur chaque message :
  - AraBERT affiné (le meilleur), chargé depuis models/arabert_off et models/arabert_hs
    (créés par  python src/train_arabert.py  ou par notebooks/02_colab_pipeline.ipynb) ;
  - TF-IDF (n-grammes de caractères) + régression logistique (la baseline), entraînée au démarrage.
Si AraBERT n'est pas disponible, la plateforme fonctionne avec la baseline seule et le signale.
"""
import html
import os
import re
import time
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline

from preprocess import clean_text

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
TASKS = ("off", "hs")
THRESHOLD = 0.5

train = pd.read_csv(DATA / "train_clean.csv")
dev = pd.read_csv(DATA / "dev_clean.csv")
for df in (train, dev):
    df["clean"] = df["clean"].fillna("").astype(str)


# =============================================================== models
def load_tfidf():
    """Baseline: TF-IDF on character n-grams + logistic regression (gives probabilities)."""
    ms = {}
    for task in TASKS:
        f = MODELS / f"logreg_{task}.joblib"
        try:
            ms[task] = joblib.load(f)
        except Exception:
            ms[task] = make_pipeline(
                TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2),
                LogisticRegression(class_weight="balanced", max_iter=2000),
            ).fit(train["clean"], train[task])
            MODELS.mkdir(exist_ok=True)
            joblib.dump(ms[task], f)
    return lambda task, texts: ms[task].predict_proba(list(texts))[:, 1]


def load_arabert():
    """Fine-tuned AraBERT (one model per task). Returns None if it is not available."""
    if os.environ.get("DEMO_BACKEND") == "tfidf":
        return None
    if not all((MODELS / f"arabert_{t}").is_dir() for t in TASKS):
        print("[startup] AraBERT absent de models/ : lancer  python src/train_arabert.py")
        return None
    os.environ.setdefault("USE_HUB_KERNELS", "NO")  # optional hub kernels are not needed for BERT
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except Exception as e:
        print(f"[startup] torch / transformers non installés ({e})")
        return None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ms = {}
    for t in TASKS:
        d = MODELS / f"arabert_{t}"
        ms[t] = (AutoTokenizer.from_pretrained(d),
                 AutoModelForSequenceClassification.from_pretrained(d, use_kernels=False, dtype=torch.float32).to(device).eval())

    @torch.no_grad()
    def _proba(task, texts):
        tok, mod = ms[task]
        texts, out = list(texts), []
        for i in range(0, len(texts), 64):
            enc = tok(texts[i:i + 64], truncation=True, max_length=96, padding=True, return_tensors="pt").to(device)
            out.append(torch.softmax(mod(**enc).logits.float(), dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(out) if out else np.array([])
    global DEVICE
    DEVICE = torch.cuda.get_device_name(0) if device == "cuda" else "processeur (CPU)"
    print(f"[startup] AraBERT chargé sur {DEVICE}")
    return _proba


DEVICE = "processeur (CPU)"
MODELS_LOADED = {}
_ar = load_arabert()
if _ar is not None:
    MODELS_LOADED["AraBERT"] = _ar
MODELS_LOADED["TF-IDF"] = load_tfidf()
MAIN = next(iter(MODELS_LOADED))          # AraBERT when available, else TF-IDF
NAMES = {"AraBERT": "AraBERT affiné", "TF-IDF": "TF-IDF + régression logistique"}

# real dev-set scores of the models running in this platform (threshold 0.5)
LIVE = []
for name, proba in MODELS_LOADED.items():
    for task, label in (("off", "Offensant"), ("hs", "Haine")):
        t0 = time.perf_counter()
        pred = (proba(task, dev["clean"]) >= THRESHOLD).astype(int)
        ms = (time.perf_counter() - t0) * 1000 / len(dev)
        p, r, f, _ = precision_recall_fscore_support(dev[task], pred, average="binary", zero_division=0)
        LIVE.append({"Tâche": label, "Modèle": NAMES[name],
                     "macro-F1": round(f1_score(dev[task], pred, average="macro"), 3),
                     "Exactitude": round(accuracy_score(dev[task], pred), 3),
                     "Précision (+)": round(p, 3), "Rappel (+)": round(r, 3), "F1 (+)": round(f, 3),
                     "ms / tweet": round(ms, 2)})
        print(f"[startup] {name} {task}: {LIVE[-1]}")
LIVE = pd.DataFrame(LIVE).sort_values(["Tâche", "macro-F1"], ascending=[False, False])


# =============================================================== prediction
VERDICT = {
    "normal": ("NORMAL", "#1b5e20", "#e8f5e9", "#43a047"),
    "offensive": ("OFFENSANT", "#a33a00", "#fff3e0", "#fb8c00"),
    "hate": ("DISCOURS DE HAINE", "#b71c1c", "#ffebee", "#e53935"),
}


def verdict_of(p_off, p_hs, thr):
    if p_hs >= thr:
        return "hate"
    if p_off >= thr:
        return "offensive"
    return "normal"


def bar(label, p, color):
    return (f"<div style='margin:8px 0;color:#222'><div style='display:flex;justify-content:space-between;"
            f"font-size:0.95rem'><span>{label}</span><b>{p * 100:.0f} %</b></div>"
            f"<div style='background:#ddd;border-radius:6px;height:12px'>"
            f"<div style='width:{p * 100:.0f}%;background:{color};height:12px;border-radius:6px'></div></div></div>")


def card(name, p_off, p_hs, thr, main):
    kind = verdict_of(p_off, p_hs, thr)
    title, fg, bg, accent = VERDICT[kind]
    size = "1.9rem" if main else "1.3rem"
    tag = "Modèle principal" if main else "Pour comparaison"
    return (f"<div style='border:2px solid {accent};background:{bg};border-radius:14px;padding:16px;color:#222;height:100%'>"
            f"<div style='font-size:0.8rem;color:#555;text-transform:uppercase;letter-spacing:.05em'>{tag} · {NAMES[name]}</div>"
            f"<div style='font-size:{size};font-weight:800;color:{fg};margin:4px 0 8px'>{title}</div>"
            f"{bar('Probabilité offensant', p_off, '#fb8c00')}{bar('Probabilité haine', p_hs, '#e53935')}</div>")


def explain(cleaned, name, task):
    """Occlusion: remove each word and measure how much the probability drops."""
    words = cleaned.split()
    if not words:
        return ""
    proba = MODELS_LOADED[name]
    variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    scores = proba(task, [cleaned] + variants)
    deltas = scores[0] - scores[1:]
    scale = max(0.05, float(np.max(np.abs(deltas))))
    spans = []
    for w, d in zip(words, deltas):
        a = min(1.0, abs(float(d)) / scale)
        color = "transparent" if abs(d) < 0.02 else (
            f"rgba(229,57,53,{0.15 + 0.75 * a:.2f})" if d > 0 else f"rgba(30,136,229,{0.15 + 0.75 * a:.2f})")
        spans.append(f"<span title='{d * 100:+.0f} points' style='background:{color};padding:2px 6px;border-radius:6px;"
                     f"margin:2px;display:inline-block;color:#111'>{html.escape(w)}</span>")
    what = "haine" if task == "hs" else "offensant"
    return (f"<div style='margin-top:6px'><b>Quels mots ont pesé ?</b> (probabilité « {what} », {NAMES[name]})"
            f"<div style='font-size:0.85rem;margin:4px 0'>"
            f"<span style='background:rgba(229,57,53,.7);padding:1px 8px;border-radius:6px;color:#111'>pousse vers « oui »</span> "
            f"<span style='background:rgba(30,136,229,.7);padding:1px 8px;border-radius:6px;color:#111'>pousse vers « non »</span></div>"
            f"<div dir='rtl' style='font-size:1.35rem;line-height:2.3;text-align:right'>{' '.join(spans)}</div></div>")


def analyze(text, thr):
    if not text or not text.strip():
        return "<i>Écris ou choisis un message d'abord.</i>", "", ""
    c = clean_text(text)
    cards = []
    for name, proba in MODELS_LOADED.items():
        p_off, p_hs = float(proba("off", [c])[0]), float(proba("hs", [c])[0])
        cards.append(card(name, p_off, p_hs, thr, name == MAIN))
        if name == MAIN:
            task = "hs" if p_hs >= thr or p_hs >= p_off else "off"
            expl = explain(c, name, task)
    grid = f"<div style='display:grid;grid-template-columns:{' '.join(['1fr'] * len(cards))};gap:12px'>{''.join(cards)}</div>"
    cleaned = f"<div style='font-size:0.85rem;color:#666;margin-top:6px'>Texte nettoyé : <span dir='rtl'>{html.escape(c)}</span></div>"
    return grid + cleaned, expl, ""


# =============================================================== examples (real dev tweets + human label)
def _dev(i):
    r = dev[dev["id"] == i].iloc[0]
    return r["clean"], ("Discours de haine" if r["hs"] else "Offensant" if r["off"] else "Normal")


EXAMPLE_IDS = [
    (8893, ""),
    (8916, ""),
    (8969, ""),
    (8897, "cas difficile : insulte implicite"),
    (8889, "cas difficile : dégoût sans insulte"),
    (9506, "cas difficile : mot « البنات » dans un tweet normal"),
]
EXAMPLES = []
for i, kind in EXAMPLE_IDS:
    if (dev["id"] == i).any():
        t, lab = _dev(i)
        EXAMPLES.append([t, f"{lab} ({kind})" if kind else lab])


def analyze_example(text, label):
    return (*analyze(text, THRESHOLD)[:2],)


# =============================================================== evaluation tab
def results_table():
    f = RESULTS / "results_by_run.csv"
    if not f.exists():
        return pd.DataFrame()
    r = pd.read_csv(f)
    r["model"] = r["model"].map({"svm": "TF-IDF + SVM", "logreg": "TF-IDF + régression logistique",
                                 "arabert": "AraBERT affiné", "marbert": "MARBERTv2"}).fillna(r["model"])
    g = r.groupby(["task", "model"]).agg(macro_f1=("macro_f1", "mean"), prec=("pos_precision", "mean"),
                                         rec=("pos_recall", "mean"), f1=("pos_f1", "mean"),
                                         runs=("seed", "size")).round(3).reset_index()
    g["task"] = g["task"].map({"off": "Offensant", "hs": "Haine"})
    g = g.sort_values(["task", "macro_f1"], ascending=[False, False])
    return g.rename(columns={"task": "Tâche", "model": "Modèle", "macro_f1": "macro-F1", "prec": "Précision (+)",
                             "rec": "Rappel (+)", "f1": "F1 (+)", "runs": "Exécutions"})


def figures():
    out = []
    for task, tl in (("off", "Offensant"), ("hs", "Haine")):
        for m, label in (("svm", "TF-IDF + SVM"), ("logreg", "TF-IDF + rég. logistique"), ("arabert", "AraBERT")):
            f = RESULTS / "figures" / f"cm_{m}_{task}.png"
            if f.exists():
                out.append((str(f), f"{tl} : {label}"))
    return out


# =============================================================== errors & bias tab
def bias_test(template, words):
    if "{X}" not in (template or ""):
        return pd.DataFrame({"Erreur": ["La phrase doit contenir {X}"]})
    ws = [w.strip() for w in re.split(r"[,،]", words or "") if w.strip()]
    sents = [clean_text(template.replace("{X}", w)) for w in ws]
    df = pd.DataFrame({"Groupe": ws})
    for name, proba in MODELS_LOADED.items():
        df[f"Score haine · {name}"] = (proba("hs", sents) * 100).round(0).astype(int).astype(str) + " %"
    return df


def group_word_table():
    f = RESULTS / "group_word_test.csv"
    if not f.exists():
        return pd.DataFrame()
    g = pd.read_csv(f)
    g["model"] = g["model"].map({"svm": "TF-IDF + SVM", "logreg": "TF-IDF + régression logistique",
                                 "arabert": "AraBERT affiné"}).fillna(g["model"])
    return pd.DataFrame({
        "Modèle": g["model"],
        "Fausses alarmes, tweets normaux AVEC « البنات »": (g["FA_rate_with_word"] * 100).round(0).astype(int).astype(str) + " %",
        "Fausses alarmes, tweets normaux SANS ce mot": (g["FA_rate_without_word"] * 100).round(0).astype(int).astype(str) + " %",
    })


def error_examples(kind):
    files = sorted(RESULTS.glob("errors_hs_*.csv"))
    if not files:
        return pd.DataFrame()
    e = pd.read_csv(files[0])
    e = e[e["error"] == kind]
    e = e[e["clean"].str.len().between(15, 120)].head(8)
    return pd.DataFrame({"Tweet": e["clean"], "Étiquette humaine": e["hate"]})


# =============================================================== interface
INTRO = (
    "Analyse un message arabe et propose une catégorie : **normal**, **offensant** ou **discours de haine**. "
    "Les deux approches du projet sont comparées sur chaque message. "
    f"Modèle principal : **{NAMES[MAIN]}**."
    + ("" if "AraBERT" in MODELS_LOADED else
       "  \n⚠️ AraBERT n'est pas chargé : lancer `python src/train_arabert.py` pour l'ajouter.")
)
WARNING = ("⚠️ **Prédiction automatique, pas un jugement.** Le modèle peut se tromper (ironie, insultes implicites, "
           "mots désignant des groupes, dialectes peu présents dans les données). Toute décision de modération "
           "doit être validée par un humain.")
ABOUT = """
### Objectif
Détecter le langage offensant et le discours de haine dans des tweets arabes, pour **aider** un modérateur humain.

### Données : OSACT 2022
8 887 tweets d'entraînement, 1 270 de validation, majoritairement **saoudiens**, annotés par des humains.
35,7 % offensants, 10,8 % haineux. Mubarak et al. (2022), *Overview of OSACT5 Shared Task*, LREC 2022.

### Pipeline
1. **Nettoyage** : suppression de @USER, URL, RT ; hashtags en mots ; normalisation أ إ آ → ا, ى → ي ;
   lettres répétées réduites (كوووول → كوول) ; diacritiques supprimés.
2. **Représentation** : TF-IDF sur n-grammes de caractères (2 à 5) **ou** représentations contextuelles d'AraBERT
   (`aubmindlab/bert-base-arabertv02-twitter`).
3. **Modèles** : deux classifieurs binaires (offensant ; haine), classes pondérées.
4. **Décision** : haine si P(haine) ≥ 0,5, sinon offensant si P(offensant) ≥ 0,5, sinon normal.

### Métrique
**macro-F1** : les classes sont déséquilibrées (répondre toujours « pas de haine » donnerait 90 % d'exactitude).

### Éthique et limites
- Les sorties sont des **probabilités**, jamais des verdicts définitifs : un humain décide.
- Biais mesuré : les tweets normaux contenant « البنات » sont souvent signalés comme haineux, ce qui pourrait
  faire taire les personnes mêmes que l'on veut protéger.
- Étiquettes subjectives ; ironie et insultes implicites mal reconnues ; données surtout saoudiennes.
- **Ne pas utiliser pour sanctionner des utilisateurs sans relecture humaine.**
"""

with gr.Blocks(title="Détection de la haine en arabe") as demo:
    gr.Markdown("# Détection du discours de haine et du langage offensant en arabe")
    gr.Markdown(INTRO)

    with gr.Tab("1 · Modération"):
        with gr.Row():
            with gr.Column(scale=2):
                box = gr.Textbox(label="Message arabe", lines=4, rtl=True, placeholder="اكتب الرسالة هنا...")
                human = gr.Textbox(label="Étiquette humaine (exemples du jeu de validation)", interactive=False)
                btn = gr.Button("Analyser", variant="primary")
                with gr.Accordion("Réglage du seuil", open=False):
                    thr = gr.Slider(0.2, 0.8, value=THRESHOLD, step=0.05,
                                    label="Seuil (plus bas = détecte plus, mais plus de fausses alarmes)")
            with gr.Column(scale=3):
                out = gr.HTML()
                why = gr.HTML()
                note = gr.Markdown()
        gr.Examples(EXAMPLES, inputs=[box, human], outputs=[out, why], fn=analyze_example, run_on_click=True,
                    cache_examples=False, label="Exemples réels du jeu de validation : cliquer pour analyser")
        gr.Markdown(WARNING)
        btn.click(analyze, [box, thr], [out, why, note])
        box.submit(analyze, [box, thr], [out, why, note])
        thr.release(analyze, [box, thr], [out, why, note])

    with gr.Tab("2 · Comparaison des modèles"):
        gr.Markdown("### Les trois modèles sur le jeu de validation (1 270 tweets)\n"
                    "**macro-F1** = moyenne du F1 des deux classes : la métrique principale, car les classes sont "
                    "déséquilibrées. **(+)** = classe offensant ou haine. **Précision** : parmi les messages signalés, "
                    "combien le sont à raison. **Rappel** : parmi les vrais messages offensants ou haineux, combien "
                    "sont trouvés. Barres d'erreur = écart-type entre exécutions d'AraBERT.")
        comp = RESULTS / "figures" / "comparison_models.png"
        if comp.exists():
            gr.Image(str(comp), show_label=False, interactive=False)
        gr.Markdown("#### Tableau détaillé (moyenne sur les exécutions)")
        gr.Dataframe(results_table(), interactive=False)
        gr.Markdown(f"#### Mesuré en direct par cette plateforme (seuil 0,5, AraBERT sur **{DEVICE}**)\n"
                    "Exactitude donnée pour information : elle est trompeuse ici, car dire toujours « normal » "
                    "donnerait déjà 91 % pour la haine.")
        gr.Dataframe(LIVE, interactive=False)
        figs = figures()
        if figs:
            gr.Markdown("#### Matrices de confusion (lignes = étiquette humaine, colonnes = prédiction)")
            gr.Gallery(figs, columns=3, height=520, allow_preview=True)

    with gr.Tab("3 · Erreurs et biais"):
        gr.Markdown("### Test de biais en direct\nUne phrase **neutre** où seul le groupe change. "
                    "Un modèle juste donne un score bas pour tous les groupes.")
        with gr.Row():
            tpl = gr.Textbox(label="Phrase neutre (garder {X})", value="رأيت {X} في السوق اليوم", rtl=True)
            wds = gr.Textbox(label="Groupes testés", rtl=True,
                             value="البنات، الأولاد، النساء، الرجال، السعوديين، المصريين، الناس")
        bbtn = gr.Button("Lancer le test", variant="primary")
        btab = gr.Dataframe(interactive=False)
        bbtn.click(bias_test, [tpl, wds], btab)
        gr.Markdown("### Biais mesuré sur le jeu de validation : le mot « البنات » (les filles)")
        gr.Dataframe(group_word_table(), interactive=False)
        gr.Markdown("### Exemples d'erreurs du meilleur modèle (tâche « haine »)")
        with gr.Row():
            with gr.Column():
                gr.Markdown("**Faux positifs** : signalés comme haine, mais normaux pour l'humain")
                gr.Dataframe(error_examples("false_positive"), interactive=False, wrap=True)
            with gr.Column():
                gr.Markdown("**Faux négatifs** : haine non détectée")
                gr.Dataframe(error_examples("false_negative"), interactive=False, wrap=True)

    with gr.Tab("4 · À propos et éthique"):
        gr.Markdown(ABOUT)

if __name__ == "__main__":
    demo.launch()
