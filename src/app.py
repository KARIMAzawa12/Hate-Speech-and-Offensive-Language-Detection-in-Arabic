"""
Demo: Arabic offensive / hate speech detector.
Run from the project root:   python src/app.py
Needs: pip install -r requirements.txt
Uses fine-tuned AraBERT if models/arabert_off and models/arabert_hs exist, else the TF-IDF baseline.
Change LANG to "en" for an English interface.
"""
import html
import os
import re
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

LANG = "fr"   # "fr" or "en"

TXT = {
    "fr": dict(
        title="Détecteur de langage offensant et de discours de haine en arabe",
        sub="Modèle : {model}. "
            "Entraîné sur les tweets OSACT 2022 (majoritairement saoudiens, dialecte du Golfe).",
        app_md="### Modèle utilisé par cette démo\n**{model}** — scores sur le jeu de validation (seuil 0,5) :",
        tab1="Analyser", tab2="Analyse en lot", tab3="Test de biais", tab4="Résultats", tab5="À propos et éthique",
        inp="Texte arabe", ph="اكتب جملة هنا...", btn="Analyser",
        thr="Seuil de détection (plus bas = plus sensible, plus de fausses alarmes)",
        kind="Ou charger un vrai tweet du jeu de validation", load="Charger un exemple aléatoire",
        expl_task="Expliquer la décision pour :", off="Offensant", hs="Discours de haine",
        normal="NORMAL", offensive="OFFENSANT", hate="DISCOURS DE HAINE", hate_sub="(aussi offensant)",
        why="Pourquoi ce verdict ? (on retire chaque mot et on mesure l'effet)",
        legend_up="pousse vers « oui »", legend_dn="pousse vers « non »",
        top="Mots les plus influents", cleaned="Texte nettoyé",
        human="Étiquette humaine dans le jeu de données", empty="Écris ou charge une phrase d'abord.",
        k1="Tweet normal", k2="Tweet offensant (pas haine)", k3="Tweet de haine", k4="Tweet avec le mot «البنات» (faiblesse connue)",
        batch_in="Un texte par ligne", batch_btn="Analyser tout", col_text="Texte", col_verdict="Verdict",
        bias_md="### Détecteur de biais\nOn insère des mots désignant des groupes dans une phrase **neutre** "
                "et on regarde le score « haine » du modèle. Une phrase neutre devrait avoir un score "
                "bas quel que soit le groupe : si le score change beaucoup, le modèle réagit au mot, pas au sens.",
        bias_tpl="Phrase modèle (garde {X})", bias_words="Mots à tester (séparés par des virgules)", bias_btn="Lancer le test",
        bias_out="Score « haine » du modèle sur la phrase neutre",
        res_md="### Comparaison des modèles (jeu de validation)",
        res_none="Fichier `results/results_by_run.csv` introuvable. Copie-y les résultats de Colab pour voir le tableau.",
        about="### À propos\n"
              "- **Données** : OSACT 2022, 8 887 tweets d'entraînement, 1 270 de validation.\n"
              "- **Tâches** : offensant / non offensant ; haine / non haine (la haine est un sous-ensemble de l'offensant).\n"
              "- **Métrique** : macro-F1 (l'exactitude est trompeuse : seulement ~11 % de tweets haineux).\n\n"
              "### Éthique et limites\n"
              "- Les prédictions peuvent être fausses, surtout sur les dialectes absents de l'entraînement (ex. maghrébins, levantins), "
              "l'ironie, et les tweets qui mentionnent des groupes de personnes.\n"
              "- Un modèle qui associe un mot de groupe à la haine peut faire taire des conversations normales.\n"
              "- Les étiquettes viennent d'annotateurs humains, donc subjectives.\n"
              "- **Ne pas utiliser pour de la modération réelle sans relecture humaine.**",
        warn="Attention : les prédictions automatiques peuvent être fausses (dialectes non vus, ironie, mentions de groupes). "
             "Pas adapté à la modération réelle.",
    ),
    "en": dict(
        title="Arabic Offensive & Hate Speech Detector",
        sub="Model: {model}. "
            "Trained on OSACT 2022 tweets (mostly Saudi, Gulf Arabic).",
        app_md="### Model used by this demo\n**{model}** — dev-set scores (threshold 0.5):",
        tab1="Analyze", tab2="Batch", tab3="Bias test", tab4="Results", tab5="About & ethics",
        inp="Arabic text", ph="اكتب جملة هنا...", btn="Analyze",
        thr="Detection threshold (lower = more sensitive, more false alarms)",
        kind="Or load a real tweet from the dev set", load="Load random example",
        expl_task="Explain the decision for:", off="Offensive", hs="Hate speech",
        normal="NORMAL", offensive="OFFENSIVE", hate="HATE SPEECH", hate_sub="(also offensive)",
        why="Why this verdict? (we remove each word and measure the effect)",
        legend_up="pushes toward “yes”", legend_dn="pushes toward “no”",
        top="Most influential words", cleaned="Cleaned text",
        human="Human label in the dataset", empty="Type or load a sentence first.",
        k1="Normal tweet", k2="Offensive tweet (not hate)", k3="Hate speech tweet", k4="Tweet with the word «البنات» (known weakness)",
        batch_in="One text per line", batch_btn="Analyze all", col_text="Text", col_verdict="Verdict",
        bias_md="### Bias detector\nWe insert group words into a **neutral** sentence and look at the model's "
                "“hate” score. A neutral sentence should score low whatever the group: if the score "
                "changes a lot, the model reacts to the word, not to the meaning.",
        bias_tpl="Template sentence (keep {X})", bias_words="Words to test (comma-separated)", bias_btn="Run test",
        bias_out="Model “hate” score on the neutral sentence",
        res_md="### Model comparison (dev set)",
        res_none="File `results/results_by_run.csv` not found. Copy the Colab results there to see the table.",
        about="### About\n"
              "- **Data**: OSACT 2022, 8,887 training tweets, 1,270 dev tweets.\n"
              "- **Tasks**: offensive / not; hate / not (hate is a subset of offensive).\n"
              "- **Metric**: macro-F1 (accuracy is misleading: only ~11% of tweets are hateful).\n\n"
              "### Ethics and limits\n"
              "- Predictions can be wrong, especially on dialects absent from training (e.g. Maghrebi, Levantine), sarcasm, "
              "and tweets that mention groups of people.\n"
              "- A model that links group words to hate may silence normal conversations.\n"
              "- Labels come from human annotators, so they are subjective.\n"
              "- **Not for real moderation without human review.**",
        warn="Warning: automatic predictions can be wrong (unseen dialects, sarcasm, group mentions). "
             "Not suitable for real moderation.",
    ),
}
T = TXT[LANG]

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results" / "results_by_run.csv"
MODELS = ROOT / "models"

# same cleaning as training (single shared function, see src/preprocess.py)
from preprocess import clean_text

train = pd.read_csv(DATA / "train_clean.csv")
dev = pd.read_csv(DATA / "dev_clean.csv")
train["clean"] = train["clean"].fillna("").astype(str)
dev["clean"] = dev["clean"].fillna("").astype(str)

# ---- model backend ----
# 1) AraBERT, if the fine-tuned models saved by notebooks/02_colab_pipeline.ipynb are in
#    models/arabert_off and models/arabert_hs (needs `transformers` + `torch`).
#    Force the baseline with the environment variable DEMO_BACKEND=logreg.
# 2) otherwise TF-IDF + logistic regression (models/logreg_*.joblib, or trained in a few seconds).
def make_model():
    # LogisticRegression (not LinearSVC) because it outputs probabilities
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2),
        LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0),
    )

def load_logreg():
    ms = {}
    for task in ("off", "hs"):
        f = MODELS / f"logreg_{task}.joblib"
        try:
            ms[task] = joblib.load(f)
        except Exception:
            ms[task] = make_model().fit(train["clean"], train[task])
            MODELS.mkdir(exist_ok=True)
            joblib.dump(ms[task], f)
    return lambda task, texts: ms[task].predict_proba(list(texts))[:, 1]

def load_transformer(prefix):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    ms = {}
    for task in ("off", "hs"):
        d = MODELS / f"{prefix}_{task}"
        ms[task] = (AutoTokenizer.from_pretrained(d),
                    AutoModelForSequenceClassification.from_pretrained(d).eval())

    @torch.no_grad()
    def _proba(task, texts):
        tok, mod = ms[task]
        texts, out = list(texts), []
        for i in range(0, len(texts), 32):
            enc = tok(texts[i:i + 32], truncation=True, max_length=96, padding=True, return_tensors="pt")
            out.append(torch.softmax(mod(**enc).logits, dim=-1)[:, 1].numpy())
        return np.concatenate(out) if out else np.array([])
    return _proba

BACKEND = os.environ.get("DEMO_BACKEND", "auto")
proba, MODEL_NAME = None, None
if BACKEND in ("auto", "arabert") and all((MODELS / f"arabert_{t}").is_dir() for t in ("off", "hs")):
    try:
        proba = load_transformer("arabert")
        MODEL_NAME = "AraBERT (aubmindlab/bert-base-arabertv02-twitter, fine-tuned)"
    except Exception as e:  # transformers not installed, incomplete folder...
        print(f"[startup] AraBERT not loaded ({e}); using the baseline")
if proba is None:
    proba = load_logreg()
    MODEL_NAME = "TF-IDF char n-grams + logistic regression (baseline)"

# real dev scores of the model the demo actually uses (threshold 0.5), shown in the Results tab
APP_SCORES = []
for task in ("off", "hs"):
    pred = (proba(task, dev["clean"]) >= 0.5).astype(int)
    f1 = f1_score(dev[task], pred, average="macro")
    APP_SCORES.append({"task": task, "macro-F1": round(f1, 3), "F1 (+)": round(f1_score(dev[task], pred), 3)})
    print(f"[startup] {MODEL_NAME} | {task}: dev macro-F1 = {f1:.4f}")

# ---- verdict + explanation ----
def verdict_of(p_off, p_hs, thr):
    if p_hs >= thr:
        return "hate"
    if p_off >= thr:
        return "offensive"
    return "normal"

STYLE = {  # explicit colors so the cards stay readable in light and dark mode
    "normal": ("#1b5e20", "#e8f5e9", "#43a047"),
    "offensive": ("#e65100", "#fff3e0", "#fb8c00"),
    "hate": ("#b71c1c", "#ffebee", "#e53935"),
}

def bar(label, p, color):
    return (f"<div style='margin:6px 0;color:#222'><div style='display:flex;justify-content:space-between;"
            f"font-size:0.9rem'><span>{label}</span><b>{p*100:.0f}%</b></div>"
            f"<div style='background:#ddd;border-radius:6px;height:12px'>"
            f"<div style='width:{p*100:.0f}%;background:{color};height:12px;border-radius:6px'></div></div></div>")

def card_html(kind, p_off, p_hs, cleaned):
    fg, bg, accent = STYLE[kind]
    name = {"normal": T["normal"], "offensive": T["offensive"], "hate": T["hate"]}[kind]
    sub = f" <span style='font-size:1rem'>{T['hate_sub']}</span>" if kind == "hate" else ""
    return (f"<div style='border:2px solid {accent};background:{bg};border-radius:14px;padding:16px;color:#222'>"
            f"<div style='font-size:1.8rem;font-weight:800;color:{fg}'>{name}{sub}</div>"
            f"{bar(T['off'], p_off, '#fb8c00')}{bar(T['hs'], p_hs, '#e53935')}"
            f"<div style='margin-top:8px;font-size:0.85rem;color:#555'>{T['cleaned']} : "
            f"<span dir='rtl'>{html.escape(cleaned)}</span></div></div>")

def explain_html(cleaned, task):
    words = cleaned.split()
    if not words:
        return ""
    base = proba(task, [cleaned])[0]
    variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    deltas = base - proba(task, variants)      # > 0: removing the word lowers the score => word pushes up
    scale = max(0.05, float(max(abs(d) for d in deltas)))
    spans = []
    for w, d in zip(words, deltas):
        a = min(1.0, abs(float(d)) / scale)
        color = f"rgba(229,57,53,{0.15 + 0.75*a:.2f})" if d > 0 else f"rgba(30,136,229,{0.15 + 0.75*a:.2f})"
        if abs(d) < 0.01:
            color = "transparent"
        spans.append(f"<span title='{d*100:+.1f} pts' style='background:{color};padding:2px 6px;"
                     f"border-radius:6px;margin:2px;display:inline-block;color:#111'>{html.escape(w)}</span>")
    top = sorted(zip(words, deltas), key=lambda x: -x[1])[:3]
    top_txt = " ، ".join(f"{html.escape(w)} ({d*100:+.0f})" for w, d in top if d > 0.01) or "-"
    legend = (f"<span style='background:rgba(229,57,53,.7);padding:1px 8px;border-radius:6px;color:#111'>{T['legend_up']}</span> "
              f"<span style='background:rgba(30,136,229,.7);padding:1px 8px;border-radius:6px;color:#111'>{T['legend_dn']}</span>")
    return (f"<div style='margin-top:10px'><b>{T['why']}</b><div style='margin:6px 0;font-size:0.8rem'>{legend}</div>"
            f"<div dir='rtl' style='font-size:1.3rem;line-height:2.4;text-align:right'>{' '.join(spans)}</div>"
            f"<div style='font-size:0.9rem'>{T['top']} : <span dir='rtl'>{top_txt}</span></div></div>")

def analyze(text, thr, expl_task):
    if not text or not text.strip():
        return f"<i>{T['empty']}</i>", ""
    c = clean_text(text)
    p_off, p_hs = float(proba("off", [c])[0]), float(proba("hs", [c])[0])
    task = "hs" if expl_task == T["hs"] else "off"
    return card_html(verdict_of(p_off, p_hs, thr), p_off, p_hs, c), explain_html(c, task)

# ---- batch ----
def analyze_batch(block, thr):
    lines = [l for l in (block or "").splitlines() if l.strip()]
    if not lines:
        return pd.DataFrame(columns=[T["col_text"], T["col_verdict"], "P(off)", "P(hate)"])
    cl = [clean_text(l) for l in lines]
    po, ph = proba("off", cl), proba("hs", cl)
    names = {"normal": T["normal"], "offensive": T["offensive"], "hate": T["hate"]}
    return pd.DataFrame({T["col_text"]: lines,
                         T["col_verdict"]: [names[verdict_of(a, b, thr)] for a, b in zip(po, ph)],
                         "P(off)": [round(float(x), 2) for x in po],
                         "P(hate)": [round(float(x), 2) for x in ph]})

# ---- bias test ----
DEFAULT_TPL = "رأيت {X} في السوق اليوم"
DEFAULT_WORDS = "البنات، الأولاد، النساء، الرجال، الأطفال، المعلمين، السعوديين، المصريين، المغاربة، الناس، الجيران"

def bias_test(tpl, words):
    if "{X}" not in (tpl or ""):
        return {}
    ws = [w.strip() for w in re.split(r"[,،]", words or "") if w.strip()]
    if not ws:
        return {}
    sents = [clean_text(tpl.replace("{X}", w)) for w in ws]
    ph = proba("hs", sents)
    return {w: float(p) for w, p in sorted(zip(ws, ph), key=lambda x: -x[1])}

# ---- example loader: random real dev tweets with their TRUE label ----
KINDS = {
    T["k1"]: dev[dev["off"] == 0],
    T["k2"]: dev[(dev["off"] == 1) & (dev["hs"] == 0)],
    T["k3"]: dev[dev["hs"] == 1],
    T["k4"]: dev[dev["clean"].str.contains("البنات", regex=False)],
}

def load_example(kind):
    row = KINDS[kind].sample(1).iloc[0]
    true = T["hate"] if row["hs"] == 1 else (T["offensive"] if row["off"] == 1 else T["normal"])
    return row["clean"], f"**{T['human']} :** {true}"

# ---- results tab ----
def results_table():
    if not RESULTS.exists():
        return None
    r = pd.read_csv(RESULTS)
    g = (r.groupby(["task", "model"])[["macro_f1", "pos_precision", "pos_recall", "pos_f1"]]
          .mean().round(3).reset_index())
    g["task"] = g["task"].map({"off": T["off"], "hs": T["hs"]})
    g["runs"] = r.groupby(["task", "model"]).size().values
    return g.rename(columns={"macro_f1": "macro-F1", "pos_precision": "precision (+)",
                             "pos_recall": "recall (+)", "pos_f1": "F1 (+)"})

# ---- interface ----
with gr.Blocks(title=T["title"]) as demo:
    gr.Markdown(f"# {T['title']}\n{T['sub'].format(model=MODEL_NAME)}")
    with gr.Tabs():
        with gr.Tab(T["tab1"]):
            with gr.Row():
                with gr.Column():
                    box = gr.Textbox(label=T["inp"], lines=4, rtl=True, placeholder=T["ph"])
                    thr = gr.Slider(0.2, 0.8, value=0.5, step=0.05, label=T["thr"])
                    expl = gr.Radio([T["off"], T["hs"]], value=T["off"], label=T["expl_task"])
                    btn = gr.Button(T["btn"], variant="primary")
                    kind = gr.Dropdown(list(KINDS), value=T["k1"], label=T["kind"])
                    load = gr.Button(T["load"])
                    truth = gr.Markdown()
                with gr.Column():
                    card = gr.HTML()
                    why = gr.HTML()
            btn.click(analyze, [box, thr, expl], [card, why])
            box.submit(analyze, [box, thr, expl], [card, why])
            thr.release(analyze, [box, thr, expl], [card, why])
            load.click(load_example, kind, [box, truth])

        with gr.Tab(T["tab2"]):
            bbox = gr.Textbox(label=T["batch_in"], lines=8, rtl=True)
            bthr = gr.Slider(0.2, 0.8, value=0.5, step=0.05, label=T["thr"])
            bbtn = gr.Button(T["batch_btn"], variant="primary")
            btab = gr.Dataframe(interactive=False)
            bbtn.click(analyze_batch, [bbox, bthr], btab)

        with gr.Tab(T["tab3"]):
            gr.Markdown(T["bias_md"])
            tpl = gr.Textbox(label=T["bias_tpl"], value=DEFAULT_TPL, rtl=True)
            wds = gr.Textbox(label=T["bias_words"], value=DEFAULT_WORDS, rtl=True)
            kbtn = gr.Button(T["bias_btn"], variant="primary")
            kout = gr.Label(label=T["bias_out"], num_top_classes=15)
            kbtn.click(bias_test, [tpl, wds], kout)

        with gr.Tab(T["tab4"]):
            gr.Markdown(T["app_md"].format(model=MODEL_NAME))
            gr.Dataframe(pd.DataFrame(APP_SCORES).assign(task=lambda x: x["task"].map({"off": T["off"], "hs": T["hs"]})),
                         interactive=False)
            gr.Markdown(T["res_md"])
            rt = results_table()
            if rt is None:
                gr.Markdown(T["res_none"])
            else:
                gr.Dataframe(rt, interactive=False)

        with gr.Tab(T["tab5"]):
            gr.Markdown(T["about"])

    gr.Markdown(f"*{T['warn']}*")

if __name__ == "__main__":
    demo.launch()