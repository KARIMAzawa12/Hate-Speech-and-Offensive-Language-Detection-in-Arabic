"""
Arabic tweet cleaning, shared by the notebooks, the evaluation script and the demo app.
Keeping it in one place guarantees that training and inference see exactly the same text.
"""
import re

DIACRITICS = re.compile(r"[ً-ْـ]")   # tashkeel + tatweel
REPEAT = re.compile(r"(.)\1{2,}")                   # 3+ identical characters


def clean_text(text):
    """Normalize an Arabic social-media post.

    - remove dataset placeholders (<LF>, RT, @USER, URL)
    - split hashtags into words (#يوم_الاثنين -> يوم الاثنين)
    - remove diacritics and tatweel
    - unify alif forms (أ إ آ -> ا) and alif maqsura (ى -> ي)
    - shorten elongations (كوووول -> كوول): informal spelling variation
    Emojis are kept on purpose: removing them did not change macro-F1
    (0.756 -> 0.754, see notebooks/01_explore.ipynb).
    """
    text = str(text)
    text = text.replace("<LF>", " ")
    text = re.sub(r"\bRT\b", " ", text)
    text = re.sub(r"@USER", " ", text)
    text = re.sub(r"\bURL\b", " ", text)
    text = text.replace("#", " ").replace("_", " ")
    text = DIACRITICS.sub("", text)
    text = re.sub("[إأآا]", "ا", text)
    text = re.sub("ى", "ي", text)
    text = REPEAT.sub(r"\1\1", text)
    return re.sub(r"\s+", " ", text).strip()
