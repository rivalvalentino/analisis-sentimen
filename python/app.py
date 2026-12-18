"""Analisis Sentimen — versi Python (Flask + scikit-learn + imbalanced-learn).

Alur 8 tahap: Dataset, Pre-processing, TF-IDF, Balancing (SMOTE vs tanpa),
Algoritma, Pengujian (stratified k-fold + holdout, confusion matrix),
Perbandingan model, Visualisasi, dan Uji Teks.

Dataset dan eksperimen disimpan di memori server (dict per sesi sederhana);
data hilang saat server dimulai ulang. TF-IDF dan SMOTE selalu di-fit hanya
dari data latih (imblearn Pipeline) agar skor uji jujur.
"""
import collections
import csv
import io
import json
import os
import re
import uuid

import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

BASE = os.path.dirname(os.path.abspath(__file__))
MAX_ROWS = 5000
SESSIONS = {}  # sid -> {"rows": [...], "experiment": {...}, "best": pipeline}

STOPWORDS = set(
    "yang dan di ke dari ini itu untuk dengan ada saya aku ya juga sudah akan "
    "atau tapi karena jadi kalau sangat banget sekali lagi masih bisa saja "
    "hanya lebih kurang para saat telah dalam pada oleh sebagai tersebut "
    "mereka kita kami anda dia ia pun lah kah nya adalah ialah merupakan "
    "antara tentang seperti ketika setelah sebelum karena namun tetapi "
    "sedangkan sehingga agar supaya bila jika maka lalu kemudian sekarang "
    "dulu nanti pernah selalu sering kadang mungkin tentu pasti memang "
    "sebenarnya pokoknya intinya misalnya contohnya".split())

SLANG = {
    "nggak": "tidak", "ngga": "tidak", "gak": "tidak", "ga": "tidak",
    "enggak": "tidak", "kagak": "tidak", "tdk": "tidak", "tak": "tidak",
    "banget": "sangat", "bgt": "sangat", "udah": "sudah", "sdh": "sudah",
    "blm": "belum", "belom": "belum", "yg": "yang", "dgn": "dengan",
    "krn": "karena", "karna": "karena", "tp": "tapi", "tpi": "tapi",
    "aja": "saja", "sm": "sama", "ama": "sama", "kalo": "kalau",
    "klo": "kalau", "gimana": "bagaimana", "gmn": "bagaimana",
    "makasih": "terima kasih", "makasi": "terima kasih", "thx": "terima kasih",
    "mantap": "bagus", "mantul": "bagus", "oke": "baik", "ok": "baik",
    "lemot": "lambat", "lelet": "lambat", "nyesel": "menyesal",
    "kapok": "menyesal", "zonk": "mengecewakan", "parah": "buruk",
    "b aja": "biasa", "biasa aja": "biasa",
}

POS_WORDS = set(
    "bagus baik senang puas mantap cepat ramah membantu rekomendasi suka "
    "cinta hebat luar biasa memuaskan nyaman bersih enak lezat murah "
    "berkualitas rapi sopan sigap solutif terima kasih bersyukur bahagia "
    "keren istimewa sempurna lancar mudah praktis aman terpercaya jujur "
    "profesional responsif peduli teliti detail awet kuat tahan lama "
    "menyenangkan mengesankan fantastis juara terbaik unggul istimewa".split())
NEG_WORDS = set(
    "buruk jelek kecewa mengecewakan lambat lemot error rusak parah "
    "menyesal kapok marah kesal benci mahal kotor bau tidak enak sulit "
    "ribet gagal bermasalah cacat palsu tipu menipu bohong curang kasar "
    "jutek sombong acuh lamban lelet macet hang crash bug gangguan "
    "mengecewakan menyebalkan menjengkelkan payah abal abal zonk".split())
NEGATORS = {"tidak", "bukan", "jangan", "belum", "tanpa", "kurang"}

PREFIXES = ["meng", "men", "mem", "me", "peng", "pen", "pem", "pe",
            "ber", "ter", "per", "di", "ke", "se"]
SUFFIXES = ["kan", "nya", "lah", "kah", "an", "i"]


def stem(word):
    # Stemming sederhana yang konservatif: hanya potong imbuhan bila sisa
    # kata cukup panjang, agar kata seperti "sesuai"/"menyesal" tidak rusak.
    if len(word) <= 5:
        return word
    for suf in SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 6:
            word = word[:-len(suf)]
            break
    for pre in PREFIXES:
        if word.startswith(pre) and len(word) - len(pre) >= 6:
            word = word[len(pre):]
            break
    return word


def preprocess_steps(text):
    """Kembalikan dict tiap tahap pre-processing untuk satu teks."""
    original = str(text)
    folded = original.lower()
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", folded)
    cleaned = re.sub(r"@\w+|#\w+", " ", cleaned)
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    tokens = cleaned.split()
    normalized = []
    for tok in tokens:
        normalized.extend(SLANG.get(tok, tok).split())
    no_stop = [t for t in normalized if t not in STOPWORDS and len(t) > 2]
    stemmed = [stem(t) for t in no_stop]
    return {
        "asli": original,
        "case_folding": folded,
        "cleaning": cleaned,
        "tokenizing": tokens,
        "normalisasi": normalized,
        "stopword_removal": no_stop,
        "stemming": stemmed,
        "hasil": " ".join(stemmed),
    }


def clean_text(text):
    return preprocess_steps(text)["hasil"]


def lexicon_label(text):
    tokens = re.sub(r"[^a-z\s]", " ", str(text).lower()).split()
    tokens = [SLANG.get(t, t) for t in tokens]
    score = 0
    for i, tok in enumerate(tokens):
        val = 1 if tok in POS_WORDS else (-1 if tok in NEG_WORDS else 0)
        if val and i > 0 and tokens[i - 1] in NEGATORS:
            val = -val
        score += val
    if score > 0:
        return "positif"
    if score < 0:
        return "negatif"
    return "netral"


def session():
    sid = request.headers.get("X-Session-Id") or request.args.get("sid") or "default"
    return SESSIONS.setdefault(sid, {"rows": [], "experiment": None, "best": None})


def normalize_label(v):
    s = str(v).strip().lower()
    mapping = {"positif": "positif", "positive": "positif", "pos": "positif",
               "1": "positif", "negatif": "negatif", "negative": "negatif",
               "neg": "negatif", "-1": "negatif", "netral": "netral",
               "neutral": "netral", "neu": "netral", "0": "netral"}
    return mapping.get(s, s)


def rows_from_dataframe(df):
    cols = [str(c).strip().lower() for c in df.columns]
    df.columns = cols

    def find(words):
        for c in cols:
            if any(w in c for w in words):
                return c
        return None

    text_col = find(["teks", "text", "komentar", "comment", "ulasan",
                     "review", "isi", "content", "tweet", "kalimat"]) or cols[0]
    label_col = find(["label", "sentimen", "sentiment", "kelas", "class"])
    date_col = find(["tanggal", "date", "tgl", "waktu", "time"])
    rows = []
    for _, r in df.iterrows():
        text = str(r[text_col]).strip()
        if not text or text.lower() == "nan":
            continue
        label = normalize_label(r[label_col]) if label_col and str(r[label_col]).strip().lower() != "nan" else None
        rows.append({
            "teks": text,
            "label": label or lexicon_label(text),
            "label_otomatis": label is None,
            "tanggal": str(r[date_col])[:10] if date_col and str(r[date_col]).lower() != "nan" else None,
        })
    return rows[:MAX_ROWS]


def dataset_summary(rows):
    dist = collections.Counter(r["label"] for r in rows)
    return {"jumlah": len(rows), "distribusi": dict(dist),
            "label_otomatis": sum(1 for r in rows if r["label_otomatis"])}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/dataset", methods=["POST"])
def api_dataset():
    sess = session()
    rows = []
    if "file" in request.files and request.files["file"].filename:
        f = request.files["file"]
        name = f.filename.lower()
        raw = f.read()
        try:
            if name.endswith(".xlsx") or name.endswith(".xls"):
                df = pd.read_excel(io.BytesIO(raw))
            elif name.endswith(".json"):
                data = json.loads(raw.decode("utf-8", "ignore"))
                df = pd.DataFrame(data if isinstance(data, list) else data.get("data", []))
            elif name.endswith(".txt"):
                lines = raw.decode("utf-8", "ignore").splitlines()
                rows = [{"teks": ln.strip(), "label": lexicon_label(ln),
                         "label_otomatis": True, "tanggal": None}
                        for ln in lines if ln.strip()]
                df = None
            else:
                sep = "\t" if name.endswith(".tsv") else None
                df = pd.read_csv(io.BytesIO(raw), sep=sep, engine="python")
        except Exception as e:  # noqa: BLE001
            return jsonify({"error": f"Gagal membaca file: {e}"}), 400
        if df is not None:
            rows = rows_from_dataframe(df)
    elif request.is_json:
        body = request.get_json(force=True)
        if body.get("contoh"):
            path = os.path.join(BASE, "contoh", "Contoh-Dataset-Sentimen.csv")
            rows = rows_from_dataframe(pd.read_csv(path))
        else:
            for ln in str(body.get("teks", "")).splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                parts = [p.strip() for p in ln.split("|")]
                label = normalize_label(parts[1]) if len(parts) > 1 and parts[1] else None
                rows.append({"teks": parts[0],
                             "label": label or lexicon_label(parts[0]),
                             "label_otomatis": label is None,
                             "tanggal": parts[2][:10] if len(parts) > 2 else None})
    if not rows:
        return jsonify({"error": "Tidak ada baris teks yang terbaca."}), 400
    sess["rows"] = rows[:MAX_ROWS]
    sess["experiment"] = None
    sess["best"] = None
    return jsonify({"ringkasan": dataset_summary(sess["rows"]),
                    "contoh": sess["rows"][:20]})


@app.route("/api/dataset/label", methods=["POST"])
def api_label():
    sess = session()
    body = request.get_json(force=True)
    idx, label = int(body["index"]), normalize_label(body["label"])
    if 0 <= idx < len(sess["rows"]):
        sess["rows"][idx]["label"] = label
        sess["rows"][idx]["label_otomatis"] = False
    return jsonify({"ringkasan": dataset_summary(sess["rows"])})


@app.route("/api/preprocess", methods=["POST"])
def api_preprocess():
    sess = session()
    body = request.get_json(force=True) if request.is_json else {}
    text = body.get("teks") or (sess["rows"][0]["teks"] if sess["rows"] else "")
    vocab = collections.Counter()
    for r in sess["rows"]:
        vocab.update(clean_text(r["teks"]).split())
    return jsonify({"tahap": preprocess_steps(text),
                    "kosakata": len(vocab),
                    "kata_terbanyak": vocab.most_common(20)})


def make_algos():
    return {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": LinearSVC(),
        "KNN": KNeighborsClassifier(5),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
    }


def build_pipeline(clf, smote, max_features, min_df, ngram_max):
    steps = [("tfidf", TfidfVectorizer(ngram_range=(1, ngram_max),
                                        min_df=min_df,
                                        max_features=max_features))]
    if smote:
        steps.append(("smote", SMOTE(random_state=42, k_neighbors=5)))
    steps.append(("clf", clf))
    return (ImbPipeline if smote else Pipeline)(steps)


def metrics(y_true, y_pred, labels):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    return {
        "akurasi": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(pm), 4),
        "recall_macro": round(float(rm), 4),
        "f1_macro": round(float(fm), 4),
        "per_kelas": {lab: {"precision": round(float(p[i]), 4),
                            "recall": round(float(r[i]), 4),
                            "f1": round(float(f[i]), 4)}
                      for i, lab in enumerate(labels)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


@app.route("/api/experiment", methods=["POST"])
def api_experiment():
    sess = session()
    rows = sess["rows"]
    if len(rows) < 30:
        return jsonify({"error": "Dataset terlalu kecil, minimal 30 baris berlabel."}), 400
    body = request.get_json(force=True) if request.is_json else {}
    k = int(body.get("k", 5))
    max_features = int(body.get("max_features", 2000))
    min_df = int(body.get("min_df", 2))
    ngram_max = int(body.get("ngram_max", 2))
    X = [clean_text(r["teks"]) for r in rows]
    y = [r["label"] for r in rows]
    labels = sorted(set(y))
    if len(labels) < 2:
        return jsonify({"error": "Butuh minimal dua kelas label."}), 400
    min_class = min(collections.Counter(y).values())
    k = max(2, min(k, min_class))
    cv = StratifiedKFold(k, shuffle=True, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    # Info TF-IDF dari seluruh data (untuk tampilan tahap TF-IDF saja)
    vec = TfidfVectorizer(ngram_range=(1, ngram_max), min_df=min_df,
                          max_features=max_features)
    vec.fit(X)
    idf = dict(zip(vec.get_feature_names_out(), vec.idf_))
    term_teratas = sorted(idf.items(), key=lambda kv: kv[1])[:20]

    hasil = []
    best = None
    for smote in (False, True):
        for name, clf in make_algos().items():
            pipe = build_pipeline(clf, smote, max_features, min_df, ngram_max)
            pred = cross_val_predict(pipe, X, y, cv=cv)
            m = metrics(y, pred, labels)
            fold_scores = []
            for tr_idx, te_idx in cv.split(X, y):
                p2 = build_pipeline(make_algos()[name], smote,
                                    max_features, min_df, ngram_max)
                p2.fit([X[i] for i in tr_idx], [y[i] for i in tr_idx])
                fold_scores.append(round(float(accuracy_score(
                    [y[i] for i in te_idx],
                    p2.predict([X[i] for i in te_idx]))), 4))
            pipe_hold = build_pipeline(make_algos()[name], smote,
                                       max_features, min_df, ngram_max)
            pipe_hold.fit(X_tr, y_tr)
            hold = metrics(y_te, pipe_hold.predict(X_te), labels)
            entry = {"skenario": "SMOTE" if smote else "Tanpa SMOTE",
                     "algoritma": name, "kfold": m,
                     "akurasi_per_fold": fold_scores, "holdout": hold}
            hasil.append(entry)
            if best is None or m["f1_macro"] > best["kfold"]["f1_macro"]:
                best = entry
    # Latih ulang model terbaik pada seluruh data untuk uji teks
    best_pipe = build_pipeline(make_algos()[best["algoritma"]],
                               best["skenario"] == "SMOTE",
                               max_features, min_df, ngram_max)
    best_pipe.fit(X, y)
    sess["best"] = best_pipe
    dist = collections.Counter(y)
    mayoritas = max(dist.values())
    experiment = {
        "labels": labels, "k": k,
        "distribusi": dict(dist),
        "distribusi_smote": {lab: mayoritas for lab in labels},
        "tfidf": {"fitur": len(vec.get_feature_names_out()),
                  "term_teratas": [[t, round(float(v), 4)] for t, v in term_teratas]},
        "hasil": hasil,
        "terbaik": {"skenario": best["skenario"], "algoritma": best["algoritma"],
                    "f1_macro": best["kfold"]["f1_macro"],
                    "akurasi": best["kfold"]["akurasi"]},
    }
    sess["experiment"] = experiment
    return jsonify(experiment)


@app.route("/api/visualisasi")
def api_visualisasi():
    sess = session()
    rows = sess["rows"]
    dist = collections.Counter(r["label"] for r in rows)
    per_kelas = {}
    for lab in dist:
        vocab = collections.Counter()
        for r in rows:
            if r["label"] == lab:
                vocab.update(clean_text(r["teks"]).split())
        per_kelas[lab] = vocab.most_common(10)
    tren = {}
    for r in rows:
        if r.get("tanggal"):
            bulan = str(r["tanggal"])[:7]
            tren.setdefault(bulan, collections.Counter())[r["label"]] += 1
    return jsonify({"distribusi": dict(dist), "kata_per_kelas": per_kelas,
                    "tren": {b: dict(c) for b, c in sorted(tren.items())}})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    sess = session()
    if sess["best"] is None:
        return jsonify({"error": "Jalankan eksperimen dulu agar model terbaik tersedia."}), 400
    body = request.get_json(force=True)
    lines = [ln.strip() for ln in str(body.get("teks", "")).splitlines() if ln.strip()]
    cleaned = [clean_text(ln) for ln in lines]
    preds = sess["best"].predict(cleaned)
    proba = None
    if hasattr(sess["best"], "predict_proba"):
        try:
            proba = sess["best"].predict_proba(cleaned)
            classes = list(sess["best"].classes_)
        except Exception:  # noqa: BLE001
            proba = None
    out = []
    for i, ln in enumerate(lines):
        item = {"teks": ln, "prediksi": str(preds[i])}
        if proba is not None:
            item["keyakinan"] = {c: round(float(proba[i][j]), 4)
                                 for j, c in enumerate(classes)}
        out.append(item)
    sess["predictions"] = out
    return jsonify({"hasil": out})


@app.route("/api/export/perbandingan.csv")
def export_comparison():
    sess = session()
    if not sess["experiment"]:
        return jsonify({"error": "Belum ada eksperimen."}), 400
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Skenario", "Algoritma", "Akurasi", "Precision Macro",
                "Recall Macro", "F1 Macro", "Akurasi Holdout"])
    for h in sess["experiment"]["hasil"]:
        w.writerow([h["skenario"], h["algoritma"], h["kfold"]["akurasi"],
                    h["kfold"]["precision_macro"], h["kfold"]["recall_macro"],
                    h["kfold"]["f1_macro"], h["holdout"]["akurasi"]])
    return send_file(io.BytesIO(buf.getvalue().encode()),
                     mimetype="text/csv", as_attachment=True,
                     download_name="perbandingan-model.csv")


@app.route("/api/export/prediksi.csv")
def export_predictions():
    sess = session()
    preds = sess.get("predictions") or []
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Teks", "Prediksi"])
    for p in preds:
        w.writerow([p["teks"], p["prediksi"]])
    return send_file(io.BytesIO(buf.getvalue().encode()),
                     mimetype="text/csv", as_attachment=True,
                     download_name="prediksi.csv")


@app.route("/api/health")
def health():
    return jsonify({"ok": True, "aplikasi": "Analisis Sentimen (Python)"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
