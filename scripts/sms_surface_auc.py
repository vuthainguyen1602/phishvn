#!/usr/bin/env python3
"""
sms_surface_auc.py — threshold-free scores of the surface floors, here and on a second corpus.

The floors of sms_shallow_cues.py are scored at a 0.5 threshold. This adds ROC-AUC, PR-AUC and
recall at 2% ham FPR for the same fits, and runs the parts of the evaluation protocol that need no
collection date on the UCI SMS Spam Collection. Both are POST-HOC; the design of the second is the
ninth deviation entry of PREREG_smishing.md, written before it was run.

INPUT
    data/raw/uci_sms_spam/sms+spam+collection.zip, the archive of
    https://archive.ics.uci.edu/dataset/228/sms+spam+collection (its SHA-256 is checked)

RUN
    python3 scripts/sms_surface_auc.py
"""
from __future__ import annotations
import collections, hashlib, json, os, sys, zipfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import sms_shallow_cues as S
from sms_corpus_import import has_vietnamese_diacritic, hosts_in, sha, split_of

UCI = os.path.join("data", "raw", "uci_sms_spam", "sms+spam+collection.zip")
UCI_SHA = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"
OUT = os.path.join("data", "processed", "sms", "surface_auc.json")
FPR, DRAWS, HOLDOUT = 0.02, 20, 0.20


def scores(y, p) -> dict:
    """Recall at 2% FPR uses the lowest threshold that flags at most 2% of ham, ties excluded."""
    import numpy as np
    from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    y, p = np.asarray(y), np.asarray(p)
    ham = np.sort(p[y == 0])[::-1]
    hat = p > 0.5
    return {"f1": round(float(f1_score(y, hat)), 4),
            "precision": round(float(precision_score(y, hat)), 4),
            "recall": round(float(recall_score(y, hat)), 4),
            "roc_auc": round(float(roc_auc_score(y, p)), 4),
            "pr_auc": round(float(average_precision_score(y, p)), 4),
            "recall_at_2pct_fpr": round(float((p[y == 1] > ham[int(FPR * len(ham))]).mean()), 4)}


def floor(train, test, featf) -> dict:
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier
    X = lambda rs: np.array([featf(r) for r in rs], dtype=float)
    y = lambda rs: [int(r["label"]) for r in rs]
    m = HistGradientBoostingClassifier(random_state=S.SEED).fit(X(train), y(train))
    return scores(y(test), m.predict_proba(X(test))[:, 1])


def tfidf(train, test) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    y = lambda rs: [int(r["label"]) for r in rs]
    v = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    A = v.fit_transform([r["text"] for r in train])
    m = LogisticRegression(max_iter=3000, C=4, random_state=S.SEED).fit(A, y(train))
    return scores(y(test), m.predict_proba(v.transform([r["text"] for r in test]))[:, 1])


def strict_feats(r) -> list:
    return [float(int(r["accented"] or 0)), int(r["chars"] or 0) / 100.0] + S.format_feats(r)


def sides(rs):
    return [r for r in rs if r["split"] == "train"], [r for r in rs if r["split"] == "test"]


def vietnamese() -> dict:
    rs = S.rows(S.MSG)
    joined = S.join_raw(rs, S.RAW)
    if len(joined) != len(rs):
        raise SystemExit(f"[!] {S.RAW} missing or incomplete")
    cnt = collections.Counter(t for r in rs for t in set((r["pii_tokens"] or "").split()))
    names = sorted(cnt, key=lambda t: -cnt[t])
    toks = lambda r: [float(t in (r["pii_tokens"] or "").split()) for t in names]
    train, test = sides(joined)
    return {"format_floor": floor(train, test, lambda r: strict_feats(r) + toks(r)),
            "strict_floor": floor(train, test, strict_feats),
            "tfidf_word": tfidf(train, test)}


def load_uci() -> list:
    blob = open(UCI, "rb").read()
    if hashlib.sha256(blob).hexdigest() != UCI_SHA:
        raise SystemExit("[!] the UCI archive is not the one the plan names")
    raw = zipfile.ZipFile(UCI).read("SMSSpamCollection").decode("utf-8")
    out = []
    for line in raw.split("\n"):
        if not line.strip():
            continue
        lab, text = line.rstrip("\r").split("\t", 1)
        h = sha(text)
        out.append({"label": str(int(lab == "spam")), "text": text, "text_sha1": h,
                    "split": split_of(h), "chars": len(text),
                    "accented": int(has_vietnamese_diacritic(text)),
                    "n_urls_valid": sum(1 for *_, ok in hosts_in(text) if ok)})
    return out


def uci() -> dict:
    from sklearn.model_selection import train_test_split
    rs = load_uci()
    labs = collections.defaultdict(set)
    for r in rs:
        labs[r["text_sha1"]].add(r["label"])
    leak = []
    for seed in range(DRAWS):
        tr, te = train_test_split(rs, test_size=HOLDOUT, random_state=seed,
                                  stratify=[r["label"] for r in rs])
        seen = {r["text_sha1"] for r in tr}
        leak.append(100 * sum(r["text_sha1"] in seen for r in te) / len(te))
    train, test = sides(rs)
    pos = [r for r in rs if r["label"] == "1"]
    return {"archive_sha256": UCI_SHA, "messages": len(rs), "spam": len(pos),
            "unique_texts": len(labs), "duplicate_rows": len(rs) - len(labs),
            "texts_with_both_labels": sum(len(v) > 1 for v in labs.values()),
            "random_split_leak_pct": {"mean": round(sum(leak) / DRAWS, 2),
                                      "min": round(min(leak), 2), "max": round(max(leak), 2),
                                      "draws": DRAWS},
            "spam_without_url_pct": round(100 * sum(not r["n_urls_valid"] for r in pos) / len(pos), 1),
            "n_train": len(train), "n_test": len(test),
            "test_spam": sum(r["label"] == "1" for r in test),
            "strict_floor": floor(train, test, strict_feats), "tfidf_word": tfidf(train, test)}


def main() -> int:
    out = {"registered": False, "status": "post-hoc", "seed": S.SEED,
           "vietnamese": vietnamese(), "uci": uci()}
    # the same fits as sms_shallow_cues.py, so the F1 values have to agree
    ref = json.load(open(S.OUT, encoding="utf-8"))["language"]
    for a, b in (("format_floor", ref["nonlinear_floor"]["all_shallow_format_gbm"]["f1"]),
                 ("strict_floor", ref["nonlinear_floor"]["strict_format_gbm"]["f1"]),
                 ("tfidf_word", ref["tfidf"]["word"])):
        if abs(out["vietnamese"][a]["f1"] - b) > 1e-9:
            raise SystemExit(f"[!] {a}: F1 {out['vietnamese'][a]['f1']} against {b}")
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
