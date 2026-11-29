"""Extra analysis, figures and screenshots for the project report.

Uses the same 80/20 split (random_state=42) as train_model.py and the saved
model, so every number here matches reports/metrics.json.
Run from the project root:  python report/make_figures.py
"""
import json
import os
import re
import subprocess
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from features import extract_features  # noqa: E402

OUT = os.path.join(ROOT, "report", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})

df = pd.read_csv(os.path.join(ROOT, "data", "dataset_phishing.csv"), usecols=["url", "status"])
raw_rows = len(df)
df = df.dropna().drop_duplicates(subset="url").reset_index(drop=True)
X = pd.DataFrame([extract_features(u) for u in df["url"]])
y = (df["status"] == "phishing").astype(int)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
bundle = joblib.load(os.path.join(ROOT, "phishguard_url_model.pkl"))
model, cols = bundle["model"], bundle["columns"]
prob = model.predict_proba(X_te[cols])[:, 1]
pred = (prob >= 0.5).astype(int)

stats = {"raw_rows": raw_rows, "unique_rows": len(df), "duplicates_removed": raw_rows - len(df)}

# 1. Class-wise feature means
key = ["length_url", "length_host", "length_path", "nb_dots", "nb_hyphens", "nb_slash",
       "nb_www", "nb_qm", "https", "ip_in_host", "nb_subdomains", "ratio_digits_url",
       "suspicious_words", "hyphen_in_host", "shortener", "host_entropy"]
means = X.groupby(y)[key].mean().T
means.columns = ["Legitimate", "Phishing"]
means.round(3).to_csv(os.path.join(OUT, "class_means.csv"))

# 2. URL length distribution
fig, ax = plt.subplots(figsize=(6, 3.6))
for lab, name, c in [(0, "Legitimate", "#16a34a"), (1, "Phishing", "#dc2626")]:
    ax.hist(X.loc[y == lab, "length_url"].clip(upper=250), bins=50, alpha=0.6, label=name, color=c)
ax.set_xlabel("URL length (characters, capped at 250)")
ax.set_ylabel("Number of URLs")
ax.set_title("Distribution of URL length by class")
ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT, "url_length_hist.png"), dpi=200); plt.close(fig)

# 3. Share of URLs with selected binary signals, by class
sig = pd.DataFrame({
    "Uses HTTPS": X["https"] > 0,
    "Contains 'www'": X["nb_www"] > 0,
    "Has scam word": X["suspicious_words"] > 0,
    "Hyphen in host": X["hyphen_in_host"] > 0,
    "IP address host": X["ip_in_host"] > 0,
    "Link shortener": X["shortener"] > 0,
})
share = sig.groupby(y).mean().T * 100
share.columns = ["Legitimate", "Phishing"]
share.round(1).to_csv(os.path.join(OUT, "signal_share.csv"))
fig, ax = plt.subplots(figsize=(6.5, 3.6))
idx = range(len(share))
ax.bar([i - 0.2 for i in idx], share["Legitimate"], 0.4, label="Legitimate", color="#16a34a")
ax.bar([i + 0.2 for i in idx], share["Phishing"], 0.4, label="Phishing", color="#dc2626")
ax.set_xticks(list(idx), share.index, rotation=20, ha="right")
ax.set_ylabel("% of URLs in class")
ax.set_title("How often each warning sign appears")
ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT, "signal_share.png"), dpi=200); plt.close(fig)

# 4. Threshold sensitivity
rows = []
for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
    p = (prob >= t).astype(int)
    rows.append({"threshold": t, "accuracy": accuracy_score(y_te, p), "precision": precision_score(y_te, p),
                 "recall": recall_score(y_te, p), "f1": f1_score(y_te, p)})
pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT, "threshold.csv"), index=False)

# 5. Error analysis examples
te = df.loc[X_te.index].assign(prob=prob, pred=pred, y=y_te.values)
fp = te[(te.y == 0) & (te.pred == 1)].sort_values("prob", ascending=False)
fn = te[(te.y == 1) & (te.pred == 0)].sort_values("prob")
stats["false_positives"] = int(len(fp)); stats["false_negatives"] = int(len(fn))
pd.concat([fp.head(6).assign(kind="False positive"), fn.head(6).assign(kind="False negative")])[
    ["kind", "url", "prob"]].to_csv(os.path.join(OUT, "errors.csv"), index=False)

# 6. Prediction speed (feature extraction + model) for a single URL
t = time.perf_counter()
for u in df["url"].iloc[:500]:
    model.predict_proba(pd.DataFrame([extract_features(u)])[cols])
stats["ms_per_url"] = round((time.perf_counter() - t) / 500 * 1000, 2)

# 7. Sample URLs used in testing the live app
samples = ["https://www.google.com", "https://www.amity.edu", "https://github.com/nideeshvv-Amity",
           "http://bit.ly/3xYz12", "http://secure-update-bank-account.example-login.com/signin",
           "http://192.168.10.5/paypal/login-verify-account.php"]
sp = model.predict_proba(pd.DataFrame([extract_features(u) for u in samples])[cols])[:, 1]
pd.DataFrame({"url": samples, "prob": (sp * 100).round(1)}).to_csv(os.path.join(OUT, "samples.csv"), index=False)

with open(os.path.join(OUT, "stats.json"), "w") as fh:
    json.dump(stats, fh, indent=2)


# 8. Architecture and methodology diagrams
def box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec="#1e293b", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10, wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.4, color="#1e293b"))


fig, ax = plt.subplots(figsize=(8, 3.4)); ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis("off")
box(ax, 0.1, 1.5, 1.6, 1, "User's\nbrowser", "#e0e7ff")
box(ax, 2.3, 1.5, 1.8, 1, "Flask web app\n(app.py)", "#fef3c7")
box(ax, 4.7, 2.6, 2.0, 1, "Feature extraction\n(features.py)\n28 features", "#dcfce7")
box(ax, 4.7, 0.4, 2.0, 1, "XGBoost model\n(.pkl)", "#fee2e2")
box(ax, 7.3, 1.5, 2.5, 1, "Result page:\nverdict, %, reasons", "#e0e7ff")
arrow(ax, 1.7, 2.0, 2.3, 2.0); arrow(ax, 4.1, 2.2, 4.7, 3.0); arrow(ax, 5.7, 2.6, 5.7, 1.4)
arrow(ax, 6.7, 0.9, 7.3, 1.8); arrow(ax, 4.1, 1.8, 4.7, 1.0)
ax.text(2.0, 2.15, "URL", ha="center", fontsize=9)
ax.text(5.0, 0.05, "Hosted on Render (gunicorn), code on GitHub", ha="center", fontsize=9, style="italic")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "architecture.png"), dpi=200); plt.close(fig)

steps = ["Problem\ndefinition", "Data\ncollection", "Feature\nengineering", "Model training\n& comparison",
         "Evaluation", "Web app &\ndeployment"]
fig, ax = plt.subplots(figsize=(9, 1.9)); ax.set_xlim(0, 12); ax.set_ylim(0, 2); ax.axis("off")
for i, s in enumerate(steps):
    box(ax, 0.1 + i * 2, 0.4, 1.7, 1.2, s, "#e0e7ff" if i % 2 == 0 else "#dcfce7")
    if i < len(steps) - 1:
        arrow(ax, 1.8 + i * 2, 1.0, 2.1 + i * 2, 1.0)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "methodology.png"), dpi=200); plt.close(fig)

# 9. Screenshots of the web app (rendered by the real Flask templates, captured with headless Edge)
import app as webapp  # noqa: E402
css = open(os.path.join(ROOT, "static", "style.css"), encoding="utf-8").read()
client = webapp.app.test_client()
pages = {"home": client.get("/"),
         "safe": client.post("/", data={"url": "https://www.google.com"}),
         "phishing": client.post("/", data={"url": "http://192.168.10.5/paypal/login-verify-account.php"})}
edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
for name, resp in pages.items():
    html = resp.get_data(as_text=True)
    html = re.sub(r'<link rel="stylesheet"[^>]*>', f"<style>{css}</style>", html)
    path = os.path.join(OUT, f"_shot_{name}.html")
    open(path, "w", encoding="utf-8").write(html)
    h = 560 if name == "home" else 900
    subprocess.run([edge, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                    f"--window-size=760,{h}", f"--screenshot={os.path.join(OUT, 'screen_' + name + '.png')}",
                    "file:///" + path.replace("\\", "/")], check=True, capture_output=True, timeout=60)
    os.remove(path)

print(json.dumps(stats, indent=2))
print(means.round(3).to_string())
print(share.round(1).to_string())
print(pd.DataFrame(rows).round(4).to_string())
print(pd.read_csv(os.path.join(OUT, "errors.csv")).to_string())
