import os, re, math
import warnings
from urllib.parse import urlparse
from collections import Counter

import joblib
import pandas as pd
from flask import Flask, render_template, request

warnings.filterwarnings("ignore", category=UserWarning)

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "phishguard_url_model.pkl")
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
columns = bundle["columns"]


def extract_features(url):
    u = str(url).strip()
    if not u.lower().startswith(("http://", "https://")):
        u = "http://" + u
    p = urlparse(u)
    host = p.netloc.lower()
    path = p.path + ("?" + p.query if p.query else "")
    low = u.lower()
    f = {}
    f["length_url"] = len(u)
    f["length_host"] = len(host)
    f["length_path"] = len(path)
    for name, ch in [("dots", "."), ("hyphens", "-"), ("at", "@"), ("qm", "?"),
                     ("and", "&"), ("eq", "="), ("underscore", "_"), ("tilde", "~"),
                     ("percent", "%"), ("slash", "/"), ("colon", ":"),
                     ("semicolon", ";"), ("www", "www"), ("com", ".com")]:
        f["nb_" + name] = low.count(ch)
    f["https"] = 1 if p.scheme == "https" else 0
    f["ip_in_host"] = 1 if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}(:\d+)?", host) else 0
    f["nb_subdomains"] = max(host.count(".") - 1, 0)
    f["ratio_digits_url"] = sum(c.isdigit() for c in u) / len(u)
    f["ratio_digits_host"] = sum(c.isdigit() for c in host) / max(len(host), 1)
    f["has_port"] = 1 if re.search(r":\d+$", host) else 0
    f["punycode"] = 1 if "xn--" in host else 0
    f["shortener"] = 1 if any(s in host for s in ["bit.ly", "goo.gl", "tinyurl", "t.co", "ow.ly", "is.gd", "cutt.ly"]) else 0
    f["suspicious_words"] = sum(w in low for w in ["login", "verify", "secure", "account", "update",
                                                    "bank", "signin", "confirm", "paypal", "free"])
    f["hyphen_in_host"] = 1 if "-" in host else 0
    counts = Counter(host)
    f["host_entropy"] = -sum((c / len(host)) * math.log2(c / len(host)) for c in counts.values()) if host else 0
    return f


def explain(f):
    """Plain-English reasons based on the extracted features."""
    warnings_, goods = [], []

    if f["ip_in_host"]:
        warnings_.append("Uses an IP address instead of a website name.")
    if f["shortener"]:
        warnings_.append("Uses a link shortener, which hides the real destination.")
    if f["nb_at"]:
        warnings_.append("Contains an '@' symbol, a trick used to disguise the real address.")
    if f["punycode"]:
        warnings_.append("Uses special encoded characters (punycode) that can imitate real brand names.")
    if f["suspicious_words"]:
        warnings_.append(f"Contains {f['suspicious_words']} word(s) often used in scams, like \"login\", \"verify\" or \"account\".")
    if not f["https"]:
        warnings_.append("Does not use HTTPS (no secure padlock connection).")
    if f["length_url"] > 75:
        warnings_.append(f"The URL is very long ({f['length_url']} characters).")
    if f["nb_subdomains"] >= 3:
        warnings_.append(f"Has many subdomains ({f['nb_subdomains']}), which can hide the real site.")
    if f["nb_hyphens"] >= 3 or f["hyphen_in_host"]:
        warnings_.append("Contains hyphens in the address, common in fake look-alike domains.")
    if f["has_port"]:
        warnings_.append("Uses an unusual port number in the address.")
    if f["ratio_digits_url"] > 0.15:
        warnings_.append("Contains an unusually high number of digits.")

    if f["https"]:
        goods.append("Uses HTTPS (secure connection).")
    if f["length_url"] <= 75:
        goods.append(f"The URL has a normal length ({f['length_url']} characters).")
    if not f["ip_in_host"]:
        goods.append("Uses a normal website name, not an IP address.")
    if not f["suspicious_words"]:
        goods.append("No common scam words like \"login\" or \"verify\" found.")
    if not f["shortener"]:
        goods.append("Not a shortened link.")
    if f["nb_subdomains"] < 3 and not f["hyphen_in_host"]:
        goods.append("Simple domain structure with few subdomains.")

    reasons = [("bad", r) for r in warnings_] + [("good", r) for r in goods]
    return reasons[:5]  # warnings first, then good signs


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    url = ""
    if request.method == "POST":
        url = request.form.get("url", "").strip()
        if url:
            feats = extract_features(url)
            X = pd.DataFrame([feats])[columns]
            prob = float(model.predict_proba(X)[0][1])
            result = {
                "phishing": prob >= 0.5,
                "percent": round(prob * 100, 1),
                "reasons": explain(feats),
            }
    return render_template("index.html", result=result, url=url)


if __name__ == "__main__":
    # Local run. On Render, gunicorn starts the app instead (see render.yaml).
    app.run(debug=False, host="127.0.0.1", port=int(os.environ.get("PORT", 5000)))
