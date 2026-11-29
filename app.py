import os
import warnings

import joblib
import pandas as pd
from flask import Flask, render_template, request

from features import extract_features

warnings.filterwarnings("ignore", category=UserWarning)

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "phishguard_url_model.pkl")
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
columns = bundle["columns"]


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
