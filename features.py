"""URL feature extraction shared by training (train_model.py) and the website (app.py).

Both files import this one function, so the model always sees features
computed in exactly the same way it was trained on.
"""
import re
import math
from urllib.parse import urlparse
from collections import Counter

SHORTENERS = ["bit.ly", "goo.gl", "tinyurl", "t.co", "ow.ly", "is.gd", "cutt.ly"]
SUSPICIOUS_WORDS = ["login", "verify", "secure", "account", "update",
                    "bank", "signin", "confirm", "paypal", "free"]


def extract_features(url):
    """Turn one URL string into a dict of 28 numeric features."""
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
    f["shortener"] = 1 if any(s in host for s in SHORTENERS) else 0
    f["suspicious_words"] = sum(w in low for w in SUSPICIOUS_WORDS)
    f["hyphen_in_host"] = 1 if "-" in host else 0
    counts = Counter(host)
    f["host_entropy"] = -sum((c / len(host)) * math.log2(c / len(host)) for c in counts.values()) if host else 0
    return f
