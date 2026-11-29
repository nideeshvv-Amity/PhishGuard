# PhishGuard

A simple Flask website that checks whether a URL looks safe or like a phishing link, using a trained XGBoost model (`phishguard_url_model.pkl`).

*BCA Major Project, Amity University Online*

## How it works

1. You paste a URL and click **Check**.
2. The URL is converted into 28 numeric features (length, number of dots/hyphens, HTTPS, IP address, suspicious words, etc.) by `extract_features` in `app.py`.
3. The XGBoost model returns the probability that the URL is phishing.
4. Below 50% shows **Safe** (green). 50% or above shows **Likely Phishing** (red). Either way you also get 3–5 plain-English reasons.

## Project structure

```
PhishGuard/
├── app.py                    # Flask app, feature extraction, prediction
├── phishguard_url_model.pkl  # Trained model + feature column order
├── requirements.txt          # Pinned package versions
├── render.yaml               # Render deployment settings
├── templates/index.html      # Web page
└── static/style.css          # Styling (mobile-friendly)
```

## How to run (Windows)

You need Python 3.11 or newer.

```bash
cd D:\PhishGuard
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

On macOS or Linux, activate the environment with `source venv/bin/activate`.

## Deployment (Render)

The app is deployed on [Render](https://render.com) straight from this GitHub repo.

- `render.yaml` describes the web service: Python 3.11, `pip install -r requirements.txt`, then `gunicorn app:app`.
- `requirements.txt` pins exact versions so the saved XGBoost model loads the same way it does locally.
- Every push to `main` triggers a new deploy automatically.

On the free plan the service sleeps after about 15 minutes idle, so the first request after that can take around 30 seconds.

## Example URLs to try

- `https://www.google.com`
- `http://192.168.10.5/paypal/login-verify-account.php`
- `http://secure-update-bank-account.example-login.com/signin`
