# PhishGuard

A simple Flask website that checks whether a URL looks safe or like a phishing link, using a trained XGBoost model (`phishguard_url_model.pkl`).

*BCA Major Project, Amity University Online*

## How it works

1. You paste a URL and click **Check**.
2. The URL is converted into 28 numeric features (length, number of dots/hyphens, HTTPS, IP address, suspicious words, etc.) by `extract_features` in `features.py`.
3. The XGBoost model returns the probability that the URL is phishing.
4. Below 50% shows **Safe** (green). 50% or above shows **Likely Phishing** (red). Either way you also get 3–5 plain-English reasons.

## Project structure

```
PhishGuard/
├── app.py                    # Flask app and prediction
├── features.py               # URL -> 28 features (shared by app and training)
├── train_model.py            # Trains and evaluates the model
├── phishguard_url_model.pkl  # Trained model + feature column order
├── data/dataset_phishing.csv # Training dataset (see below)
├── reports/                  # Metrics and charts produced by train_model.py
├── requirements.txt          # Pinned package versions (website)
├── requirements-train.txt    # Extra package for training charts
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

## Training the model

```bash
pip install -r requirements.txt -r requirements-train.txt
python train_model.py              # writes phishguard_url_model_retrained.pkl + reports/
python train_model.py --replace    # overwrites the model the website uses
```

**Dataset:** A. Hannousse and S. Yahiouche, *Web page phishing detection*, Mendeley Data, V3, 2021, [doi:10.17632/c2gw7fy2j4.3](https://doi.org/10.17632/c2gw7fy2j4.3) (CC BY 4.0). It has 11,430 URLs, half legitimate and half phishing. Only the `url` and `status` columns are used; the 28 features are recomputed from each URL by `features.py`.

**Results** (80/20 stratified split, `random_state=42`, 2,286 test URLs):

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| **XGBoost** (used by the website) | 0.898 | 0.898 | 0.898 | 0.898 | 0.963 |
| Random Forest | 0.899 | 0.890 | 0.909 | 0.900 | 0.960 |
| Logistic Regression | 0.836 | 0.837 | 0.833 | 0.835 | 0.913 |

XGBoost 5-fold cross-validation accuracy on the training set: 0.888 ± 0.004.

## Deployment (Render)

**Live demo:** https://phishguard-le65.onrender.com

The app is deployed on [Render](https://render.com) straight from this GitHub repo.

- `render.yaml` describes the web service: Python 3.11, `pip install -r requirements.txt`, then `gunicorn app:app`.
- `requirements.txt` pins exact versions so the saved XGBoost model loads the same way it does locally.
- Every push to `main` triggers a new deploy automatically.

On the free plan the service sleeps after about 15 minutes idle, so the first request after that can take around 30 seconds.

## Example URLs to try

- `https://www.google.com`
- `http://192.168.10.5/paypal/login-verify-account.php`
- `http://secure-update-bank-account.example-login.com/signin`
