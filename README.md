# DOCTORED IMAGE

AI-powered image forgery detection project built with Django templates.

## Run locally

From `image_forgery_detection/`:

```bash
python -m pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

Open `http://127.0.0.1:8000/` in a browser. The migration step creates the built-in Django authentication tables and the private image-analysis record table.

## Pages

- Public: home, about, how it works, login, registration, and password reset.
- Account workspace: overview, image upload, result, history, reports, profile, and logout.

## Current integration status

- Registration, email sign-in, profile updates, and password reset use Django's existing user model. Password-reset email is written to the console until an email service is configured.
- Image uploads accept JPEG and PNG files up to 10 MB. Each record and image is scoped to its owner; images are served through an authenticated view.
- Dashboard counts and history are backed by the database. PDF reports include the saved upload details and status.
- The repository does not contain trained model weights or an inference service. New uploads are therefore marked **Inconclusive**. Confidence, forgery type, and localization are shown as unavailable; no heatmap or prediction is fabricated.
- Google OAuth is not configured. The sign-in option is shown as unavailable until credentials and a provider integration are supplied.

Connect and validate a trained classification/localization model before presenting authenticity predictions to users.
