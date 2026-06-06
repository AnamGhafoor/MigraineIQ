# MigraineIQ — Smart Migraine Tracking & Insight System

MigraineIQ is a calm, patient-friendly migraine tracking web application that helps users log migraine episodes, understand possible triggers, view prediction insights, and generate monthly reports.

This project combines a Flask web app, machine learning prediction, weather/AQI integration, user authentication, daily migraine logging, prediction explanation, and CSV report export.

---

## Features

- User signup and login system
- Calm migraine check-in interface
- Pain level, location, trigger, sleep, stress, screen time, duration, and symptoms logging
- Machine learning based migraine severity prediction
- Prediction confidence and explanation
- Weather and AQI integration
- Monthly migraine reports
- CSV export for doctor-friendly tracking
- Responsive and soft UI design for migraine-sensitive users
- Health disclaimer included for safe usage

---

## Screenshots

### Login Page
![Login Page](screenshots/login.png)

### Home Check-in Page
![Home Page](screenshots/home.png)

### Result Page
![Result Page](screenshots/result.png)

### Reports Page
![Reports Page](screenshots/reports.png)

---

## Tech Stack

- Python
- Flask
- Flask-SQLAlchemy
- SQLite
- Scikit-learn
- Pandas
- NumPy
- Joblib
- Requests
- HTML
- CSS
- JavaScript
- OpenWeather API

---

## Project Structure

```text
ML PROJECT/
│
├── app/
│   ├── app.py
│   ├── static/
│   │   ├── style.css
│   │   ├── app.js
│   │   └── favicon.svg
│   └── templates/
│       ├── login.html
│       ├── signup.html
│       ├── index.html
│       ├── result.html
│       └── reports.html
│
├── src/
│   ├── predict.py
│   ├── weather.py
│   ├── config.py
│   ├── feature_engineering.py
│   └── explainability.py
│
├── models/
├── data/
├── screenshots/
│   ├── login.png
│   ├── home.png
│   ├── result.png
│   └── reports.png
│
├── README.md
├── requirements.txt
└── .gitignore