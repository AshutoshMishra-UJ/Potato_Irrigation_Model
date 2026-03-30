# Potato Crop Water Requirement Prediction

An end-to-end ML + analytics web application for potato irrigation planning.

## What Makes This Project Recruiter-Ready

- Live prediction with agronomy-aware irrigation recommendations.
- Stage-aware advisory using Days After Sowing (DAS).
- Advanced EDA dashboard for base dataset analysis.
- Separate live EDA page for user-entered prediction history that updates after each model run.
- Model diagnostics: comparison against historical profile mean for the same environment context.

## Tech Stack

- Python 3.12
- Flask
- scikit-learn
- pandas
- joblib
- Chart.js
- HTML/CSS/JavaScript

## Project Pages

- Main dashboard: `/`
  - Scenario input
  - Model prediction
  - Irrigation plan with timing/frequency
  - Full EDA over source dataset
- Live prediction EDA: `/prediction-eda`
  - EDA over session prediction runs only
  - Auto-refresh every 5 seconds
  - Correlation, distribution, grouped means, and run history table

## Run Locally

From the parent workspace root:



Open: http://127.0.0.1:5000

## ML Model Used

- Algorithm: `RandomForestRegressor(random_state=42)`
- Task type: Regression (predict continuous water requirement)
- Dataset rows used for potato: `192`
- Split strategy: `train_test_split(test_size=0.2, random_state=42)`
- Feature engineering: One-hot encoding for `SOIL TYPE`, `REGION`, `WEATHER CONDITION` + passthrough numeric temperature features

## Model Performance (Regression Metrics)

All metrics below are evaluated on the test split unless noted.

- Train R2 Score: `0.9968`
- Test R2 Score: `0.9781`
- MAE (Mean Absolute Error): `0.4147`
- RMSE (Root Mean Squared Error): `0.5005`
- MAPE (Mean Absolute Percentage Error): `25.59%`
- Explained Variance Score: `0.9787`
- Median Absolute Error: `0.3657`

## About Accuracy, Precision, Recall, and F1

- This project is a **regression** problem, so `precision`, `recall`, `F1-score`, and classification `accuracy` are not the correct evaluation metrics.
- For regression, the correct performance indicators are `R2`, `MAE`, `RMSE`, `MAPE`, and related error-based scores.

## How It Works (Project Architecture & Flow)

1. **Data Processing & Feature Engineering**: 
   - Uses `pandas` to load and prepare the dataset.
   - A `ColumnTransformer` paired with `OneHotEncoder` handles categorical variables (`SOIL TYPE`, `REGION`, `WEATHER CONDITION`) so the model can understand text data without assuming numerical ranks.
2. **Model Training**:
   - A `RandomForestRegressor` ensemble model is trained on the processed features. Random Forest is highly effective here because it easily captures complex, non-linear weather and soil interactions.
   - The trained pipeline is serialized (saved) via `joblib`.
3. **Application Backend (Flask)**:
   - A Python Flask server loads the saved model into memory.
   - It provides RESTful API endpoints (`/api/predict`, `/api/eda`) to process web requests.
   - It computes agronomic constraints (like calculating the Growth Stage based on *Days After Sowing*) and maintains an in-memory history of the session.
4. **Interactive Frontend & Real-Time Analytics**:
   - The UI requests predictions asynchronously (AJAX).
   - JavaScript charting libraries (`Chart.js` & `Plotly.js`) consume the JSON APIs to render real-time Exploratory Data Analysis (EDA), calculating complex math like IQR (Interquartile Range) for outlier detection and OLS for linearity directly in the browser.

## API Endpoints

- `GET /api/eda` - EDA payload for source dataset.
- `POST /api/predict` - prediction + irrigation plan; also logs run into session history.
- `GET /api/session-eda` - EDA payload for user-entered prediction history.
- `POST /predict_api` - legacy prediction endpoint.

## Input Features

- SOIL TYPE
- REGION
- WEATHER CONDITION
- TEMP_MIN
- TEMP_MAX
- DAYS_AFTER_SOWING

## Output

- Predicted water requirement in `L/m2/day`.
- Irrigation priority (Low/Medium/High).
- Suggested timing and frequency.
- Heat advisory and post-operation irrigation note.
- Growth-stage guidance by DAS.

## Notes

- Session prediction history is in-memory and resets when the Flask app restarts.
- For production deployment, use persistent storage and a production WSGI server.
