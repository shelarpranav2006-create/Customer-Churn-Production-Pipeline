# Customer Churn Prediction

Predicts whether a telecom customer will leave (churn), and serves the model as a REST API.

**Dataset:** IBM Telco Customer Churn (7,043 customers, about 27% churn)

## Files

| File | What it does |
|---|---|
| `features.py` | Creates 3 new features |
| `train.py` | Cleans data, trains 3 models, picks the best, saves it |
| `app.py` | FastAPI app with a `/predict` endpoint |

## How to run

```bash
pip install -r requirements.txt
python train.py              # trains models (about 15 seconds)
uvicorn app:app --reload     # start the API
```

Then open http://127.0.0.1:8000/docs, click **POST /predict → Try it out → Execute**.

## Steps

1. **Cleaning:** `TotalCharges` is converted to a number (blank values become 0). Categorical columns are one-hot encoded and numeric columns are scaled.
2. **New features:**
   - `TenureGroup`: 0-1yr, 1-2yr, 2-4yr, 4yr+
   - `AvgMonthlySpend`: TotalCharges ÷ tenure
   - `NumServices`: number of services the customer uses
3. **Models:** Logistic Regression, Random Forest and Gradient Boosting. Each is tuned with `GridSearchCV` (5-fold cross-validation, scored on AUC-ROC).
4. **Choosing the best model by business impact:** every predicted churner gets a retention offer. The offer costs $100, and each churner it saves earns $300 net. The model that makes the most profit is chosen.

## Results (test set, 1,409 customers)

| Model | AUC-ROC | PR-AUC | Precision | Recall | Profit |
|---|---|---|---|---|---|
| Logistic Regression | 0.841 | 0.631 | 0.497 | 0.786 | $58,500 |
| **Random Forest** ✅ | 0.845 | 0.652 | 0.527 | 0.797 | **$62,600** |
| Gradient Boosting | 0.846 | 0.664 | 0.514 | 0.807 | $62,100 |

Random Forest is chosen because it makes the most profit.

## API example

Request: `POST /predict`

```json
{"tenure": 1, "Contract": "Month-to-month", "MonthlyCharges": 29.85, "TotalCharges": 29.85}
```

Response:

```json
{"churn_probability": 0.739, "churn_prediction": true}
```

Any field you leave out uses a default value, which you can see in `/docs`.
