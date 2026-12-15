<div align="center">

# DarPrice

**A house-price prediction service for Moroccan listings.**

[![CI](https://github.com/mohamedait-abbou/DarPrice-Moroccan-House-Price-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/mohamedait-abbou/DarPrice-Moroccan-House-Price-Prediction/actions/workflows/ci.yml)

Python · pandas · scikit-learn · XGBoost · FastAPI · Streamlit · Docker

</div>

DarPrice takes the data from two scraped listing sources, cleans it, trains a
model, and serves the full preprocessing and prediction pipeline through an API.
It also includes a Streamlit interface and an error-analysis report.

![Predicted versus actual prices](reports/predicted_vs_actual.png)

## Results

The cleaned dataset contains 7,014 listings. The final model is XGBoost, selected
with shuffled 5-fold cross-validation and evaluated once on a held-out 20% test
set.

| Metric | Value |
|---|---:|
| MAE | 567,944 MAD |
| RMSE | 902,824 MAD |
| R² | 0.900 |
| Median absolute error | 334,542 MAD |
| MAPE | 18.4% |
| Predictions within 20% | 60.4% |

The target is `log1p(price)` because the raw prices are heavily right-skewed.
Area is the strongest feature by a wide margin, followed by property type and city.

The committed model was produced with `python -m src.train --quick`. Running the
full training command performs the RandomizedSearchCV tuning and can produce
slightly different scores. The evaluation protocol is the same in both cases.

## API

```bash
uvicorn app.main:app --reload
```

The interactive docs are at `http://localhost:8000/docs`.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "city": "casablanca",
    "neighborhood": "maarif",
    "property_type": "appartement",
    "condition": "bon etat",
    "area": 100,
    "rooms": 3,
    "bathrooms": 2,
    "floor": 2,
    "age": 10,
    "amenities_count": 3
  }'
```

```json
{
  "predicted_price_MAD": 1429120,
  "predicted_price_per_sqm_MAD": 14291,
  "currency": "MAD",
  "model": "XGBoost"
}
```

Endpoints: `/health`, `/metadata`, `/model-info`, `/predict`, and
`/predict/batch`. Text fields are normalized at request time, so `Casablanca`
and `casablanca` produce the same result.

## Run locally

Requires Python 3.12+.

```bash
git clone https://github.com/mohamedait-abbou/DarPrice-Moroccan-House-Price-Prediction.git
cd DarPrice-Moroccan-House-Price-Prediction
python -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt

uvicorn app.main:app --reload
```

Streamlit UI:

```bash
pip install -r requirements-streamlit.txt
streamlit run app/streamlit_app.py
```

Docker, including the API and UI:

```bash
docker compose up --build
# API: http://localhost:8000/docs
# UI:  http://localhost:8501
```

Retrain or regenerate the reports:

```bash
python -m src.train
python -m src.evaluate
```

Run the checks:

```bash
make check
```

## How it fits together

```text
raw CSV files
    │  src/prep_data.py: merge, normalize, remove leakage and outliers
    ▼
data/processed/houses_combined.csv
    │  src/train.py
    ▼
FeatureEngineer → imputer/scaler/encoder → XGBoost
    │
    ├── models/darprice_model.joblib
    ├── models/metadata.json
    └── reports/error analysis
    ▼
FastAPI (`/predict`) → Streamlit UI
```

The feature engineering and encoding live inside the saved scikit-learn
pipeline, so training and serving apply the same transformations.

## Project layout

```text
app/          FastAPI service and Streamlit UI
src/          data preparation, features, training, evaluation
tests/        33 unit and API tests
data/         processed dataset and schema notes
models/       trained pipeline and metadata
reports/      charts and error-analysis tables
docs/         model card
```

## What I would improve

- Add prediction intervals instead of returning a single point estimate.
- Validate on newer listings to check for drift over time.
- Deploy the API publicly; the current repository includes a Render blueprint but no live URL.
- Monitor input distributions and prediction errors after deployment.

The reported score is from one held-out split. It is not a claim about every
Moroccan property or every future listing.

## Data

The raw sources are not committed under the MIT licence. See
[`data/README.md`](data/README.md) for provenance and rebuild instructions, and
[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) for intended use and limitations.

## Licence

MIT for the code. The source data keeps its own terms.
