# Hotel Booking Cancellation Prediction

Predicts whether a hotel booking will be cancelled. The project is a reproducible
ML pipeline (DVC + MLflow + Optuna) with a Streamlit app that runs in Docker.

## Project structure

```text
Hotel_Cancellation_Project/
├── .github/workflows/ci.yml      # GitHub Actions (syntax check)
├── data/
│   ├── raw/hotel_bookings.csv    # original dataset
│   ├── ingested/                 # stage 1 output   (git-ignored)
│   └── processed/                # stage 2/3 output (git-ignored)
├── models/
│   ├── final_model.pkl           # model used by app.py / Docker
│   └── input_schema.json         # dropdown options + ranges for the app
├── reports/                      # model_comparison.csv, metrics.json, ...
├── src/
│   ├── data_ingestion.py         # stage 1: load + validate raw data
│   ├── data_preprocessing.py     # stage 2: clean rows, train/test split, schema
│   ├── feature_engineering.py    # stage 3: add_features() + encoders/scaler
│   ├── model_building.py         # stage 4: Optuna tuning + training (5 models)
│   └── model_evaluation.py       # stage 5: test scores, best model, final model
├── app.py                        # Streamlit app
├── Dockerfile
├── .dockerignore / .dvcignore / .gitignore
├── dvc.yaml                      # pipeline definition (dvc.lock appears after the first run)
├── params.yaml                   # all settings
├── requirements.txt              # full project
└── requirements-docker.txt       # slim runtime deps used by the Docker image
```

## 1. Get the project and train the model

The trained models are not stored on GitHub (`models/` is git-ignored and tracked by DVC),
so a fresh clone must create them first:

```bash
git clone https://github.com/sairampamula/hotel_cancellation_docker.git
cd hotel_cancellation_docker

python -m venv myenv
myenv\Scripts\activate            # Windows PowerShell: .\myenv\Scripts\Activate.ps1
pip install -r requirements.txt

dvc repro                         # runs all 5 stages and creates models/final_model.pkl
```

## 2. Run the app with Docker

Run this after `dvc repro` has created `models/final_model.pkl`:

```bash
docker build -t hotel-cancellation .
docker run -p 8501:8501 hotel-cancellation
```

Open http://localhost:8501

## 3. Set up the project locally

```powershell
python -m venv myenv
.\myenv\Scripts\Activate.ps1
pip install -r requirements.txt

git init
dvc init
```

## 4. Re-train with the DVC pipeline

```bash
dvc repro            # runs the 5 stages in order (skips stages whose inputs did not change)
mlflow ui --backend-store-uri sqlite:///mlflow.db     # compare runs at http://127.0.0.1:5000
```

You can also run one stage at a time, from the project root:

```bash
python -m src.data_ingestion
python -m src.data_preprocessing
python -m src.feature_engineering
python -m src.model_building
python -m src.model_evaluation
```

`dvc repro` overwrites `models/final_model.pkl` with the model chosen by
`model_evaluation.final_model` in `params.yaml` (`best` = highest test F1, or a
model name such as `Decision_Tree`). Rebuild the Docker image afterwards.

Run the app without Docker: `streamlit run app.py`

## Notes

- The saved model is a full pipeline (feature engineering + encoding + classifier), so
  it accepts raw booking columns. `add_features()` is stored inside the pickle, so the
  app does not need `src/`.
- The Docker image uses Python 3.11 and `scikit-learn==1.9.1`. Keep these the same as
  the environment that created the pickle, otherwise loading can fail.
- The risk score shown in the app is not a calibrated probability (models use
  `class_weight`).

## Author

SAIRAM PAMULA
