# Crop Recommendation ML

Machine-learning project for recommending a crop from soil nutrients and environmental conditions.

The analysis compares Decision Tree, Random Forest, KNN, Naive Bayes, and SVM classifiers, then applies hyperparameter tuning to each model. The final tuned Random Forest model is saved for reuse.

## Dataset

The dataset is stored at `dataset/Crop_recommendation.csv`.

| Column | Description |
|---|---|
| `N` | Ratio of nitrogen in the soil |
| `P` | Ratio of phosphorus in the soil |
| `K` | Ratio of potassium in the soil |
| `temperature` | Temperature in degrees Celsius |
| `humidity` | Relative humidity in percent |
| `ph` | Soil pH |
| `rainfall` | Rainfall in mm |
| `label` | Recommended crop |

## Setup

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

Launch the notebook:

```bash
jupyter notebook notebooks/Crop_Recommendation_Analysis.ipynb
```

Run all cells from the project root. The notebook loads the dataset from `dataset/Crop_recommendation.csv` and writes the trained model and comparison CSV files to `results/`.

## Workflow

The notebook covers:

- Exploratory data analysis and feature distribution plots
- Outlier and correlation analysis
- Crop-wise feature comparisons
- Stratified train/test splitting
- Baseline comparison of five classifiers
- Stratified 5-fold cross-validation and hyperparameter tuning
- Feature importance analysis
- Crop prediction with a saved Random Forest model

## Model results

The tuned model comparison is available in `results/tuned_model_comparison.csv`. Random Forest and Naive Bayes achieved the strongest test performance in the recorded results.

| Model | Test accuracy | Test macro F1 |
|---|---:|---:|
| Random Forest | 99.55% | 99.55% |
| Naive Bayes | 99.55% | 99.54% |
| SVM | 98.86% | 98.87% |
| KNN | 98.18% | 98.16% |
| Decision Tree | 97.95% | 97.94% |

Baseline metrics are in `results/model_comparison.csv`, and `results/baseline_vs_tuned.csv` compares baseline and tuned test performance.

## Make a prediction

After running the notebook, load the saved model with Joblib:

```python
import joblib
import pandas as pd

model = joblib.load("results/crop_recommendation_model.pkl")

sample = pd.DataFrame([{
    "N": 13,
    "P": 23,
    "K": 6,
    "temperature": 23.961476,
    "humidity": 90.26408,
    "ph": 7.365338,
    "rainfall": 102.69587,
}])

recommendation = model.predict(sample)

print(recommendation[0])
```

## Project structure

- `dataset/Crop_recommendation.csv` — source dataset
- `notebooks/Crop_Recommendation_Analysis.ipynb` — data analysis, training, tuning, and prediction notebook
- `results/model_comparison.csv` — baseline model metrics
- `results/tuned_model_comparison.csv` — tuned model metrics and parameters
- `results/baseline_vs_tuned.csv` — baseline-versus-tuned comparison
- `results/crop_recommendation_model.pkl` — saved tuned Random Forest model
