# Water Quality Prediction and Analysis

Machine learning project (VOIS AICTE Batch 2, 2026-2027) that predicts whether a water sample is **potable (1)** or **non-potable (0)** from nine physicochemical measurements.

> **Design priority: precision.** The costly error is a *false positive*, meaning unsafe water labelled as potable. The project therefore selects models and decision thresholds to maximise precision on the potable class, and reports the recall it gives up in exchange.

> **Disclaimer:** this is a learning/screening project. It must **not** replace official laboratory water testing.

---

## Repository contents

| File | Description |
|---|---|
| `Water_Quality_Prediction.ipynb` | Main notebook: EDA, modelling, evaluation, conclusions (outputs included) |
| `water_potability.csv` | Dataset (3,276 samples, 9 features + target) |
| `water_potability_pipeline.joblib` | Saved final model and tuned decision threshold (created by the notebook) |
| `README.md` | This file |

## Dataset

- **Shape:** 3,276 rows, 9 numeric features, 1 binary target (`Potability`)
- **Features:** `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`
- **Duplicates:** none
- **Missing values:** `Sulfate` 781 (23.84%), `ph` 491 (14.99%), `Trihalomethanes` 162 (4.95%)
- **Class balance:** 1,998 non-potable (60.99%) vs 1,278 potable (39.01%)

Because 61% of samples are non-potable, a model that always predicts "non-potable" scores 61% accuracy. Accuracy alone is therefore misleading, and models are judged on precision, recall and F1 for the potable class.

## Methodology

1. **EDA:** class balance, missing values, correlation heatmap, feature boxplots by potability.
2. **Split:** 80/20 stratified train/test split (`random_state=42`), which preserves the 61/39 ratio.
3. **Pipelines:** median imputation (plus standard scaling for Logistic Regression) is inside scikit-learn `Pipeline` objects, so imputation statistics are learned from training data only.
4. **Models:** Logistic Regression, Decision Tree (`max_depth=5`, `min_samples_leaf=20`), Random Forest.
5. **Tuning:** 5-fold stratified `GridSearchCV` on the Random Forest, scored on precision (best: `n_estimators=400`, `max_depth=10`, `min_samples_leaf=3`).
6. **Threshold tuning:** for each model, the decision threshold is chosen from out-of-fold training predictions (`cross_val_predict`) as the lowest threshold reaching a target precision of 0.75 with recall of at least 0.10. The recall floor stops a model from "winning" by predicting almost nothing.
7. **Model selection:** by cross-validated precision on training data only. The test set is used once, for the final report.

## Results (held-out test set, 656 samples)

| Model | Threshold | Accuracy | Precision | Recall | F1 | False positives | Predicted potable |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.50 (default) | 0.6098 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| Logistic Regression | 0.42 (tuned) | 0.6311 | 0.6346 | 0.1289 | 0.2143 | 19 | 52 |
| Decision Tree | 0.50 (default) | 0.6448 | 0.6322 | 0.2148 | 0.3207 | 32 | 87 |
| Decision Tree | 0.70 (tuned) | 0.6448 | 0.8108 | 0.1172 | 0.2048 | 7 | 37 |
| Random Forest | 0.50 (default) | 0.6616 | 0.7361 | 0.2070 | 0.3232 | 19 | 72 |
| **Random Forest (final)** | **0.53 (tuned)** | **0.6601** | **0.8000** | **0.1719** | **0.2830** | **11** | **55** |

**Final model: Random Forest at threshold 0.53.** It had the best cross-validated precision (0.75) with the highest recall among the tuned models. On the test set, 11 of its 55 "potable" predictions were wrong (precision 0.80).

The Decision Tree's tuned test precision (0.81) looks similar, but it rests on only 37 predictions, so the difference is within noise.

### Feature importance (Random Forest)

`Sulfate` (0.180) and `ph` (0.161) rank highest, followed by `Hardness` (0.127) and `Chloramines` (0.118). No feature dominates, which matches the weak correlations seen in the EDA.

## Key findings

- **Raising precision costs recall.** The final model labels only about 8% of samples as potable and finds only about 17% of truly potable samples. That is intended behaviour for a conservative screening tool.
- **Modest performance is expected.** Every feature is only weakly correlated with the label and the class distributions overlap heavily. Overall accuracy of about 66% is only about 5 points above the 61% majority-class baseline.
- **Even the tuned model is not safe to rely on.** About 1 in 5 "potable" predictions is still wrong.

## Limitations

- No model here can certify water as safe.
- Features are weakly predictive, and the test set contains only about 55 positive predictions, so the precision estimate is noisy.
- About 15% of `ph` and 24% of `Sulfate` values were imputed with medians, which adds noise.
- The dataset's origin, sampling method and labelling criteria are undocumented, and one dataset gives no evidence of generalisation to other regions or sources.
- Key safety contaminants (bacteria, lead, pesticides) are not measured.

## How to run

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib jupyter
jupyter notebook Water_Quality_Prediction.ipynb
```

Keep `water_potability.csv` in the same folder as the notebook and run all cells.

### Using the saved model

```python
import joblib
import pandas as pd

bundle = joblib.load("water_potability_pipeline.joblib")   # {"pipeline": ..., "threshold": ...}

sample = pd.DataFrame([{
    "ph": 7.1, "Hardness": 195.0, "Solids": 20500.0, "Chloramines": 7.2,
    "Sulfate": 330.0, "Conductivity": 420.0, "Organic_carbon": 14.0,
    "Trihalomethanes": 66.0, "Turbidity": 3.9,
}])

score = bundle["pipeline"].predict_proba(sample)[0, 1]
print("Potable" if score >= bundle["threshold"] else "Not classified potable", f"(score {score:.2%})")
```

The saved threshold must be applied; using the default 0.5 cutoff would change the model's behaviour.

## Tech stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib, Jupyter.