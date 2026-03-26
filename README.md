# MDR-TB Risk Predictor

**Explainable Machine Learning-Based Prediction of Multidrug-Resistant Tuberculosis Using Clinical and Epidemiological Variables in a Resource-Limited Setting**

**🔗 Live App:** [drtbpredictor.netlify.app](https://drtbpredictor.netlify.app) | **API:** [mdr-tb-predictor-api.onrender.com](https://mdr-tb-predictor-api.onrender.com/health)

**🔗 Live App:** [drtbpredictor.netlify.app](https://drtbpredictor.netlify.app) | **API:** [mdr-tb-predictor-api.onrender.com](https://mdr-tb-predictor-api.onrender.com/health)

A web-based clinical decision support tool that predicts MDR-TB risk using 12 clinical and epidemiological variables available at district-level health facilities. Built with a Logistic Regression model trained on the Brazilian SINAN-TB dataset (n=5,384; AUC=0.594).

> **For Research and Educational Purposes Only.** This tool is not a diagnostic device and must not replace clinical judgment or confirmatory drug susceptibility testing.

---

## Author

**Dr. Silas Joy Agbesi, MBChB**  
Deputy Clinical Coordinator  
Akim Oda Government Hospital, Eastern Region, Ghana  
Email: Agbesi.Silas@ghs.gov.gh

---

## Manuscript

The full research manuscript is available for download:

- **[DRTB_Manuscript_Agbesi_FINAL.pdf](manuscript/DRTB_Manuscript_Agbesi_FINAL.pdf)** (PDF)
- **[DRTB_Manuscript_Agbesi_FINAL.docx](manuscript/DRTB_Manuscript_Agbesi_FINAL.docx)** (Word)

Reported per TRIPOD+AI guidelines. Includes embedded figures, model comparison tables, SHAP/LIME explainability analysis, and three-scenario sensitivity analysis.

---

## Project Structure

```
mdr-tb-api/
├── README.md
├── backend/                    # Flask API (deploy on Render)
│   ├── app.py                  # Prediction API with model weights
│   ├── requirements.txt        # Python dependencies
│   └── render.yaml             # Render deployment config
├── frontend/                   # Web app (deploy on Netlify)
│   ├── index.html              # Complete PWA with offline fallback
│   └── netlify.toml            # Netlify config
├── manuscript/                 # Research paper
│   ├── DRTB_Manuscript_Agbesi_FINAL.pdf
│   └── DRTB_Manuscript_Agbesi_FINAL.docx
├── datasets/                   # Training data
│   ├── drtb_mdr_vs_sensitive.csv    # Primary (MDR vs Sensitive, n=5,384)
│   └── drtb_dataset_10000_v5.csv    # Sensitivity analysis (all DR, n=5,384)
├── models/                     # Trained model artifacts
│   ├── model_Logistic_Regression.joblib
│   ├── preprocessor.joblib
│   ├── pwa_model_weights.json
│   ├── scaler_params.json
│   ├── model_comparison.csv
│   ├── feature_importance_shap.csv
│   └── metadata.json
├── figures/                    # Publication-quality figures (300 DPI)
│   ├── opt_fig1_roc_curves.png
│   ├── opt_fig2_pr_curves.png
│   ├── opt_fig3_confusion_matrix.png
│   ├── opt_fig4_model_ranking.png
│   ├── opt_fig5_shap_beeswarm.png
│   ├── opt_fig6_shap_bar.png
│   ├── opt_fig7_shap_waterfall_patient001.png
│   ├── opt_fig8_shap_waterfall_patient002.png
│   ├── opt_fig9_shap_waterfall_patient003.png
│   ├── opt_fig10_lime_patient001.png
│   ├── opt_fig11_lime_patient002.png
│   ├── opt_fig12_lime_patient003.png
│   ├── opt_fig_eda_target.png
│   ├── opt_fig_eda_age.png
│   └── opt_fig_eda_missing.png
└── code/                       # ML pipeline source code
    ├── explainable_ml_framework_v2.py   # OOP ML framework (6 models)
    ├── extract_drtb_v5.py               # Dataset extraction (Termux)
    └── extract_mdr_vs_sensitive.py      # MDR-TB extraction (Termux)
```

---

## Model Details

| Parameter | Value |
|-----------|-------|
| Algorithm | Logistic Regression |
| Outcome | MDR-TB (TEST_SENSI=6) vs Drug-Sensitive (TEST_SENSI=1) |
| Dataset | Brazilian SINAN-TB (2001–2020) |
| Sample | n=5,384 balanced (2,692 per class) |
| AUC-ROC | 0.594 |
| Sensitivity | 0.677 |
| Specificity | 0.460 |
| F1-Score | 0.610 |
| Features | 12 clinical/epidemiological predictors |
| Explainability | SHAP + LIME dual framework |

### Model Comparison (6 algorithms)

| Model | Test AUC | Sensitivity | Specificity | F1 |
|-------|----------|-------------|-------------|-----|
| Logistic Regression | **0.594** | 0.677 | 0.460 | 0.610 |
| Random Forest | 0.587 | 0.652 | 0.479 | 0.600 |
| Naive Bayes | 0.585 | 0.292 | 0.811 | 0.394 |
| LightGBM | 0.583 | 0.680 | 0.405 | 0.598 |
| XGBoost | 0.566 | 0.621 | 0.451 | 0.572 |
| SVM | 0.556 | 0.613 | 0.445 | 0.566 |

### Sensitivity Analysis

| Outcome Definition | Best Model | AUC-ROC | n |
|---|---|---|---|
| MDR-TB vs Sensitive (primary) | Logistic Regression | 0.594 | 5,384 |
| All DR vs Sensitive (balanced) | XGBoost | 0.559 | 5,384 |
| All DST-tested (natural imbalance) | Random Forest | 0.562 | 78,188 |

---

## Deployment

### Backend API (Render)

```bash
cd backend
pip install -r requirements.txt
gunicorn app:app --bind 0.0.0.0:5000
```

**Endpoints:**
- `GET /health` — Returns model info and status
- `POST /predict` — Accepts patient JSON, returns prediction + feature contributions

### Frontend (Netlify)

1. Edit `frontend/index.html` — update `API_URL` with your Render URL
2. Deploy `frontend/` to Netlify

The frontend includes **offline fallback** — if the API is unreachable, predictions run client-side using embedded model weights. The web app also includes a **report export** feature for downloading patient risk assessments.

---

## API Usage

```bash
curl -X POST https://YOUR-RENDER-URL/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 38,
    "sex": "Male",
    "hiv_status": "Negative",
    "treatment_history": "Relapse",
    "smear_result": "Positive",
    "culture_result": "Positive",
    "diabetes": "No",
    "chest_xray": "Suspicious",
    "tb_form": "Pulmonary",
    "alcohol_use": "Yes",
    "smoking": "No",
    "illicit_drugs": "No"
  }'
```

---

## Data Source

SINAN-TB data from:

> Lino Ferreira da Silva Barros MH, Oliveira Alves G, Morais Fagundes L, et al. A Brazilian classified dataset for tuberculosis research and prognosis. *Sci Data*. 2022;9(1):771.  
> DOI: [10.1038/s41597-022-01892-4](https://doi.org/10.1038/s41597-022-01892-4)  
> Mendeley Data: [10.17632/fkpfd5b9n9.5](https://doi.org/10.17632/fkpfd5b9n9.5)

---

## License

MIT

---

## Citation

If you use this tool or code in your research, please cite:

```
Agbesi SJ. Explainable Machine Learning-Based Prediction of Multidrug-Resistant
Tuberculosis Using Clinical and Epidemiological Variables in a Resource-Limited Setting.
2026. Available from: https://github.com/Joysilas389/mdr-tb-api
```
