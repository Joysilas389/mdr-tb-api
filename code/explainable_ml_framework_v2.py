"""
=============================================================================
ExplainableML Clinical Prediction Framework v2.0
=============================================================================
A reusable, object-oriented ML framework for clinical prediction modelling
with built-in explainability (SHAP + LIME).

Designed for resource-limited settings where clinical/epidemiological
variables are used instead of genomic data.

Author:  Dr. Silas Joy Agbesi, MBChB
         Deputy Clinical Coordinator
Institution: Akim Oda Government Hospital, Eastern Region, Ghana
Contact: Agbesi.Silas@ghs.gov.gh

Project: Explainable ML-Based Prediction of Drug-Resistant Tuberculosis

Six clinically relevant algorithms:
  1. Logistic Regression   — interpretable baseline, odds ratios
  2. Random Forest         — robust ensemble, handles mixed features
  3. XGBoost               — state-of-the-art tabular performance
  4. LightGBM              — efficient gradient boosting
  5. Support Vector Machine — effective in high-dimensional spaces
  6. Naive Bayes           — fast probabilistic baseline

Usage:
    from explainable_ml_framework_v2 import ClinicalPredictionPipeline
    pipeline = ClinicalPredictionPipeline(
        target_column='drug_resistance',
        project_name='DRTB_Prediction'
    )
    results = pipeline.run('drtb_dataset_5000_v2.csv')

License: MIT
Version: 2.0.0
=============================================================================
"""

import os
import json
import warnings
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import (
    StratifiedKFold, train_test_split, RandomizedSearchCV
)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.metrics import (
    roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve,
    brier_score_loss, f1_score, accuracy_score, recall_score,
    precision_score, average_precision_score, classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE

import shap
import lime.lime_tabular

warnings.filterwarnings('ignore')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s — %(levelname)s — %(message)s'
)
logger = logging.getLogger(__name__)

# Plot defaults
DPI = 300
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'figure.dpi': DPI,
    'savefig.dpi': DPI,
    'savefig.bbox': 'tight',
})


# =============================================================================
# 1. DATA PROCESSOR
# =============================================================================

class ClinicalDataProcessor:
    """
    Handles all data preprocessing for clinical ML models.

    - Automatic detection of numerical vs categorical features
    - Missing data imputation (median for numerical, mode for categorical)
    - One-hot encoding with unknown-category handling
    - Standard scaling for numerical features
    - SMOTE resampling for class imbalance (training set only)
    - Stratified train/test split preserving class ratios
    """

    def __init__(
        self,
        target_column: str = 'drug_resistance',
        numerical_features: Optional[List[str]] = None,
        categorical_features: Optional[List[str]] = None,
        test_size: float = 0.2,
        random_state: int = 42,
    ):
        self.target_column = target_column
        self.numerical_features = numerical_features
        self.categorical_features = categorical_features
        self.test_size = test_size
        self.random_state = random_state

        self.preprocessor = None
        self.feature_names_ = None
        self._is_fitted = False

    def _auto_detect_features(self, df: pd.DataFrame):
        """Detect numerical and categorical features automatically."""
        predictors = [c for c in df.columns if c != self.target_column]
        numerical, categorical = [], []
        for col in predictors:
            if df[col].dtype in ['int64', 'float64'] and df[col].nunique() > 10:
                numerical.append(col)
            else:
                categorical.append(col)
        return numerical, categorical

    def _build_preprocessor(self):
        """Build sklearn ColumnTransformer."""
        num_pipe = SkPipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
        ])
        cat_pipe = SkPipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(
                drop='first', sparse_output=False, handle_unknown='ignore'
            )),
        ])
        return ColumnTransformer([
            ('num', num_pipe, self.numerical_features),
            ('cat', cat_pipe, self.categorical_features),
        ], remainder='drop')

    def _get_feature_names(self) -> List[str]:
        """Extract feature names after one-hot encoding."""
        names = list(self.numerical_features)
        encoder = self.preprocessor.named_transformers_['cat'] \
            .named_steps['encoder']
        names.extend(encoder.get_feature_names_out(self.categorical_features))
        return names

    def fit_transform(self, df: pd.DataFrame):
        """
        Full preprocessing: detect features, split, transform, resample.

        Returns: X_train, X_test, y_train, y_test (numpy arrays)
        """
        # Auto-detect features if not specified
        if self.numerical_features is None or self.categorical_features is None:
            self.numerical_features, self.categorical_features = \
                self._auto_detect_features(df)

        logger.info(f"Numerical features  ({len(self.numerical_features)}): "
                    f"{self.numerical_features}")
        logger.info(f"Categorical features ({len(self.categorical_features)}): "
                    f"{self.categorical_features}")

        X = df[self.numerical_features + self.categorical_features].copy()
        y = df[self.target_column].values

        # Stratified split
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size,
            random_state=self.random_state, stratify=y
        )
        logger.info(f"Train/Test split: {len(X_train_raw)}/{len(X_test_raw)}")

        # Build and fit preprocessor
        self.preprocessor = self._build_preprocessor()
        X_train = self.preprocessor.fit_transform(X_train_raw)
        X_test = self.preprocessor.transform(X_test_raw)
        self.feature_names_ = self._get_feature_names()

        # SMOTE on training set only
        smote = SMOTE(random_state=self.random_state)
        X_train, y_train = smote.fit_resample(X_train, y_train)
        logger.info(f"After SMOTE: {len(X_train)} training samples")

        self._is_fitted = True
        return X_train, X_test, y_train, y_test

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data using fitted preprocessor."""
        if not self._is_fitted:
            raise RuntimeError("Call fit_transform() first.")
        return self.preprocessor.transform(
            df[self.numerical_features + self.categorical_features]
        )

    def save(self, filepath: str):
        """Save processor for deployment."""
        joblib.dump({
            'preprocessor': self.preprocessor,
            'feature_names': self.feature_names_,
            'numerical_features': self.numerical_features,
            'categorical_features': self.categorical_features,
            'target_column': self.target_column,
        }, filepath)
        logger.info(f"Processor saved: {filepath}")

    @classmethod
    def load(cls, filepath: str) -> 'ClinicalDataProcessor':
        """Load a saved processor."""
        state = joblib.load(filepath)
        obj = cls(
            target_column=state['target_column'],
            numerical_features=state['numerical_features'],
            categorical_features=state['categorical_features'],
        )
        obj.preprocessor = state['preprocessor']
        obj.feature_names_ = state['feature_names']
        obj._is_fitted = True
        return obj


# =============================================================================
# 2. MODEL TRAINER
# =============================================================================

# Six clinically relevant model configurations
MODEL_CONFIGS = {
    'Logistic Regression': {
        'model': lambda: LogisticRegression(
            max_iter=1000, random_state=42, class_weight='balanced'
        ),
        'params': {
            'C': [0.001, 0.01, 0.1, 1, 10, 100],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga'],
        },
    },
    'Random Forest': {
        'model': lambda: RandomForestClassifier(
            random_state=42, class_weight='balanced', n_jobs=-1
        ),
        'params': {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 5, 7, 10],
            'min_samples_split': [2, 5, 10],
            'max_features': ['sqrt', 'log2'],
        },
    },
    'XGBoost': {
        'model': lambda: XGBClassifier(
            random_state=42, eval_metric='logloss',
            use_label_encoder=False, n_jobs=-1
        ),
        'params': {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.05, 0.1],
            'scale_pos_weight': [1, 3, 5],
        },
    },
    'LightGBM': {
        'model': lambda: LGBMClassifier(
            random_state=42, class_weight='balanced',
            n_jobs=-1, verbose=-1
        ),
        'params': {
            'n_estimators': [100, 200, 300],
            'num_leaves': [15, 31, 63],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 5, 7],
        },
    },
    'SVM': {
        'model': lambda: SVC(
            random_state=42, probability=True, class_weight='balanced'
        ),
        'params': {
            'C': [0.1, 1, 10],
            'kernel': ['rbf', 'linear'],
            'gamma': ['scale', 'auto'],
        },
    },
    'Naive Bayes': {
        'model': lambda: GaussianNB(),
        'params': {
            'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6, 1e-5],
        },
    },
}


class ModelTrainer:
    """
    Trains and compares ML models with hyperparameter tuning.

    Uses stratified k-fold cross-validation and randomised search.
    """

    def __init__(
        self,
        model_configs: Optional[Dict] = None,
        cv_folds: int = 5,
        n_iter: int = 30,
        random_state: int = 42,
    ):
        self.model_configs = model_configs or MODEL_CONFIGS
        self.cv_folds = cv_folds
        self.n_iter = n_iter
        self.random_state = random_state

        self.results_ = {}
        self.trained_models_ = {}
        self.best_model_name_ = None
        self.best_model_ = None

    def train_single(self, name, cfg, X_train, y_train, X_test, y_test):
        """Train one model with hyperparameter tuning."""
        logger.info(f"Training {name}...")

        cv = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True,
            random_state=self.random_state
        )
        n_combos = 1
        for v in cfg['params'].values():
            n_combos *= len(v)

        search = RandomizedSearchCV(
            estimator=cfg['model'](),
            param_distributions=cfg['params'],
            n_iter=min(self.n_iter, n_combos),
            cv=cv, scoring='roc_auc',
            random_state=self.random_state,
            n_jobs=-1, verbose=0,
        )
        search.fit(X_train, y_train)
        best = search.best_estimator_

        y_pred = best.predict(X_test)
        y_proba = best.predict_proba(X_test)[:, 1]

        metrics = {
            'model_name': name,
            'best_params': search.best_params_,
            'cv_auc_mean': round(search.best_score_, 4),
            'cv_auc_std': round(
                search.cv_results_['std_test_score'][search.best_index_], 4
            ),
            'test_auc_roc': round(roc_auc_score(y_test, y_proba), 4),
            'test_accuracy': round(accuracy_score(y_test, y_pred), 4),
            'test_sensitivity': round(recall_score(y_test, y_pred), 4),
            'test_specificity': round(
                recall_score(y_test, y_pred, pos_label=0), 4
            ),
            'test_precision': round(
                precision_score(y_test, y_pred, zero_division=0), 4
            ),
            'test_f1': round(f1_score(y_test, y_pred), 4),
            'test_brier_score': round(brier_score_loss(y_test, y_proba), 4),
            'test_avg_precision': round(
                average_precision_score(y_test, y_proba), 4
            ),
            'y_pred': y_pred,
            'y_proba': y_proba,
        }

        logger.info(
            f"  {name}: AUC={metrics['test_auc_roc']}, "
            f"Sens={metrics['test_sensitivity']}, "
            f"Spec={metrics['test_specificity']}, "
            f"F1={metrics['test_f1']}"
        )
        return best, metrics

    def train_all(self, X_train, y_train, X_test, y_test):
        """Train all models and return comparison DataFrame."""
        for name, cfg in self.model_configs.items():
            model, metrics = self.train_single(
                name, cfg, X_train, y_train, X_test, y_test
            )
            self.trained_models_[name] = model
            self.results_[name] = metrics

        self.best_model_name_ = max(
            self.results_, key=lambda k: self.results_[k]['test_auc_roc']
        )
        self.best_model_ = self.trained_models_[self.best_model_name_]

        logger.info(f"Best model: {self.best_model_name_} "
                    f"(AUC={self.results_[self.best_model_name_]['test_auc_roc']})")
        return self.get_comparison_table()

    def get_comparison_table(self) -> pd.DataFrame:
        """Formatted comparison table of all models."""
        rows = []
        for name, m in self.results_.items():
            rows.append({
                'Model': name,
                'CV AUC (mean±std)': f"{m['cv_auc_mean']:.4f}±{m['cv_auc_std']:.4f}",
                'Test AUC-ROC': m['test_auc_roc'],
                'Accuracy': m['test_accuracy'],
                'Sensitivity': m['test_sensitivity'],
                'Specificity': m['test_specificity'],
                'Precision': m['test_precision'],
                'F1-Score': m['test_f1'],
                'Brier Score': m['test_brier_score'],
            })
        return pd.DataFrame(rows).sort_values(
            'Test AUC-ROC', ascending=False
        ).reset_index(drop=True)

    def save_best_model(self, filepath: str):
        """Save best model for deployment."""
        joblib.dump(self.best_model_, filepath)
        logger.info(f"Best model ({self.best_model_name_}) saved: {filepath}")


# =============================================================================
# 3. EXPLAINABILITY ENGINE
# =============================================================================

class ExplainabilityEngine:
    """
    Dual SHAP + LIME explainability framework.

    Provides global (population-level) and local (patient-level) model
    interpretability, essential for clinical trust and adoption.
    """

    def __init__(
        self,
        model,
        X_train: np.ndarray,
        feature_names: List[str],
        model_name: str = 'Model',
    ):
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names
        self.model_name = model_name
        self.shap_values_ = None

        # SHAP explainer
        if isinstance(model, (RandomForestClassifier, XGBClassifier, LGBMClassifier)):
            self.shap_explainer = shap.TreeExplainer(model)
        else:
            bg = shap.sample(X_train, min(100, len(X_train)))
            self.shap_explainer = shap.KernelExplainer(
                model.predict_proba, bg
            )

        # LIME explainer
        self.lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=X_train,
            feature_names=feature_names,
            class_names=['Drug-Sensitive', 'Drug-Resistant'],
            mode='classification',
            discretize_continuous=True,
        )

    def compute_shap_values(self, X: np.ndarray) -> np.ndarray:
        """Compute SHAP values for the drug-resistant class."""
        sv = self.shap_explainer.shap_values(X)
        if isinstance(sv, list):
            self.shap_values_ = sv[1]
        else:
            self.shap_values_ = sv
        return self.shap_values_

    def plot_shap_summary(self, X: np.ndarray, output_dir: str):
        """SHAP beeswarm + bar plots (global interpretability)."""
        os.makedirs(output_dir, exist_ok=True)
        if self.shap_values_ is None:
            self.compute_shap_values(X)

        # Beeswarm
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            self.shap_values_, X,
            feature_names=self.feature_names,
            max_display=15, show=False,
        )
        plt.title(f'SHAP Feature Importance — {self.model_name}',
                  fontweight='bold', fontsize=14)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/fig_shap_beeswarm.png', dpi=DPI)
        plt.close()

        # Bar
        plt.figure(figsize=(10, 6))
        shap.summary_plot(
            self.shap_values_, X,
            feature_names=self.feature_names,
            plot_type='bar', max_display=15, show=False,
        )
        plt.title(f'Mean |SHAP| Feature Importance — {self.model_name}',
                  fontweight='bold', fontsize=14)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/fig_shap_bar.png', dpi=DPI)
        plt.close()

        # Feature importance table
        mean_abs = np.abs(self.shap_values_).mean(axis=0)
        fi = pd.DataFrame({
            'feature': self.feature_names,
            'mean_abs_shap': mean_abs,
        }).sort_values('mean_abs_shap', ascending=False)
        fi.to_csv(f'{output_dir}/feature_importance_shap.csv', index=False)
        return fi

    def explain_patient(
        self, patient_data: np.ndarray,
        patient_id: str = 'Patient_001',
        output_dir: str = './outputs',
    ) -> Dict:
        """Patient-level explanation with SHAP waterfall + LIME."""
        os.makedirs(output_dir, exist_ok=True)
        patient_2d = patient_data.reshape(1, -1)

        pred = self.model.predict(patient_2d)[0]
        prob = self.model.predict_proba(patient_2d)[0]

        result = {
            'patient_id': patient_id,
            'prediction': int(pred),
            'label': 'Drug-Resistant' if pred == 1 else 'Drug-Sensitive',
            'prob_sensitive': round(float(prob[0]), 4),
            'prob_resistant': round(float(prob[1]), 4),
            'risk': 'HIGH' if prob[1] >= 0.7 else ('MODERATE' if prob[1] >= 0.4 else 'LOW'),
        }

        # SHAP waterfall
        try:
            sv = self.shap_explainer.shap_values(patient_2d)
            patient_sv = sv[1][0] if isinstance(sv, list) else sv[0]
            patient_sv = np.array(patient_sv).flatten()

            ev = self.shap_explainer.expected_value
            base = ev[1] if isinstance(ev, (list, np.ndarray)) and len(ev) > 1 \
                else (ev[0] if isinstance(ev, (list, np.ndarray)) else ev)

            explanation = shap.Explanation(
                values=patient_sv,
                base_values=float(base),
                data=patient_data,
                feature_names=self.feature_names,
            )
            plt.figure(figsize=(12, 8))
            shap.plots.waterfall(explanation, max_display=12, show=False)
            plt.title(f'SHAP Explanation — {patient_id}', fontweight='bold')
            plt.tight_layout()
            plt.savefig(f'{output_dir}/fig_shap_waterfall_{patient_id}.png', dpi=DPI)
            plt.close()

            result['shap_contributions'] = {
                f: round(float(v), 4)
                for f, v in zip(self.feature_names, patient_sv)
            }
        except Exception as e:
            logger.warning(f"SHAP waterfall failed for {patient_id}: {e}")

        # LIME
        try:
            lime_exp = self.lime_explainer.explain_instance(
                patient_data, self.model.predict_proba,
                num_features=10, num_samples=1000,
            )
            fig = lime_exp.as_pyplot_figure()
            fig.set_size_inches(12, 6)
            plt.title(f'LIME Explanation — {patient_id}', fontweight='bold')
            plt.tight_layout()
            plt.savefig(f'{output_dir}/fig_lime_{patient_id}.png', dpi=DPI)
            plt.close()
            result['lime_contributions'] = dict(lime_exp.as_list())
        except Exception as e:
            logger.warning(f"LIME failed for {patient_id}: {e}")

        logger.info(f"{patient_id}: {result['label']} "
                    f"(P={result['prob_resistant']:.3f}, Risk={result['risk']})")
        return result


# =============================================================================
# 4. MODEL EVALUATOR
# =============================================================================

class ModelEvaluator:
    """Publication-quality evaluation plots (300 DPI)."""

    COLOURS = ['#1B5E20', '#C62828', '#1565C0', '#E65100', '#6A1B9A', '#00838F']

    @staticmethod
    def plot_roc_curves(results: Dict, y_test: np.ndarray, output_dir: str):
        """ROC curves for all models."""
        os.makedirs(output_dir, exist_ok=True)
        fig, ax = plt.subplots(figsize=(10, 8))
        for i, (name, m) in enumerate(
            sorted(results.items(),
                   key=lambda x: x[1]['test_auc_roc'], reverse=True)
        ):
            fpr, tpr, _ = roc_curve(y_test, m['y_proba'])
            ax.plot(fpr, tpr,
                    label=f"{name} (AUC={m['test_auc_roc']:.3f})",
                    color=ModelEvaluator.COLOURS[i % 6], linewidth=2)
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.4)
        ax.set_xlabel('False Positive Rate (1 − Specificity)')
        ax.set_ylabel('True Positive Rate (Sensitivity)')
        ax.set_title('ROC Curves — Model Comparison\n'
                     'DR-TB Prediction (SINAN Dataset, n=5,000)',
                     fontweight='bold')
        ax.legend(loc='lower right', fontsize=10)
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
        ax.grid(True, alpha=0.2)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/fig_roc_curves.png', dpi=DPI)
        plt.close()

    @staticmethod
    def plot_pr_curves(results: Dict, y_test: np.ndarray, output_dir: str):
        """Precision-Recall curves for all models."""
        os.makedirs(output_dir, exist_ok=True)
        fig, ax = plt.subplots(figsize=(10, 8))
        for i, (name, m) in enumerate(
            sorted(results.items(),
                   key=lambda x: x[1]['test_auc_roc'], reverse=True)
        ):
            prec, rec, _ = precision_recall_curve(y_test, m['y_proba'])
            ax.plot(rec, prec,
                    label=f"{name} (AP={m['test_avg_precision']:.3f})",
                    color=ModelEvaluator.COLOURS[i % 6], linewidth=2)
        baseline = y_test.sum() / len(y_test)
        ax.axhline(y=baseline, color='k', linestyle='--', alpha=0.4,
                   label=f'Baseline ({baseline:.3f})')
        ax.set_xlabel('Recall (Sensitivity)')
        ax.set_ylabel('Precision (PPV)')
        ax.set_title('Precision-Recall Curves — Model Comparison\n'
                     'DR-TB Prediction (SINAN Dataset, n=5,000)',
                     fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.2)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/fig_pr_curves.png', dpi=DPI)
        plt.close()

    @staticmethod
    def plot_confusion_matrix(
        y_true, y_pred, model_name, output_dir
    ):
        """Annotated confusion matrix."""
        os.makedirs(output_dir, exist_ok=True)
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                    xticklabels=['Drug-Sensitive', 'Drug-Resistant'],
                    yticklabels=['Drug-Sensitive', 'Drug-Resistant'],
                    ax=ax, annot_kws={'size': 18})
        ax.set_ylabel('Actual', fontweight='bold')
        ax.set_xlabel('Predicted', fontweight='bold')
        ax.set_title(f'Confusion Matrix — {model_name}', fontweight='bold')
        plt.tight_layout()
        safe = model_name.replace(' ', '_')
        plt.savefig(f'{output_dir}/fig_cm_{safe}.png', dpi=DPI)
        plt.close()

    @staticmethod
    def plot_model_comparison_bar(results: Dict, output_dir: str):
        """Horizontal bar chart ranking models by AUC-ROC."""
        os.makedirs(output_dir, exist_ok=True)
        sorted_items = sorted(
            results.items(), key=lambda x: x[1]['test_auc_roc']
        )
        names = [n for n, _ in sorted_items]
        aucs = [m['test_auc_roc'] for _, m in sorted_items]

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ['#1B5E20' if a == max(aucs) else '#4CAF50' for a in aucs]
        ax.barh(names, aucs, color=colors, edgecolor='white', height=0.6)
        for i, v in enumerate(aucs):
            ax.text(v + 0.003, i, f'{v:.3f}', va='center',
                    fontsize=10, fontweight='bold')
        ax.set_xlabel('Test AUC-ROC')
        ax.set_title('Model Performance Ranking\n'
                     'DR-TB Prediction (SINAN Dataset, n=5,000)',
                     fontweight='bold')
        ax.set_xlim([min(aucs) - 0.05, max(aucs) + 0.05])
        ax.grid(axis='x', alpha=0.2)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/fig_model_comparison.png', dpi=DPI)
        plt.close()


# =============================================================================
# 5. EDA REPORT
# =============================================================================

def generate_eda_plots(df: pd.DataFrame, target: str, output_dir: str):
    """Generate exploratory data analysis plots."""
    os.makedirs(output_dir, exist_ok=True)

    # Target distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = df[target].value_counts()
    counts.plot(kind='bar', color=['#2E7D32', '#C62828'], ax=ax, edgecolor='white')
    ax.set_title('Target Variable Distribution', fontweight='bold')
    ax.set_ylabel('Count')
    ax.set_xticklabels(['Drug-Sensitive (0)', 'Drug-Resistant (1)'], rotation=0)
    for i, v in enumerate(counts):
        ax.text(i, v + 20, f'{v} ({v/len(df)*100:.1f}%)',
                ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/fig_eda_target.png', dpi=DPI)
    plt.close()

    # Age distribution by DR status
    fig, ax = plt.subplots(figsize=(10, 6))
    df[df[target] == 0]['age'].hist(
        bins=40, alpha=0.6, label='Drug-Sensitive', color='#2E7D32', ax=ax
    )
    df[df[target] == 1]['age'].hist(
        bins=40, alpha=0.6, label='Drug-Resistant', color='#C62828', ax=ax
    )
    ax.set_title('Age Distribution by Drug Resistance Status', fontweight='bold')
    ax.set_xlabel('Age (years)')
    ax.set_ylabel('Count')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'{output_dir}/fig_eda_age.png', dpi=DPI)
    plt.close()

    # Missing data
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if len(missing) > 0:
        fig, ax = plt.subplots(figsize=(10, max(4, len(missing) * 0.5)))
        missing.plot(kind='barh', color='#FF6F00', ax=ax)
        ax.set_title('Missing Values per Feature', fontweight='bold')
        ax.set_xlabel('Count')
        for i, (val, name) in enumerate(zip(missing.values, missing.index)):
            ax.text(val + 10, i, f'{val} ({val/len(df)*100:.1f}%)',
                    va='center', fontsize=9)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/fig_eda_missing.png', dpi=DPI)
        plt.close()

    logger.info(f"EDA plots saved to {output_dir}/")


# =============================================================================
# 6. UNIFIED PIPELINE
# =============================================================================

class ClinicalPredictionPipeline:
    """
    End-to-end pipeline: data → preprocessing → training → evaluation →
    explainability → saved artefacts.

    Reusable for different clinical prediction problems.
    """

    def __init__(
        self,
        target_column: str = 'drug_resistance',
        project_name: str = 'DRTB_Prediction',
        output_dir: str = './outputs',
        test_size: float = 0.2,
        cv_folds: int = 5,
        n_iter: int = 30,
        random_state: int = 42,
    ):
        self.target_column = target_column
        self.project_name = project_name
        self.output_dir = output_dir
        self.test_size = test_size
        self.cv_folds = cv_folds
        self.n_iter = n_iter
        self.random_state = random_state

        self.processor = None
        self.trainer = None
        self.explainer = None

    def run(self, csv_path: str) -> Dict:
        """Execute the complete ML pipeline."""
        logger.info(f"\n{'='*60}")
        logger.info(f"  {self.project_name}")
        logger.info(f"  Dr. Silas Joy Agbesi, MBChB")
        logger.info(f"{'='*60}\n")

        os.makedirs(self.output_dir, exist_ok=True)
        df = pd.read_csv(csv_path)
        logger.info(f"Dataset: {df.shape[0]} patients, {df.shape[1]} columns")

        # EDA
        generate_eda_plots(df, self.target_column, self.output_dir)

        # Preprocessing
        self.processor = ClinicalDataProcessor(
            target_column=self.target_column,
            test_size=self.test_size,
            random_state=self.random_state,
        )
        X_train, X_test, y_train, y_test = self.processor.fit_transform(df)

        # Training
        self.trainer = ModelTrainer(
            cv_folds=self.cv_folds,
            n_iter=self.n_iter,
            random_state=self.random_state,
        )
        comp_table = self.trainer.train_all(X_train, y_train, X_test, y_test)

        # Evaluation plots
        ModelEvaluator.plot_roc_curves(
            self.trainer.results_, y_test, self.output_dir
        )
        ModelEvaluator.plot_pr_curves(
            self.trainer.results_, y_test, self.output_dir
        )
        ModelEvaluator.plot_model_comparison_bar(
            self.trainer.results_, self.output_dir
        )
        for name, m in self.trainer.results_.items():
            ModelEvaluator.plot_confusion_matrix(
                y_test, m['y_pred'], name, self.output_dir
            )

        # Explainability
        best_name = self.trainer.best_model_name_
        best_model = self.trainer.best_model_
        self.explainer = ExplainabilityEngine(
            model=best_model, X_train=X_train,
            feature_names=self.processor.feature_names_,
            model_name=best_name,
        )
        fi = self.explainer.plot_shap_summary(X_test, self.output_dir)

        for i in range(min(3, len(X_test))):
            self.explainer.explain_patient(
                X_test[i], patient_id=f'Patient_{i+1:03d}',
                output_dir=self.output_dir,
            )

        # Save artefacts
        self.processor.save(f'{self.output_dir}/processor.joblib')
        self.trainer.save_best_model(f'{self.output_dir}/best_model.joblib')
        comp_table.to_csv(f'{self.output_dir}/model_comparison.csv', index=False)

        # Metadata
        metadata = {
            'project_name': self.project_name,
            'author': 'Dr. Silas Joy Agbesi, MBChB',
            'institution': 'Akim Oda Government Hospital, Eastern Region, Ghana',
            'email': 'Agbesi.Silas@ghs.gov.gh',
            'run_date': datetime.now().isoformat(),
            'dataset': 'Brazilian SINAN-TB (2001-2020)',
            'n_samples': len(df),
            'n_features': len(self.processor.feature_names_),
            'feature_names': self.processor.feature_names_,
            'n_models_trained': len(self.trainer.results_),
            'best_model': best_name,
            'best_auc': self.trainer.results_[best_name]['test_auc_roc'],
            'best_sensitivity': self.trainer.results_[best_name]['test_sensitivity'],
            'best_specificity': self.trainer.results_[best_name]['test_specificity'],
        }
        with open(f'{self.output_dir}/metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2, default=str)

        # Print table
        print("\n" + "=" * 70)
        print("MODEL COMPARISON TABLE")
        print("=" * 70)
        print(comp_table.to_string(index=False))
        print("=" * 70)
        print(f"\nBest: {best_name} (AUC={metadata['best_auc']})")
        print(f"All outputs: {self.output_dir}/")

        return {
            'comparison_table': comp_table,
            'best_model_name': best_name,
            'best_model': best_model,
            'metadata': metadata,
            'feature_importance': fi,
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
        }
