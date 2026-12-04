# Predicción de Accidente Cerebrovascular (ACV)

Proyecto de Machine Learning — USFQ · Cinthya Angulo

Modelo para identificar pacientes con alta probabilidad de sufrir un ACV a partir de datos clínicos y demográficos (Stroke Prediction Dataset, Kaggle — 5 110 pacientes, ~4.9 % con ACV).

## Contenido
| Archivo | Descripción |
|---|---|
| `Prediccion_ACV.ipynb` | Notebook único con todo el trabajo: limpieza, EDA, correlaciones, desbalance + prueba estadística, CV, 4 modelos con Optuna, métricas, importancia de variables, re-entrenamiento y demo |
| `data/healthcare-dataset-stroke-data.csv` | Dataset original |
| `figs/` | Figuras generadas por el notebook |
| `requirements.txt` | Librerías necesarias |

## Modelos
- **XGBoost**, **CatBoost**, **EBM** (vistos en clase)
- **Self-Paced Ensemble** (modelo nuevo, Liu et al., 2020)
- Optimización de hiperparámetros: **Optuna (TPE)** con 5-fold CV estratificada, objetivo PR-AUC
- Métrica nueva: **Brier score** (calibración)

## Resultados principales (set de prueba)
| Modelo | ROC-AUC | PR-AUC | Recall | Brier |
|---|---|---|---|---|
| XGBoost | 0.832 | 0.240 | 0.842 | 0.043 |
| CatBoost | 0.822 | 0.236 | 0.816 | 0.043 |
| EBM | 0.831 | 0.189 | 0.816 | 0.043 |
| SPE | 0.824 | 0.200 | 0.789 | 0.131 |

Mejor modelo: **XGBoost**. Estrategia de desbalance: entrenar con la distribución original + umbral ajustado (recall ≥ 80 %), elegida con prueba de Friedman + Wilcoxon-Holm.

## Cómo ejecutar
```bash
pip install -r requirements.txt
jupyter notebook Prediccion_ACV.ipynb
```
Tiempo de ejecución completo: ~6 minutos (CPU).
