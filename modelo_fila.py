# ============================================================
#  Modelo Random Forest / Regresion Lineal — Predicción de Tiempo de Fila
# ============================================================

import pandas as pd
import numpy as np
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# ── 1. CARGA DE DATOS ────────────────────────────────────────
print("=" * 55)
print("  PASO 1 — Carga de datos")
print("=" * 55)

df = pd.read_csv('ped_garita1_dataset_completo_2025.csv', parse_dates=['fecha'])
print(f"  Filas totales   : {len(df):,}")
print(f"  Rango de fechas : {df.fecha.min().date()} → {df.fecha.max().date()}")
print(f"  Features        : {list(df.columns)}")
print(f"  Target (min)    : media={df.tiempo_espera.mean():.1f}  "
      f"min={df.tiempo_espera.min()}  max={df.tiempo_espera.max()}")


# ── 2. FEATURE ENGINEERING ───────────────────────────────────
print("\n" + "=" * 55)
print("  PASO 2 — Feature engineering")
print("=" * 55)

# Convertir hora y dia_num a string para que OneHotEncoder los trate
# como categorías, no como números ordinales
df['hora_cat']    = df['hora'].astype(str)
df['dia_cat']     = df['dia_num'].astype(str)

# Features de entrada
CAT_FEATURES = ['hora_cat', 'dia_cat']   # se codifican con OHE
NUM_FEATURES = ['mes', 'es_finde']       # se pasan directo

FEATURES = CAT_FEATURES + NUM_FEATURES
TARGET   = 'tiempo_espera'

X = df[FEATURES]
y = df[TARGET]

print(f"  Categorías hora  : {sorted(df.hora_cat.unique().tolist(), key=int)}")
print(f"  Categorías día   : {sorted(df.dia_cat.unique().tolist(), key=int)}")
print(f"  Features totales tras OHE: ~{16 + 7 + 2} columnas")


# ── 3. SPLIT TEMPORAL ────────────────────────────────────────
print("\n" + "=" * 55)
print("  PASO 3 — Split temporal (NO aleatorio)")
print("=" * 55)

MESES_TRAIN = list(range(1, 11))   # Enero–Octubre
MESES_VAL   = [11, 12]             # Noviembre–Diciembre

mask_train = df['mes'].isin(MESES_TRAIN)
mask_val   = df['mes'].isin(MESES_VAL)

X_train, y_train = X[mask_train], y[mask_train]
X_val,   y_val   = X[mask_val],   y[mask_val]

print(f"  Train : {len(X_train):,} filas  (meses 1–10)")
print(f"  Val   : {len(X_val):,}   filas  (meses 11–12)")
print(f"  Split : {len(X_train)/len(X)*100:.0f}% / {len(X_val)/len(X)*100:.0f}%")


# ── 4. PREPROCESADOR ──────────
preprocessor = ColumnTransformer(
    transformers=[
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT_FEATURES),
        ('num', 'passthrough', NUM_FEATURES),
    ]
)


# ── REGRESIÓN LINEAL ───────────────────────────
print("\n" + "=" * 55)
print("  Baseline: Regresión Lineal")
print("=" * 55)

pipe_lr = Pipeline([
    ('prep', preprocessor),
    ('model', LinearRegression())
])
pipe_lr.fit(X_train, y_train)
pred_lr = pipe_lr.predict(X_val)

rmse_lr = np.sqrt(mean_squared_error(y_val, pred_lr))
mae_lr  = mean_absolute_error(y_val, pred_lr)
r2_lr   = r2_score(y_val, pred_lr)

print(f"  RMSE : {rmse_lr:.2f} min")
print(f"  MAE  : {mae_lr:.2f} min")
print(f"  R²   : {r2_lr:.4f}")


# ── RANDOM FOREST ─────────────────────────────────────────
print("\n" + "=" * 55)
print(" Random Forest")
print("=" * 55)

pipe_rf = Pipeline([
    ('prep', preprocessor),
    ('model', RandomForestRegressor(
        n_estimators   = 300,    # número de árboles
        max_depth      = 12,     # profundidad máxima por árbol
        min_samples_leaf = 3,    # evita sobreajuste en hojas pequeñas
        max_features   = 'sqrt', # features aleatorias por split
        random_state   = 42,
        n_jobs         = -1      # usa todos los cores
    ))
])
pipe_rf.fit(X_train, y_train)
pred_rf = pipe_rf.predict(X_val)

rmse_rf = np.sqrt(mean_squared_error(y_val, pred_rf))
mae_rf  = mean_absolute_error(y_val, pred_rf)
r2_rf   = r2_score(y_val, pred_rf)

print(f"  RMSE : {rmse_rf:.2f} min")
print(f"  MAE  : {mae_rf:.2f} min")
print(f"  R²   : {r2_rf:.4f}")

mejora_rmse = (rmse_lr - rmse_rf) / rmse_lr * 100
print(f"\n  Mejora RF vs baseline:")
print(f"    RMSE: -{mejora_rmse:.1f}%")


# ── RESUMEN FINAL ─────────────────────────────────────────
print("\n" + "=" * 55)
print("  RESUMEN FINAL")
print("=" * 55)
print(f"  {'Modelo':<20} {'RMSE':>8} {'MAE':>8} {'R²':>8}")
print(f"  {'-'*44}")
print(f"  {'Lineal (baseline)':<20} {rmse_lr:>7.1f}  {mae_lr:>7.1f}  {r2_lr:>7.4f}")
print(f"  {'Random Forest':<20} {rmse_rf:>7.1f}  {mae_rf:>7.1f}  {r2_rf:>7.4f}")


# ──  PREDICCIÓN ─────────────────────────────────
print("\n" + "=" * 55)
print("  PASO 7 — Función de predicción")
print("=" * 55)

def predecir_tiempo(mes: int, dia_num: int, hora: int) -> float:
    """
    Predice el tiempo de espera en minutos.

    Parámetros
    ----------
    mes     : 1–12
    dia_num : 1=Domingo, 2=Lunes, ..., 7=Sábado
    hora    : 6–21 (horas activas)

    Retorna
    -------
    float : minutos estimados de espera
    """
    es_finde = 1 if dia_num in [1, 7] else 0
    X_pred = pd.DataFrame([{
        'hora_cat' : str(hora),
        'dia_cat'  : str(dia_num),
        'mes'      : mes,
        'es_finde' : es_finde
    }])
    return round(pipe_lr.predict(X_pred)[0], 1)



# Guardar artefacto para inferencia
os.makedirs("artifacts", exist_ok=True)
joblib.dump(pipe_rf, r"artifacts\modelo_fila_PedestrianWest_rf.joblib")
