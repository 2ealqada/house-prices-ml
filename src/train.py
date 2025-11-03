import os
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_val_score
from sklearn.experimental import enable_hist_gradient_boosting  # nur für alte sklearn-Versionen nötig
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.compose import TransformedTargetRegressor
from preprozess import preprocessor

# ============================================================
# Pfade & Daten laden
# ============================================================
BASE_DIR = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

train = pd.read_csv(DATA_DIR / "train.csv")
test  = pd.read_csv(DATA_DIR / "test.csv")

print("Train shape:", train.shape)
print("Test shape :", test.shape)
print("_" * 60)

# ============================================================
# Feature/Target-Trennung
# ============================================================
target_col = "SalePrice"
assert target_col in train.columns, f"Zielspalte {target_col} nicht in train!"

X = train.drop(columns=[target_col]).copy()
y = train[target_col].astype(float).copy()

print("X shape:", X.shape)
print("y shape:", y.shape)

#  'Id' nicht als Feature
if "Id" in X.columns:
    X = X.drop(columns=["Id"])
if "Id" in test.columns:
    test = test.drop(columns=["Id"])

# ============================================================
# Split
# ============================================================
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.20, random_state=42, shuffle=True
)
print("\n== Split ==")
print("X_train:", X_train.shape, " | y_train:", y_train.shape)
print("X_val  :", X_val.shape, " | y_val  :", y_val.shape)

# ============================================================
# Preprocessing laden 
# ============================================================



#  fit NUR auf Trainingsdaten, transform auf Val/Test (kein Leakage)
X_train_proc = preprocessor.fit_transform(X_train)
X_val_proc   = preprocessor.transform(X_val)
test_proc    = preprocessor.transform(test)

print("\nShapes nach Preprocessing:")
print("X_train_proc:", X_train_proc.shape)
print("X_val_proc  :", X_val_proc.shape)
print("test_proc   :", test_proc.shape)

# ============================================================
# Basismodell: RandomForest
# ============================================================
# Auf das Wesentliche reduziert; reproducible + schneller
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train_proc, y_train)

# ============================================================
# Validierung
# ============================================================
y_pred = model.predict(X_val_proc)
mse  = mean_squared_error(y_val, y_pred)
rmse = np.sqrt(mse)
r2   = r2_score(y_val, y_pred)

print("\n== Validierungsergebnisse (Baseline RF) ==")
print(f"RMSE: {rmse:.2f}")
print(f"R^2 : {r2:.4f}")

# ============================================================
# Feature-Wichtigkeit (robust, auch wenn get_feature_names_out nicht verfügbar)
# ============================================================
try:
    feature_names = preprocessor.get_feature_names_out()
except Exception:
   
    feature_names = [f"f{i}" for i in range(X_train_proc.shape[1])]

feat_importances = pd.Series(model.feature_importances_, index=feature_names)\
                    .sort_values(ascending=False)

print("\n== Feature-Wichtigkeit (Top 10) ==")
print(feat_importances.head(10))

ax = feat_importances.head(10).plot(kind="bar")
ax.set_title("Top 10 Feature-Wichtigkeit")
plt.tight_layout()
plt.show()

# ============================================================
# Submission (auf Testdaten)
# ============================================================
test_preds = model.predict(test_proc)
submission = pd.DataFrame({
    "Id": pd.read_csv(DATA_DIR / "test.csv")["Id"],  # Original-Id aus der Datei
    "SalePrice": test_preds
})
submission_path = DATA_DIR / "submission.csv"
submission.to_csv(submission_path, index=False)
print(f"\nSubmission gespeichert in: {submission_path}")
print(submission.head())
print(submission.tail())
print(submission.shape)

# ============================================================
# Hyperparameter-Tuning (kleines Grid) – optional, nach Baseline
# ============================================================
# FIX: 'auto' ist in neueren sklearn-Versionen deprecated.
#      Nimm None (alle Features), "sqrt" oder z.B. 0.5 als Anteil.
param_grid = {
    "n_estimators": [200, 400],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "max_features": [None, "sqrt", 0.5],
}

grid_search = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42, n_jobs=-1),
    param_grid=param_grid,
    scoring="neg_root_mean_squared_error",   # RMSE direkt (falls nicht verfügbar: nimm neg_mean_squared_error)
    cv=3,
    n_jobs=-1,
    verbose=1,
    return_train_score=False,
)

grid_search.fit(X_train_proc, y_train)
print("\n== GridSearch Ergebnisse ==")
print("Best Params:", grid_search.best_params_)
print("Best CV RMSE:", -grid_search.best_score_)

# Val-Performance des besten Modells prüfen
best_model = grid_search.best_estimator_
y_pred_best = best_model.predict(X_val_proc)
rmse_best = np.sqrt(mean_squared_error(y_val, y_pred_best))
r2_best   = r2_score(y_val, y_pred_best)
print("Val RMSE (best):", f"{rmse_best:.2f}")
print("Val R^2  (best):", f"{r2_best:.4f}")

# Bestes Modell speichern (separat)
best_model_path = MODEL_DIR / "random_forest_model_best.joblib"
joblib.dump(best_model, best_model_path)
print(f"\nBestes Modell gespeichert in: {best_model_path}")

# ------------------------------
# 0) Konfiguration
# ------------------------------
USE_LOG_TARGET = True  

# Einheitliches CV für alle Modelle (fairer Vergleich)
cv = KFold(n_splits=5, shuffle=True, random_state=42)
scoring = "neg_root_mean_squared_error"  # RMSE; cross_val_score gibt negative Werte → wir negieren gleich

# Hilfsfunktion: CV auswerten (gibt Mittelwert/Std der RMSE zurück)
def rmse_cv(estimator, X, y, cv, scoring):
    scores = cross_val_score(estimator, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    # scores sind NEGATIVE RMSE → zurück in positive RMSE
    scores_pos = -scores
    return scores_pos.mean(), scores_pos.std()

results = []  # wir sammeln hier Zeilen für die Vergleichstabelle

# ------------------------------
# 1) RandomForest-Pipeline
# ------------------------------
# WICHTIG: Wir bauen eine Pipeline: (preprocessor → model)
# Vorteil: identische Vorbereitung in CV und späterem Fit, kein Data Leakage.
rf_pipe = Pipeline([
    ("pre", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=300,    # etwas höher als Baseline für stabilere Schätzung
        random_state=42,
        n_jobs=-1
    ))
])

# Optional: Log-Target via TransformedTargetRegressor
rf_est = TransformedTargetRegressor(
    regressor=rf_pipe,
    func=np.log1p,
    inverse_func=np.expm1
) if USE_LOG_TARGET else rf_pipe

# 1a) CV-Ergebnis (nur auf dem Trainingssplit X_train / y_train)
rf_cv_mean, rf_cv_std = rmse_cv(rf_est, X_train, y_train, cv=cv, scoring=scoring)

# 1b) Externer Validierungscheck (fit auf GANZEM X_train, predict auf X_val)
rf_est.fit(X_train, y_train)
rf_pred_val = rf_est.predict(X_val)
rf_mse_val = mean_squared_error(y_val, rf_pred_val)
rf_rmse_val = np.sqrt(rf_mse_val)
rf_r2_val = r2_score(y_val, rf_pred_val)

results.append({
    "Modell": f"RandomForest ({'log' if USE_LOG_TARGET else 'linear'})",
    "CV_RMSE_mean": rf_cv_mean,
    "CV_RMSE_std": rf_cv_std,
    "Val_RMSE": rf_rmse_val,
    "Val_R2": rf_r2_val
})

print("\n[RF] 5-Fold CV RMSE: {:.2f} ± {:.2f}".format(rf_cv_mean, rf_cv_std))
print("[RF] Val-RMSE: {:.2f} | Val-R²: {:.4f}".format(rf_rmse_val, rf_r2_val))

# ------------------------------
# 2) HistGradientBoosting-Pipeline (Boosting-Variante)
# ------------------------------
# Warum HGB? Auf Tabellendaten oft sehr stark & schnell.
hgb_pipe = Pipeline([
    ("pre", preprocessor),
    ("model", HistGradientBoostingRegressor(
        learning_rate=0.05,     # konservativ + stabil
        max_depth=None,         # Tiefe unbeschränkt → Modell wählt Leaf-Stop
        max_iter=600,           # ausreichend Bäume
        min_samples_leaf=5,     # leichte Regularisierung
        l2_regularization=0.1,  # leichte Regularisierung
        random_state=42
    ))
])

hgb_est = TransformedTargetRegressor(
    regressor=hgb_pipe,
    func=np.log1p,
    inverse_func=np.expm1
) if USE_LOG_TARGET else hgb_pipe

# 2a) CV-Ergebnis
hgb_cv_mean, hgb_cv_std = rmse_cv(hgb_est, X_train, y_train, cv=cv, scoring=scoring)

# 2b) Externer Validierungscheck
hgb_est.fit(X_train, y_train)
hgb_pred_val = hgb_est.predict(X_val)
hgb_mse_val = mean_squared_error(y_val, hgb_pred_val)
hgb_rmse_val = np.sqrt(hgb_mse_val)
hgb_r2_val = r2_score(y_val, hgb_pred_val)

results.append({
    "Modell": f"HGB ({'log' if USE_LOG_TARGET else 'linear'})",
    "CV_RMSE_mean": hgb_cv_mean,
    "CV_RMSE_std": hgb_cv_std,
    "Val_RMSE": hgb_rmse_val,
    "Val_R2": hgb_r2_val
})

print("\n[HGB] 5-Fold CV RMSE: {:.2f} ± {:.2f}".format(hgb_cv_mean, hgb_cv_std))
print("[HGB] Val-RMSE: {:.2f} | Val-R²: {:.4f}".format(hgb_rmse_val, hgb_r2_val))

# ------------------------------
# 3) Vergleich & Auswahl des besten Modells
# ------------------------------
# Wir wählen nach kleinstem Val-RMSE. (Bei Gleichstand: das einfachere/schnellere Modell.)
if hgb_rmse_val < rf_rmse_val:
    best_name = "HGB"
    best_est  = hgb_est
    best_rmse = hgb_rmse_val
    best_r2   = hgb_r2_val
else:
    best_name = "RandomForest"
    best_est  = rf_est
    best_rmse = rf_rmse_val
    best_r2   = rf_r2_val

print("\n== Finale Auswahl ==")
print(f"Bestes Modell: {best_name} ({'log-target' if USE_LOG_TARGET else 'linear-target'})")
print(f"Val-RMSE: {best_rmse:.2f} | Val-R²: {best_r2:.4f}")

# ------------------------------
# 4) Finale Pipeline speichern + neue Submission erzeugen
# ------------------------------
# WICHTIG: Wir speichern die *gesamte* Pipeline (Preprocessor + Modell + ggf. Log-Target)
final_model_path = MODEL_DIR / f"final_pipeline_{best_name}_{'log' if USE_LOG_TARGET else 'lin'}.joblib"
joblib.dump(best_est, final_model_path)
print(f"\nFinale Pipeline gespeichert in: {final_model_path}")

# Submission mit dem besten Modell neu erzeugen (Konsistenz!)
best_est.fit(X, y)                   # fit auf *allen* Trainingsdaten
test_pred_final = best_est.predict(test)  # Pipeline kapselt Preprocessing + inverse log, falls aktiv
final_submission = pd.DataFrame({
    "Id": pd.read_csv(DATA_DIR / "test.csv")["Id"],
    "SalePrice": test_pred_final
})
final_submission_path = DATA_DIR / f"submission_final_{best_name}_{'log' if USE_LOG_TARGET else 'lin'}.csv"
final_submission.to_csv(final_submission_path, index=False)
print(f"Finale Submission gespeichert in: {final_submission_path}")

# ------------------------------
# 5) Kleine Vergleichstabelle drucken
# ------------------------------
print("\n== Vergleich (CV & Validation) ==")
for row in results:
    print("{:<24s}  CV-RMSE: {:>8.2f} ± {:<6.2f} | Val-RMSE: {:>8.2f} | Val-R²: {:.4f}".format(
        row["Modell"], row["CV_RMSE_mean"], row["CV_RMSE_std"], row["Val_RMSE"], row["Val_R2"]
    ))