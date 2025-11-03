import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import  OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from sklearn.model_selection import GridSearchCV

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
DATA_DIR = BASE_DIR / "data"

train = pd.read_csv(DATA_DIR / "train.csv")
test  = pd.read_csv(DATA_DIR / "test.csv")


print("Train shape:",train.shape)
print("Test shape:",test.shape)
print("spalten(erste 15):",list(train.columns[15:]))

print("_"*60)

#übersicht der Daten
print(train.info())
print(test.info())


def top_missing(df,n):
   missing = df.isnull().sum().sort_values(ascending=False)
   return missing[missing > 0].head(n)

print("\n== Fehlende Werte (train) Top 20 ==")
print(top_missing(train,20))
print("\n== Fehlende Werte (test) Top 20 ==")
print(top_missing(test,20))


#Datenvisualisierung
sns.histplot(train["SalePrice"], kde=True)
plt.title("SalePrice – Verteilung")
plt.tight_layout()
plt.show()


# Top-Korrelationen mit SalePrice (nur numerisch)
num_corr = train.corr(numeric_only= True)["SalePrice"].sort_values(ascending = False)
print("\n== Top-Korrelationen mit SalePrice (Top 15) ==")
print(num_corr.head(15))

# Pairplot: nur 6 Spalten (SalePrice + Top 5 numerische Features)
top_feat = list(num_corr.index[1:6])
pair_cols = ["SalePrice"]+top_feat
sns.pairplot(train[pair_cols],diag_kind= "hist")
plt.suptitle("pairplot:saleprice +top 5 feartures",y = 1.02)
plt.show()
#_______________________________________________________________
# Heatmap: SalePrice & Top 10 .mathematische --> r(X, Y) = Cov(X, Y) / (σ_X * σ_Y)
heat_cols = ["SalePrice"] + num_corr.index[1:11].tolist()
plt.figure(figsize=(10, 8))
sns.heatmap(train[heat_cols].corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Heatmap – SalePrice & Top-Korrelationsmerkmale")
plt.tight_layout()
plt.show()

#  Spaltenlisten für Preprocessing .mathmatisch ----> X = [x_ij] (n × m). y = [y_i] (n × 1)

# Ziel rausnehmen
y = train["SalePrice"].copy()
X = train.drop(columns=["SalePrice"])

# Numerisch vs. Kategorial erkennen.Mathematisch:    X_num = { X_i ∈ ℝ }..... X_cat = { X_j ∈ Kategorien oder Strings }


numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()

# 'Id' nicht als Feature verwenden (wenn vorhanden)/ enthält unwichtig info
for drop_col in ["Id"]:
    if drop_col in numeric_cols:
        numeric_cols.remove(drop_col)
    if drop_col in categorical_cols:
        categorical_cols.remove(drop_col)

print("\nAnzahl numerischer Features:", len(numeric_cols))
print("Anzahl kategorialer Features:", len(categorical_cols))

#  Preprocessing-Pipeline ---->Der SimpleImputer ersetzt fehlende numerische Werte (NaN) durch den Median der jeweiligen Spalte:
#mathmatisch --->x'ij = { x_ij, wenn vorhanden | Median(X_i), wenn NaN }
# Numerisch: Median-Imputer (Scaler ist für RandomForest nicht nötig)Weil Random Forest keine Distanz-basierten Berechnungen nutzt
num_pipe = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
])

# Kategorial: Most-Frequent + One-Hot
#Beispiel:
#Material = [Brick, Wood, Stone]
#→ Material_Brick, Material_Wood, Material_Stone
#→ [1, 0, 0], [0, 1, 0], [0, 0, 1]
#Mathematisch: OHE(x) = 1, wenn Kategorie aktiv, sonst 0.

cat_pipe = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])
#Der ColumnTransformer kombiniert beide Pipelines (numerisch & kategorial) parallel.
#Mathematisch: X_processed = [ Impute(X_num) | OneHot(X_cat) ]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_pipe, numeric_cols),
        ("cat", cat_pipe, categorical_cols),
    ],
    remainder="drop"
)

# Train/Valid Split + Transformieren (nur als Check) --->80% #Train,20% valid (test)
#das ist einer der entscheidendsten Schritte, um zu verstehen, wie Machine Learning sauber trainiert wird, ohne das Modell zu täuschen.
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train_proc = preprocessor.fit_transform(X_train)
X_valid_proc = preprocessor.transform(X_valid)
X_test_proc  = preprocessor.transform(test)   # für späteres Submission-Skript

print("\nShapes nach Preprocessing:")
print("X_train_proc:", X_train_proc.shape)
print("X_valid_proc:", X_valid_proc.shape)
print("X_test_proc :", X_test_proc.shape)







