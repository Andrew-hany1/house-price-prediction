import os
import sys

import numpy as np                  
import pandas as pd                 
import matplotlib
matplotlib.use("Agg")               
import matplotlib.pyplot as plt
import seaborn as sns               

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RANDOM_STATE = 42                    
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIS_DIR = os.path.join(BASE_DIR, "visualizations")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DATASET_CANDIDATES = [
    os.path.join(BASE_DIR, "Housing.csv"),
    os.path.join(BASE_DIR, "dataset", "Housing.csv"),
]

TARGET = "Price"
FEATURES = [
    "Avg. Area Income",
    "Avg. Area House Age",
    "Avg. Area Number of Rooms",
    "Avg. Area Number of Bedrooms",
    "Area Population",
]

os.makedirs(VIS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")
COLORS = {"Linear Regression": "#4C72B0", "Random Forest": "#55A868"}


def save_fig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, name), dpi=150)
    plt.close()
    print(f"   [saved] visualizations/{name}")



def load_data():
    for path in DATASET_CANDIDATES:
        if os.path.exists(path):
            print(f"[1] Loading dataset from: {path}")
            df = pd.read_csv(path)
            missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
            if missing:
                print("ERROR: أعمدة ناقصة في الملف:", missing)
                print("الأعمدة الموجودة:", list(df.columns))
                sys.exit(1)
            return df
    print("ERROR: مش لاقي Housing.csv جنب main.py")
    sys.exit(1)



def explore(df):
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print("\n[2] Data Exploration")
    print("Shape (rows, columns):", df.shape)
    print("\nFirst 5 rows:\n", df.drop(columns=["Address"], errors="ignore").head())
    print("\nStatistics:\n", df.describe().round(2))
    print("\nMissing values per column:\n", df.isnull().sum())
    print("\nDuplicated rows:", df.duplicated().sum())



def clean(df):
    print("\n[3] Data Cleaning")
    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed duplicates: {before - len(df)}")

    for col in FEATURES + [TARGET]:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    print("Missing values left in used columns:",
          int(df[FEATURES + [TARGET]].isnull().sum().sum()))
    return df.reset_index(drop=True)



def eda_plots(df):
    print("\n[4] EDA & Visualizations")

    # 1) Distribution of House Prices
    plt.figure(figsize=(8, 5))
    sns.histplot(df[TARGET], bins=30, kde=True, color="#4C72B0")
    plt.axvline(df[TARGET].mean(), color="red", linestyle="--",
                label=f"Mean = {df[TARGET].mean():,.0f}")
    plt.axvline(df[TARGET].median(), color="green", linestyle="--",
                label=f"Median = {df[TARGET].median():,.0f}")
    plt.title("Distribution of House Prices")
    plt.xlabel("Price")
    plt.ylabel("Number of Houses")
    plt.legend()
    save_fig("01_price_distribution.png")

    # 2) Correlation Heatmap
    plt.figure(figsize=(9, 7))
    corr = df[FEATURES + [TARGET]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
    plt.title("Correlation Heatmap")
    plt.xticks(rotation=30, ha="right")
    save_fig("02_correlation_heatmap.png")

    # 3) Income vs Price
    plt.figure(figsize=(8, 5))
    sns.regplot(x="Avg. Area Income", y=TARGET, data=df,
                scatter_kws={"alpha": 0.3}, line_kws={"color": "red"})
    plt.title("Average Area Income vs House Price")
    plt.xlabel("Avg. Area Income")
    plt.ylabel("Price")
    save_fig("03_income_vs_price.png")

    # 4) House Age vs Price
    plt.figure(figsize=(8, 5))
    sns.regplot(x="Avg. Area House Age", y=TARGET, data=df,
                scatter_kws={"alpha": 0.3}, line_kws={"color": "red"})
    plt.title("Average House Age vs House Price")
    plt.xlabel("Avg. Area House Age (years)")
    plt.ylabel("Price")
    save_fig("04_house_age_vs_price.png")

    # 5) Rooms vs Price
    plt.figure(figsize=(8, 5))
    sns.regplot(x="Avg. Area Number of Rooms", y=TARGET, data=df,
                scatter_kws={"alpha": 0.3}, line_kws={"color": "red"})
    plt.title("Average Number of Rooms vs House Price")
    plt.xlabel("Avg. Area Number of Rooms")
    plt.ylabel("Price")
    save_fig("05_rooms_vs_price.png")



def prepare(df):
    print("\n[5] Preparing Features and Target")
    X = df[FEATURES]
    y = df[TARGET]
    print("Features:", FEATURES)
    print("Target:", TARGET)
    return X, y



def evaluate(name, y_true, y_pred):
    return {
        "Model": name,
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


def train_and_compare(X, y):
    print("\n[6] Train/Test Split (80% / 20%)")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)
    print("Train size:", X_train.shape, "| Test size:", X_test.shape)

    # Scaling لـ Linear Regression. الـ fit على التدريب بس (تجنب Data Leakage)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    print("\n[7] Training models")
    lr = LinearRegression().fit(X_train_s, y_train)
    rf = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE,
                               n_jobs=-1).fit(X_train, y_train)

    pred_lr = lr.predict(X_test_s)
    pred_rf = rf.predict(X_test)

    results = pd.DataFrame([
        evaluate("Linear Regression", y_test, pred_lr),
        evaluate("Random Forest", y_test, pred_rf),
    ])
    # Train R2: لو أكبر بكتير من Test R2 يبقى فيه Overfitting
    results["Train R2"] = [r2_score(y_train, lr.predict(X_train_s)),
                           r2_score(y_train, rf.predict(X_train))]

    print("\n[8] Evaluation on TEST set")
    print(results.round(4).to_string(index=False))
    results.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"), index=False)

    best = results.sort_values("RMSE").iloc[0]["Model"]
    print(f"\nBest model by RMSE: {best}")

    print("\nLinear Regression coefficients (on scaled features):")
    for f, c in zip(X.columns, lr.coef_):
        print(f"   {f:32s} {c:>12,.0f}")

    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nRandom Forest feature importance:\n", imp.round(4).to_string())

    return {"lr": lr, "rf": rf, "scaler": scaler, "columns": list(X.columns),
            "y_test": y_test, "pred_lr": pred_lr, "pred_rf": pred_rf,
            "results": results, "importance": imp, "best": best}



def result_plots(r):
    print("\n[9] Result Visualizations")
    y_test = r["y_test"]
    preds = {"Linear Regression": r["pred_lr"], "Random Forest": r["pred_rf"]}

    # 6) Actual vs Predicted
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    lo, hi = y_test.min(), y_test.max()
    for ax, (name, p) in zip(axes, preds.items()):
        ax.scatter(y_test, p, alpha=0.4, color=COLORS[name])
        ax.plot([lo, hi], [lo, hi], "r--", label="Perfect prediction")
        ax.set_title(f"Actual vs Predicted - {name}")
        ax.set_xlabel("Actual Price")
        ax.set_ylabel("Predicted Price")
        ax.legend()
    save_fig("06_actual_vs_predicted.png")

    # 7) Residuals
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
    for ax, (name, p) in zip(axes, preds.items()):
        sns.histplot(y_test - p, bins=30, kde=True, ax=ax, color=COLORS[name])
        ax.axvline(0, color="red", linestyle="--")
        ax.set_title(f"Residuals Distribution - {name}")
        ax.set_xlabel("Residual (Actual - Predicted)")
        ax.set_ylabel("Count")
    save_fig("07_residuals_distribution.png")

    # 8) Model comparison
    res = r["results"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, metric in zip(axes, ["MAE", "RMSE", "R2"]):
        bars = ax.bar(res["Model"], res[metric],
                      color=[COLORS[m] for m in res["Model"]])
        ax.set_title(metric + (" (higher is better)" if metric == "R2" else " (lower is better)"))
        ax.set_ylabel(metric)
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v,
                    f"{v:.3f}" if metric == "R2" else f"{v:,.0f}",
                    ha="center", va="bottom")
        ax.tick_params(axis="x", rotation=10)
    plt.suptitle("Model Performance Comparison")
    save_fig("08_model_comparison.png")

    # 9) Feature importance
    plt.figure(figsize=(9, 5))
    imp = r["importance"].sort_values()
    plt.barh(imp.index, imp.values, color="#55A868")
    plt.title("Random Forest - Feature Importance")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    save_fig("09_feature_importance.png")



def ask_number(prompt, min_value=0.0):
    while True:
        try:
            v = float(input(prompt))
            if v < min_value:
                print(f"   The value must be >= {min_value}")
                continue
            return v
        except ValueError:
            print("Enter a valid number.")


def predict_new_house(r):
    print("\n[10] Predict a new house price")
    if input("Do you want to predict the price of a new house? (y/n): ").strip().lower() != "y":
        return

    values = [
        ask_number("Avg. Area Income (Example 70000): ", 0),
        ask_number("Avg. Area House Age (Example 6): ", 0),
        ask_number("Avg. Area Number of Rooms (Example 7): ", 1),
        ask_number("Avg. Area Number of Bedrooms (Example 4): ", 1),
        ask_number("Area Population (Example 36000): ", 1),
    ]
    row = pd.DataFrame([values], columns=r["columns"])

    if r["best"] == "Random Forest":
        price = r["rf"].predict(row)[0]
    else:
        price = r["lr"].predict(r["scaler"].transform(row))[0]
    print(f"\nPredicted price ({r['best']}): {price:,.0f}")
    print("Warning: This is a prediction, and it may have an error similar to the MAE.")


def main():
    df = load_data()
    explore(df)
    df = clean(df)
    eda_plots(df)
    X, y = prepare(df)
    r = train_and_compare(X, y)
    result_plots(r)
    predict_new_house(r)
    print("\nDone. The plots are in visualizations/ and the results are in results/")


if __name__ == "__main__":
    main()