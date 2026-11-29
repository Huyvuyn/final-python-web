import os
import json
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

def load_csv(filename, header="infer"):
    p1 = os.path.join(DATA_DIR, filename)
    p2 = os.path.join(DATA_DIR, filename + ".csv")
    return pd.read_csv(p1 if os.path.exists(p1) else p2, header=header)

raw_stock = load_csv("abc-8.csv", header=None)
prev_close = np.concatenate([[10000.0], raw_stock.iloc[:-1, -1].values])
stock_df = pd.DataFrame({
    "day": np.arange(1, len(raw_stock) + 1),
    "ref": prev_close,
    "open": raw_stock.iloc[:, 0].values,
    "high": raw_stock.max(axis=1).values,
    "low": raw_stock.min(axis=1).values,
    "close": raw_stock.iloc[:, -1].values,
})
stock_df["change"] = stock_df["close"] - stock_df["ref"]
stock_df["pct"] = (stock_df["change"] / stock_df["ref"]) * 100.0
stock_df["ceiling"] = np.isclose(stock_df["high"], stock_df["ref"] * 1.10, rtol=1e-4)
stock_df["floor"] = np.isclose(stock_df["low"], stock_df["ref"] * 0.90, rtol=1e-4)
intraday_matrix = np.round(raw_stock.values, 2).tolist()

health_df = load_csv("health.csv")
corr_health = health_df[["age", "bmi", "chol"]].corr().round(4)

model_age = LinearRegression().fit(health_df[["age"]], health_df["chol"])
model_bmi = LinearRegression().fit(health_df[["bmi"]], health_df["chol"])
model_both = LinearRegression().fit(health_df[["age", "bmi"]], health_df["chol"])

health_3d_data = json.dumps({
    "age": health_df["age"].tolist(),
    "bmi": health_df["bmi"].tolist(),
    "chol": health_df["chol"].tolist(),
    "coef_age": float(model_both.coef_[0]),
    "coef_bmi": float(model_both.coef_[1]),
    "intercept": float(model_both.intercept_),
})

def model_row(name, eq, model, X, y):
    pred = model.predict(X)
    mse = mean_squared_error(y, pred)
    return {
        "name": name,
        "equation": eq,
        "r2": f"{r2_score(y, pred):.4f}",
        "mse": f"{mse:.4f}",
        "rmse": f"{np.sqrt(mse):.4f}",
        "mae": f"{mean_absolute_error(y, pred):.4f}",
    }

health_models_summary = [
    model_row("TH1: chol = f(age)", f"chol = {model_age.coef_[0]:.4f} * age + ({model_age.intercept_:.4f})", model_age, health_df[["age"]], health_df["chol"]),
    model_row("TH2: chol = f(bmi)", f"chol = {model_bmi.coef_[0]:.4f} * bmi + ({model_bmi.intercept_:.4f})", model_bmi, health_df[["bmi"]], health_df["chol"]),
    model_row("TH3: chol = f(age, bmi)", f"chol = {model_both.coef_[0]:.4f} * age + {model_both.coef_[1]:.4f} * bmi + ({model_both.intercept_:.4f})", model_both, health_df[["age", "bmi"]], health_df["chol"]),
]

def classify_bmi(bmi_val):
    if bmi_val < 18.5:
        return "Underweight (Thiếu cân)", "Low (Thấp)", "info"
    elif bmi_val < 25.0:
        return "Normal (Bình thường)", "Average (Trung bình)", "success"
    elif bmi_val < 30.0:
        return "Overweight (Thừa cân)", "Mildly increased (Tăng nhẹ)", "warning"
    elif bmi_val < 35.0:
        return "Obese class I (Béo phì độ I)", "Moderate (Trung bình)", "warning"
    elif bmi_val < 40.0:
        return "Obese class II (Béo phì độ II)", "Severe (Nghiêm trọng)", "danger"
    return "Obese class III (Béo phì độ III)", "Very Severe (Rất nghiêm trọng)", "danger"

gdp_df = load_csv("vietnam_gdp_growth_1985_2024.csv")
inf_df = load_csv("vietnam_inflation_1996_2024.csv")
vn_df = pd.merge(gdp_df, inf_df, on="Nam", how="inner")

def assign_period(y):
    if y <= 2003:
        return "1996–2003"
    elif y <= 2011:
        return "2004–2011"
    elif y <= 2019:
        return "2012–2019"
    return "2020–2024"

vn_df["Giai_doan"] = vn_df["Nam"].apply(assign_period)
vn_period_rows = []
for gd, grp in vn_df.groupby("Giai_doan", sort=False):
    vn_period_rows.append({
        "period": gd,
        "years": int(len(grp)),
        "gdp_mean": f"{grp['Tang_truong_%'].mean():.2f}",
        "gdp_sd": f"{grp['Tang_truong_%'].std():.2f}",
        "inf_mean": f"{grp['Lam_phat_%'].mean():.2f}",
        "inf_sd": f"{grp['Lam_phat_%'].std():.2f}",
        "corr": f"{grp['Tang_truong_%'].corr(grp['Lam_phat_%']):+.3f}",
    })

app = FastAPI(title="Bai thi cuoi ki Python nang cao")
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "total_days": int(len(stock_df)),
            "corr_health": corr_health.to_dict(),
            "health_models": health_models_summary,
            "health_3d_data": health_3d_data,
            "vn_periods": vn_period_rows,
            "vn_overall_r": f"{vn_df['Tang_truong_%'].corr(vn_df['Lam_phat_%']):.3f}",
            "gdp_avg_40": f"{gdp_df['Tang_truong_%'].mean():.2f}",
        }
    )

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/api/stock")
async def get_stock(
    start_day: int = Query(1, ge=1, le=365),
    end_day: int = Query(365, ge=1, le=365),
    trend: str = Query("all"),
    ma_window: int = Query(10, ge=2, le=60),
    intraday_day: int = Query(1, ge=1, le=365),
):
    if start_day > end_day:
        start_day, end_day = end_day, start_day

    df = stock_df.copy()
    df["ma"] = df["close"].rolling(window=ma_window, min_periods=1).mean()
    df = df[(df["day"] >= start_day) & (df["day"] <= end_day)]

    if trend == "up":
        df = df[df["change"] > 0]
    elif trend == "down":
        df = df[df["change"] < 0]
    elif trend == "ceiling":
        df = df[df["ceiling"]]
    elif trend == "floor":
        df = df[df["floor"]]

    if df.empty:
        summary = None
        records = []
    else:
        first_ref = float(df["ref"].iloc[0])
        last_close = float(df["close"].iloc[-1])
        period_return = ((last_close - first_ref) / first_ref) * 100.0
        max_idx = df["high"].idxmax()
        min_idx = df["low"].idxmin()
        summary = {
            "count": int(len(df)),
            "mean_close": round(float(df["close"].mean()), 2),
            "std_close": round(float(df["close"].std(ddof=1)) if len(df) > 1 else 0.0, 2),
            "max_price": round(float(df.loc[max_idx, "high"]), 2),
            "max_day": int(df.loc[max_idx, "day"]),
            "min_price": round(float(df.loc[min_idx, "low"]), 2),
            "min_day": int(df.loc[min_idx, "day"]),
            "period_return": round(period_return, 2),
            "up_days": int((df["change"] > 0).sum()),
            "down_days": int((df["change"] < 0).sum()),
            "ceiling_days": int(df["ceiling"].sum()),
            "floor_days": int(df["floor"].sum()),
        }
        out = df.copy()
        for col in ["ref", "open", "high", "low", "close", "change", "pct", "ma"]:
            out[col] = out[col].round(2)
        records = out.to_dict(orient="records")

    idx = intraday_day - 1
    intraday_ref = round(float(stock_df.iloc[idx]["ref"]), 2)
    return JSONResponse({
        "summary": summary,
        "records": records,
        "intraday": {
            "day": intraday_day,
            "labels": [f"Mốc {i + 1}" for i in range(7)],
            "values": intraday_matrix[idx],
            "ref": intraday_ref,
            "ceiling": round(intraday_ref * 1.10, 2),
            "floor": round(intraday_ref * 0.90, 2),
        }
    })

@app.get("/api/bmi")
async def api_bmi(
    height_cm: float = Query(..., gt=0),
    weight_kg: float = Query(..., gt=0),
):
    bmi_val = weight_kg / ((height_cm / 100.0) ** 2)
    category, risk, tone = classify_bmi(bmi_val)
    return {
        "bmi": round(bmi_val, 2),
        "category": category,
        "risk": risk,
        "tone": tone,
    }

@app.get("/api/predict-chol")
async def api_predict_chol(
    height_cm: float = Query(..., gt=0),
    weight_kg: float = Query(..., gt=0),
    age: int = Query(..., gt=0, le=120),
):
    bmi_val = weight_kg / ((height_cm / 100.0) ** 2)
    category, risk, tone = classify_bmi(bmi_val)
    pred_both = float(model_both.predict(pd.DataFrame({"age": [age], "bmi": [bmi_val]}))[0])
    pred_age = float(model_age.predict(pd.DataFrame({"age": [age]}))[0])
    pred_bmi = float(model_bmi.predict(pd.DataFrame({"bmi": [bmi_val]}))[0])
    return {
        "bmi": round(bmi_val, 2),
        "category": category,
        "risk": risk,
        "tone": tone,
        "chol_both": round(pred_both, 2),
        "chol_age": round(pred_age, 2),
        "chol_bmi": round(pred_bmi, 2),
    }