import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
IMG_DIR = os.path.join(BASE_DIR, "static", "images")
os.makedirs(IMG_DIR, exist_ok=True)

def load_csv(filename):
    p1 = os.path.join(DATA_DIR, filename)
    p2 = os.path.join(DATA_DIR, filename + ".csv")
    return pd.read_csv(p1 if os.path.exists(p1) else p2)

health_df = load_csv("health.csv")
corr_h = health_df[["age", "bmi", "chol"]].corr()
m_age = LinearRegression().fit(health_df[["age"]], health_df["chol"])
m_bmi = LinearRegression().fit(health_df[["bmi"]], health_df["chol"])
m_both = LinearRegression().fit(health_df[["age", "bmi"]], health_df["chol"])
r2_a = r2_score(health_df["chol"], m_age.predict(health_df[["age"]]))
r2_b = r2_score(health_df["chol"], m_bmi.predict(health_df[["bmi"]]))
r2_ab = r2_score(health_df["chol"], m_both.predict(health_df[["age", "bmi"]]))

fig_h = plt.figure(figsize=(13, 8.5), facecolor="white")

ax0 = fig_h.add_subplot(2, 2, 1)
im = ax0.imshow(corr_h.values, cmap="coolwarm", vmin=-1, vmax=1)
ax0.set_xticks(range(3))
ax0.set_yticks(range(3))
ax0.set_xticklabels(["age", "bmi", "chol"])
ax0.set_yticklabels(["age", "bmi", "chol"])
for i in range(3):
    for j in range(3):
        ax0.text(j, i, f"{corr_h.values[i, j]:.4f}", ha="center", va="center", color="black", fontweight="bold")
fig_h.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)
ax0.set_title("Ma trận tương quan (age, bmi, chol)", fontweight="bold")

ax1 = fig_h.add_subplot(2, 2, 2)
xa = np.linspace(health_df["age"].min(), health_df["age"].max(), 100)
ax1.scatter(health_df["age"], health_df["chol"], color="#1E40AF", s=52, label="Thực tế")
ax1.plot(xa, m_age.predict(pd.DataFrame({"age": xa})), color="#D97706", linewidth=2.2, label=f"y = {m_age.coef_[0]:.4f}·age + {m_age.intercept_:.4f}")
ax1.set_title(f"TH1: Cholesterol theo Tuổi (R² = {r2_a:.4f})", fontweight="bold")
ax1.set_xlabel("Tuổi (age)")
ax1.set_ylabel("Cholesterol (chol)")
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.legend()

ax2 = fig_h.add_subplot(2, 2, 3)
xb = np.linspace(health_df["bmi"].min(), health_df["bmi"].max(), 100)
ax2.scatter(health_df["bmi"], health_df["chol"], color="#15803D", s=52, label="Thực tế")
ax2.plot(xb, m_bmi.predict(pd.DataFrame({"bmi": xb})), color="#DC2626", linewidth=2.2, label=f"y = {m_bmi.coef_[0]:.4f}·bmi + {m_bmi.intercept_:.4f}")
ax2.set_title(f"TH2: Cholesterol theo BMI (R² = {r2_b:.4f})", fontweight="bold")
ax2.set_xlabel("Chỉ số BMI (bmi)")
ax2.set_ylabel("Cholesterol (chol)")
ax2.grid(True, linestyle=":", alpha=0.6)
ax2.legend()

ax3 = fig_h.add_subplot(2, 2, 4, projection="3d")
ag, bg = np.meshgrid(np.linspace(health_df["age"].min(), health_df["age"].max(), 20), np.linspace(health_df["bmi"].min(), health_df["bmi"].max(), 20))
cg = m_both.predict(pd.DataFrame({"age": ag.ravel(), "bmi": bg.ravel()})).reshape(ag.shape)
ax3.scatter(health_df["age"], health_df["bmi"], health_df["chol"], color="#1E40AF", s=45)
ax3.plot_surface(ag, bg, cg, alpha=0.45, cmap="viridis")
ax3.set_title(f"TH3: Cholesterol theo Tuổi & BMI (R² = {r2_ab:.4f})", fontweight="bold")
ax3.set_xlabel("Tuổi (age)")
ax3.set_ylabel("BMI (bmi)")
ax3.set_zlabel("Cholesterol (chol)")

plt.tight_layout()
fig_h.savefig(os.path.join(IMG_DIR, "bai3_analysis.png"), dpi=140, bbox_inches="tight")
plt.close(fig_h)

gdp_df = load_csv("vietnam_gdp_growth_1985_2024.csv")
inf_df = load_csv("vietnam_inflation_1996_2024.csv")
df = pd.merge(gdp_df, inf_df, on="Nam", how="inner")

def assign_period(y):
    if y <= 2003:
        return "1996–2003"
    elif y <= 2011:
        return "2004–2011"
    elif y <= 2019:
        return "2012–2019"
    return "2020–2024"

df["Giai_doan"] = df["Nam"].apply(assign_period)
df["GDP_tre_1_nam"] = df["Tang_truong_%"].shift(1)
df["Lam_phat_tre_1_nam"] = df["Lam_phat_%"].shift(1)

long_df = df.melt(id_vars=["Nam", "Giai_doan"], value_vars=["Tang_truong_%", "Lam_phat_%"], var_name="Chi_so", value_name="Gia_tri")
long_df["Chi_so"] = long_df["Chi_so"].map({"Tang_truong_%": "Tăng trưởng GDP (%)", "Lam_phat_%": "Tỷ lệ lạm phát (%)"})

sns.set_theme(style="whitegrid", context="notebook")

fig1, (a1, a2) = plt.subplots(2, 1, figsize=(13, 7.6), constrained_layout=True)
sns.lineplot(data=long_df, x="Nam", y="Gia_tri", hue="Chi_so", style="Chi_so", markers=True, dashes=False, linewidth=2.2, markersize=7, palette={"Tăng trưởng GDP (%)": "#1E40AF", "Tỷ lệ lạm phát (%)": "#DC2626"}, ax=a1)
a1.axhline(0, color="black", linewidth=0.9, alpha=0.7)
a1.axhline(4, color="#15803D", linestyle="--", linewidth=1.2, alpha=0.85, label="Ngưỡng mục tiêu lạm phát (4%)")
a1.axvspan(1996, 2003.5, color="#e0f2fe", alpha=0.35)
a1.axvspan(2003.5, 2011.5, color="#fee2e2", alpha=0.35)
a1.axvspan(2011.5, 2019.5, color="#dcfce7", alpha=0.35)
a1.axvspan(2019.5, 2024.5, color="#fef3c7", alpha=0.35)
a1.set_ylim(-5.0, 26.5)
for xv, yv, txt, off in [
    (2000, -1.7, "2000: -1.7%\n(Giảm phát)", (16, -14)),
    (2008, 23.1, "2008: 23.1%\n(Đỉnh lạm phát)", (14, -8)),
    (2011, 18.7, "2011: 18.7%", (12, -4)),
    (2021, 2.6, "2021: GDP 2.6%\n(COVID-19)", (-68, -28)),
    (2022, 8.5, "2022: GDP 8.5%\n(Phục hồi)", (-20, 22)),
]:
    a1.annotate(txt, xy=(xv, yv), xytext=off, textcoords="offset points", fontsize=8.5, fontweight="bold", arrowprops=dict(arrowstyle="->", color="#334155", lw=0.9))
a1.set_title("1. Diễn biến Tăng trưởng GDP và Tỷ lệ Lạm phát Việt Nam (1996–2024)", fontsize=12.5, fontweight="bold")
a1.set_xlabel("Năm")
a1.set_ylabel("Tỷ lệ (%)")
a1.set_xticks(range(1996, 2025, 2))
a1.legend(title="", loc="upper left", ncol=1, frameon=True)

sns.lineplot(data=gdp_df, x="Nam", y="Tang_truong_%", marker="o", linewidth=2, color="#1E40AF", ax=a2)
mean_gdp = gdp_df["Tang_truong_%"].mean()
a2.axhline(mean_gdp, color="#D97706", linestyle="--", linewidth=1.5, label=f"Trung bình 40 năm: {mean_gdp:.2f}%")
a2.fill_between(gdp_df["Nam"], gdp_df["Tang_truong_%"], alpha=0.12, color="#3B82F6")
a2.set_title("2. Toàn cảnh Tăng trưởng GDP Việt Nam (1985–2024)", fontsize=12.5, fontweight="bold")
a2.set_xlabel("Năm")
a2.set_ylabel("Tăng trưởng GDP (%)")
a2.legend(loc="upper right")
fig1.savefig(os.path.join(IMG_DIR, "bai4_fig1.png"), dpi=140, bbox_inches="tight")
plt.close(fig1)

fig2, axes2 = plt.subplots(1, 3, figsize=(15.5, 5.2), constrained_layout=True)
sns.regplot(data=df, x="Tang_truong_%", y="Lam_phat_%", scatter=False, color="#475569", line_kws={"linestyle": "--", "linewidth": 1.6}, ax=axes2[0])
sns.scatterplot(data=df, x="Tang_truong_%", y="Lam_phat_%", hue="Giai_doan", s=85, palette="Set1", edgecolor="black", alpha=0.9, ax=axes2[0])
for _, row in df[df["Nam"].isin([1996, 2000, 2008, 2011, 2015, 2021, 2022, 2024])].iterrows():
    dx = -0.55 if row["Nam"] == 1996 else 0.12
    dy = 0.45 if row["Nam"] != 2008 else -0.35
    axes2[0].text(row["Tang_truong_%"] + dx, row["Lam_phat_%"] + dy, str(int(row["Nam"])), fontsize=8)
r_val = df["Tang_truong_%"].corr(df["Lam_phat_%"])
axes2[0].set_xlim(2.0, 10.0)
axes2[0].set_ylim(-3.5, 25.5)
axes2[0].set_title(f"3. Quan hệ GDP & Lạm phát (r = {r_val:.3f})", fontsize=11.5, fontweight="bold")
axes2[0].set_xlabel("Tăng trưởng GDP (%)")
axes2[0].set_ylabel("Tỷ lệ lạm phát (%)")
axes2[0].legend(title="Giai đoạn", loc="upper left", fontsize=8, title_fontsize=8.5)

period_long = long_df.groupby(["Giai_doan", "Chi_so"], as_index=False)["Gia_tri"].mean()
sns.barplot(data=period_long, x="Giai_doan", y="Gia_tri", hue="Chi_so", palette={"Tăng trưởng GDP (%)": "#1E40AF", "Tỷ lệ lạm phát (%)": "#DC2626"}, ax=axes2[1])
for c in axes2[1].containers:
    axes2[1].bar_label(c, fmt="%.2f%%", padding=3, fontsize=8)
axes2[1].set_ylim(0, 13.0)
axes2[1].set_title("4. GDP & Lạm phát TB theo giai đoạn", fontsize=11.5, fontweight="bold")
axes2[1].set_xlabel("Giai đoạn")
axes2[1].set_ylabel("Giá trị trung bình (%)")
axes2[1].legend(title="", fontsize=8.5)

corr_vn = df[["Tang_truong_%", "Lam_phat_%", "GDP_tre_1_nam", "Lam_phat_tre_1_nam"]].rename(columns={
    "Tang_truong_%": "GDP\n(t)",
    "Lam_phat_%": "Lạm phát\n(t)",
    "GDP_tre_1_nam": "GDP\n(t-1)",
    "Lam_phat_tre_1_nam": "Lạm phát\n(t-1)"
}).corr()
sns.heatmap(corr_vn, annot=True, fmt=".3f", cmap="coolwarm", vmin=-1, vmax=1, center=0, linewidths=0.8, square=True, annot_kws={"size": 9.5}, cbar_kws={"shrink": 0.85}, ax=axes2[2])
axes2[2].tick_params(axis="x", rotation=0, labelsize=9)
axes2[2].tick_params(axis="y", rotation=0, labelsize=9)
axes2[2].set_title("5. Tương quan đồng thời & độ trễ 1 năm", fontsize=11.5, fontweight="bold")
fig2.savefig(os.path.join(IMG_DIR, "bai4_fig2.png"), dpi=140, bbox_inches="tight")
plt.close(fig2)

fig3, axes3 = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
sns.boxplot(data=df, x="Giai_doan", y="Tang_truong_%", color="#60A5FA", width=0.5, ax=axes3[0])
sns.stripplot(data=df, x="Giai_doan", y="Tang_truong_%", color="#0F172A", size=6, alpha=0.75, ax=axes3[0])
axes3[0].set_title("6a. Phân phối Tăng trưởng GDP theo giai đoạn", fontweight="bold")
axes3[0].set_xlabel("Giai đoạn")
axes3[0].set_ylabel("Tăng trưởng GDP (%)")

sns.boxplot(data=df, x="Giai_doan", y="Lam_phat_%", color="#F87171", width=0.5, ax=axes3[1])
sns.stripplot(data=df, x="Giai_doan", y="Lam_phat_%", color="#0F172A", size=6, alpha=0.75, ax=axes3[1])
axes3[1].set_title("6b. Phân phối Tỷ lệ Lạm phát theo giai đoạn", fontweight="bold")
axes3[1].set_xlabel("Giai đoạn")
axes3[1].set_ylabel("Tỷ lệ lạm phát (%)")
fig3.savefig(os.path.join(IMG_DIR, "bai4_fig3.png"), dpi=140, bbox_inches="tight")
plt.close(fig3)

print("Da xuat xong 4 hinh vao static/images/")