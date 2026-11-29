import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def load_csv_safe(filename):
    if not os.path.exists(filename) and os.path.exists(filename + ".csv"):
        filename = filename + ".csv"
    return pd.read_csv(filename)

gdp_df = load_csv_safe("vietnam_gdp_growth_1985_2024.csv")
inf_df = load_csv_safe("vietnam_inflation_1996_2024.csv")
df = pd.merge(gdp_df, inf_df, on="Nam", how="inner")

def assign_period(year):
    if year <= 2003:
        return "1996–2003"
    elif year <= 2011:
        return "2004–2011"
    elif year <= 2019:
        return "2012–2019"
    else:
        return "2020–2024"

df["Giai_doan"] = df["Nam"].apply(assign_period)
df["GDP_tre_1_nam"] = df["Tang_truong_%"].shift(1)
df["Lam_phat_tre_1_nam"] = df["Lam_phat_%"].shift(1)

long_df = df.melt(
    id_vars=["Nam", "Giai_doan"],
    value_vars=["Tang_truong_%", "Lam_phat_%"],
    var_name="Chi_so",
    value_name="Gia_tri"
)
long_df["Chi_so"] = long_df["Chi_so"].map({
    "Tang_truong_%": "Tăng trưởng GDP (%)",
    "Lam_phat_%": "Tỷ lệ lạm phát (%)"
})

period_summary = df.groupby("Giai_doan", sort=False).agg(
    So_nam=("Nam", "count"),
    GDP_TB=("Tang_truong_%", "mean"),
    GDP_SD=("Tang_truong_%", "std"),
    Lam_phat_TB=("Lam_phat_%", "mean"),
    Lam_phat_SD=("Lam_phat_%", "std"),
    Tuong_quan_r=("Tang_truong_%", lambda s: s.corr(df.loc[s.index, "Lam_phat_%"]))
).reset_index()

print(period_summary.to_string(index=False))

sns.set_theme(style="whitegrid", context="notebook")

fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7.6), constrained_layout=True)

sns.lineplot(
    data=long_df,
    x="Nam",
    y="Gia_tri",
    hue="Chi_so",
    style="Chi_so",
    markers=True,
    dashes=False,
    linewidth=2.2,
    markersize=7,
    palette={"Tăng trưởng GDP (%)": "#1f77b4", "Tỷ lệ lạm phát (%)": "#d62728"},
    ax=ax1
)
ax1.axhline(0, color="black", linewidth=0.9, alpha=0.7)
ax1.axhline(4, color="#2ca02c", linestyle="--", linewidth=1.2, alpha=0.85, label="Ngưỡng mục tiêu lạm phát (4%)")
ax1.axvspan(1996, 2003.5, color="#e0f2fe", alpha=0.35)
ax1.axvspan(2003.5, 2011.5, color="#fee2e2", alpha=0.35)
ax1.axvspan(2011.5, 2019.5, color="#dcfce7", alpha=0.35)
ax1.axvspan(2019.5, 2024.5, color="#fef3c7", alpha=0.35)
ax1.set_ylim(-5.0, 26.5)

annotations = [
    (2000, -1.7, "2000: -1.7%\n(Giảm phát)", (16, -14)),
    (2008, 23.1, "2008: 23.1%\n(Đỉnh lạm phát)", (14, -8)),
    (2011, 18.7, "2011: 18.7%", (12, -4)),
    (2021, 2.6, "2021: GDP 2.6%\n(COVID-19)", (-68, -28)),
    (2022, 8.5, "2022: GDP 8.5%\n(Phục hồi)", (-20, 22)),
]
for x_val, y_val, text, offset in annotations:
    ax1.annotate(
        text,
        xy=(x_val, y_val),
        xytext=offset,
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#334155", lw=0.9)
    )

ax1.set_title("1. Diễn biến Tăng trưởng GDP và Tỷ lệ Lạm phát Việt Nam (1996–2024)", fontsize=12.5, fontweight="bold")
ax1.set_xlabel("Năm")
ax1.set_ylabel("Tỷ lệ (%)")
ax1.set_xticks(range(1996, 2025, 2))
ax1.legend(title="", loc="upper left", ncol=1, frameon=True)

sns.lineplot(data=gdp_df, x="Nam", y="Tang_truong_%", marker="o", linewidth=2, color="#0284c7", ax=ax2)
mean_gdp_40 = gdp_df["Tang_truong_%"].mean()
ax2.axhline(mean_gdp_40, color="#f59e0b", linestyle="--", linewidth=1.5, label=f"Trung bình 40 năm: {mean_gdp_40:.2f}%")
ax2.fill_between(gdp_df["Nam"], gdp_df["Tang_truong_%"], alpha=0.12, color="#0284c7")
ax2.set_title("2. Toàn cảnh Tăng trưởng GDP Việt Nam (1985–2024)", fontsize=12.5, fontweight="bold")
ax2.set_xlabel("Năm")
ax2.set_ylabel("Tăng trưởng GDP (%)")
ax2.legend(loc="upper right")

fig2, axes2 = plt.subplots(1, 3, figsize=(15.5, 5.2), constrained_layout=True)

ax3 = axes2[0]
sns.regplot(
    data=df,
    x="Tang_truong_%",
    y="Lam_phat_%",
    scatter=False,
    color="#475569",
    line_kws={"linestyle": "--", "linewidth": 1.6},
    ax=ax3
)
sns.scatterplot(
    data=df,
    x="Tang_truong_%",
    y="Lam_phat_%",
    hue="Giai_doan",
    s=85,
    palette="Set1",
    edgecolor="black",
    alpha=0.9,
    ax=ax3
)
for _, row in df[df["Nam"].isin([1996, 2000, 2008, 2011, 2015, 2021, 2022, 2024])].iterrows():
    dx = -0.55 if row["Nam"] == 1996 else 0.12
    dy = 0.45 if row["Nam"] != 2008 else -0.35
    ax3.text(row["Tang_truong_%"] + dx, row["Lam_phat_%"] + dy, str(int(row["Nam"])), fontsize=8)
r_val = df["Tang_truong_%"].corr(df["Lam_phat_%"])
ax3.set_xlim(2.0, 10.0)
ax3.set_ylim(-3.5, 25.5)
ax3.set_title(f"3. Quan hệ GDP & Lạm phát (r = {r_val:.3f})", fontsize=11.5, fontweight="bold")
ax3.set_xlabel("Tăng trưởng GDP (%)")
ax3.set_ylabel("Tỷ lệ lạm phát (%)")
ax3.legend(title="Giai đoạn", loc="upper left", fontsize=8, title_fontsize=8.5)

ax4 = axes2[1]
period_long = long_df.groupby(["Giai_doan", "Chi_so"], as_index=False)["Gia_tri"].mean()
sns.barplot(
    data=period_long,
    x="Giai_doan",
    y="Gia_tri",
    hue="Chi_so",
    palette={"Tăng trưởng GDP (%)": "#1f77b4", "Tỷ lệ lạm phát (%)": "#d62728"},
    ax=ax4
)
for container in ax4.containers:
    ax4.bar_label(container, fmt="%.2f%%", padding=3, fontsize=8)
ax4.set_ylim(0, 13.0)
ax4.set_title("4. GDP & Lạm phát TB theo giai đoạn", fontsize=11.5, fontweight="bold")
ax4.set_xlabel("Giai đoạn")
ax4.set_ylabel("Giá trị trung bình (%)")
ax4.legend(title="", fontsize=8.5)

ax5 = axes2[2]
corr_df = df[["Tang_truong_%", "Lam_phat_%", "GDP_tre_1_nam", "Lam_phat_tre_1_nam"]].rename(columns={
    "Tang_truong_%": "GDP\n(t)",
    "Lam_phat_%": "Lạm phát\n(t)",
    "GDP_tre_1_nam": "GDP\n(t-1)",
    "Lam_phat_tre_1_nam": "Lạm phát\n(t-1)"
}).corr()
sns.heatmap(
    corr_df,
    annot=True,
    fmt=".3f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    center=0,
    linewidths=0.8,
    square=True,
    annot_kws={"size": 9.5},
    cbar_kws={"shrink": 0.85},
    ax=ax5
)
ax5.tick_params(axis="x", rotation=0, labelsize=9)
ax5.tick_params(axis="y", rotation=0, labelsize=9)
ax5.set_title("5. Tương quan đồng thời & độ trễ 1 năm", fontsize=11.5, fontweight="bold")

fig3, axes3 = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
sns.boxplot(data=df, x="Giai_doan", y="Tang_truong_%", color="#60a5fa", width=0.5, ax=axes3[0])
sns.stripplot(data=df, x="Giai_doan", y="Tang_truong_%", color="#0f172a", size=6, alpha=0.75, ax=axes3[0])
axes3[0].set_title("6a. Phân phối Tăng trưởng GDP theo giai đoạn", fontweight="bold")
axes3[0].set_xlabel("Giai đoạn")
axes3[0].set_ylabel("Tăng trưởng GDP (%)")

sns.boxplot(data=df, x="Giai_doan", y="Lam_phat_%", color="#f87171", width=0.5, ax=axes3[1])
sns.stripplot(data=df, x="Giai_doan", y="Lam_phat_%", color="#0f172a", size=6, alpha=0.75, ax=axes3[1])
axes3[1].set_title("6b. Phân phối Tỷ lệ Lạm phát theo giai đoạn", fontweight="bold")
axes3[1].set_xlabel("Giai đoạn")
axes3[1].set_ylabel("Tỷ lệ lạm phát (%)")

plt.show()