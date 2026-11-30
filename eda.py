import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from common import NUM, REPORTS, ROOT, load_credit

COLORS = {"male": "#2a78d6", "female": "#eb6834"}
MUTED = "#52514e"


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def bad_rate(df, by):
    t = df.groupby(by, observed=True)["bad"].agg(n="size", k="sum")
    t["bad"] = t["k"] / t["n"]
    t["lo"], t["hi"] = wilson(t["k"], t["n"])
    return t


def ci(t):
    return t.apply(lambda r: f"{r.bad:.3f} [{r.lo:.3f}; {r.hi:.3f}]", axis=1)


def sex_gap(d):
    """Разрыв доли bad ж − м: сырой и прямо стандартизованный по возрастным группам всей выборки."""
    crude = d.loc[d["sex"] == "female", "bad"].mean() - d.loc[d["sex"] == "male", "bad"].mean()
    rates = d.groupby(["age_group", "sex"], observed=True)["bad"].mean().unstack()
    return crude, ((rates["female"] - rates["male"]) * d["age_group"].value_counts(normalize=True)).sum()


df = load_credit()
df["age_group"] = pd.cut(df["age"], [18, 25, 30, 35, 45, 75], labels=["19–25", "26–30", "31–35", "36–45", "46–75"])
overall = df["bad"].mean()

by_status = bad_rate(df, ["personal_status", "sex"]).sort_values("n")
by_sex = bad_rate(df, "sex")
by_sex["median_age"] = df.groupby("sex")["age"].median().astype(int)
by_sex["age_iqr"] = df.groupby("sex")["age"].quantile([0.25, 0.75]).unstack().apply(
    lambda r: f"{r[0.25]:.0f}–{r[0.75]:.0f}", axis=1)
by_age = bad_rate(df, ["age_group", "sex"])
by_checking = bad_rate(df, "checking_status").sort_values("bad")

rng = np.random.default_rng(0)
boot = np.array([sex_gap(df.iloc[rng.choice(len(df), len(df))]) for _ in range(2000)])
lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
gap = pd.DataFrame({"разрыв ж − м [95% ДИ]": [f"{v:.3f} [{a:.3f}; {b:.3f}]" for v, a, b in zip(sex_gap(df), lo, hi)]},
                   index=["без поправки", "стандартизованный по возрасту"])

numeric = pd.DataFrame({
    c: {"медиана good": df.loc[df.bad == 0, c].median(), "медиана bad": df.loc[df.bad == 1, c].median(),
        "p Манна — Уитни": f"{mannwhitneyu(df.loc[df.bad == 0, c], df.loc[df.bad == 1, c]).pvalue:.1e}"}
    for c in NUM
}).T

plt.style.use(ROOT / "plot.mplstyle")
fig, ax = plt.subplots(2, 2, figsize=(10, 7.2))

a = ax[0, 0]
y = np.arange(len(by_status))
a.barh(y, by_status["bad"], height=0.6, color=[COLORS[s] for _, s in by_status.index],
       xerr=[by_status["bad"] - by_status["lo"], by_status["hi"] - by_status["bad"]], ecolor=MUTED, capsize=3)
a.set_yticks(y, [f"{status}\nn = {n}" for (status, _), n in by_status["n"].items()])
a.axvline(overall, color=MUTED, lw=1, ls="--")
a.set_xlim(0, 0.6)
a.set_xlabel("доля bad, 95% ДИ Уилсона")
a.set_title("А. Доля bad по значениям personal_status")

b = ax[0, 1]
bins = np.arange(18, 79, 3)
for sex, color in COLORS.items():
    age = df.loc[df["sex"] == sex, "age"]
    b.hist(age, bins=bins, weights=np.full(len(age), 1 / len(age)), histtype="step", color=color, lw=2,
           label=f"{sex}, медиана {age.median():.0f}")
    b.axvline(age.median(), color=color, lw=1, ls="--")
b.set_xlabel("возраст, лет")
b.set_ylabel("доля заявок группы")
b.legend()
b.set_title("Б. Распределение возраста по полу")

c = ax[1, 0]
x = np.arange(by_age.index.levels[0].size)
for i, (sex, color) in enumerate(COLORS.items()):
    t = by_age.xs(sex, level="sex")
    c.errorbar(x + (i - 0.5) * 0.12, t["bad"], yerr=[t["bad"] - t["lo"], t["hi"] - t["bad"]], color=color,
               marker="o", ms=6, capsize=3, label=sex)
c.set_xticks(x, by_age.index.levels[0])
c.axhline(overall, color=MUTED, lw=1, ls="--")
c.set_ylim(0, 0.65)
c.set_xlabel("возрастная группа, лет")
c.set_ylabel("доля bad, 95% ДИ")
c.legend(loc="upper right")
c.set_title("В. Доля bad по возрасту и полу")

d = ax[1, 1]
y = np.arange(len(by_checking))
d.barh(y, by_checking["bad"], height=0.6, color="#1baf7a",
       xerr=[by_checking["bad"] - by_checking["lo"], by_checking["hi"] - by_checking["bad"]], ecolor=MUTED, capsize=3)
d.set_yticks(y, [f"{s}\nn = {n}" for s, n in by_checking["n"].items()])
d.axvline(overall, color=MUTED, lw=1, ls="--")
d.set_xlim(0, 0.6)
d.set_xlabel("доля bad, 95% ДИ Уилсона")
d.set_title("Г. Доля bad по checking_status")

fig.tight_layout(h_pad=2.5, w_pad=2.5)
fig.savefig(REPORTS / "eda.png")

tables = {
    "personal_status": pd.DataFrame({"n": by_status["n"], "доля bad [95% ДИ]": ci(by_status)}).reset_index("sex"),
    "пол": pd.DataFrame({"n": by_sex["n"], "доля bad [95% ДИ]": ci(by_sex), "медиана возраста": by_sex["median_age"],
                         "межквартильный размах возраста": by_sex["age_iqr"]}),
    "возраст и пол": pd.DataFrame({"n": by_age["n"], "доля bad [95% ДИ]": ci(by_age)}).unstack("sex").pipe(
        lambda t: t.set_axis([f"{m}, {s}" for m, s in t.columns], axis=1)),
    "разрыв доли bad по полу": gap,
    "checking_status": pd.DataFrame({"n": by_checking["n"], "доля bad [95% ДИ]": ci(by_checking)}),
    "числовые признаки": numeric,
}
(REPORTS / "eda.md").write_text("\n\n".join(f"{name}\n\n{t.to_markdown(disable_numparse=True)}" for name, t in tables.items()) + "\n")
print((REPORTS / "eda.md").read_text())
