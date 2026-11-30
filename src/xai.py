"""Local MLP interpretation with disclosure-controlled outputs."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance

from src.cohort import FEATURES, ITEMS
from src.modeling import SEED

N_BOOTSTRAP = 32

FEATURE_LABELS = {
    "age": "Возраст",
    "h5": "Пол",
    "diplom": "Завершённое образование",
    "j446": "Готовность к риску",
    "j445_1": "Разговорчивость",
    "j445_2": "Тщательность в работе",
    "j445_3": "Частота новых идей",
    "j445_4": "Сдержанность в выражении мнения",
    "j445_5": "Спокойствие при стрессе",
    "j445_6": "Завершение начатого",
    "j445_7": "Случаи, когда вами пользуются",
    "j445_8": "Усердие в работе",
    "j445_9": "Готовность прощать",
    "j445_10": "Склонность к беспокойству",
    "j445_11": "Интерес к изучению нового",
    "j445_12": "Предпочтение отдыха",
    "j445_13": "Интерес к длительным задачам",
    "j445_14": "Эстетический интерес",
    "j445_15": "Учёт последствий для себя",
    "j445_16": "Вежливость",
    "j445_17": "Быстрота и качество работы",
    "j445_18": "Склонность нервничать",
    "j445_19": "Щедрость",
    "j445_20": "Общительность",
    "j445_21": "Обдумывание важных решений",
    "j445_22": "Недоброжелательность окружающих",
    "j445_23": "Обращение за помощью",
    "j445_24": "Учёт последствий для других",
}


def validation_importance(model, validation):
    scores = permutation_importance(
        model, validation[FEATURES], validation["y"].astype(int),
        scoring="average_precision", n_repeats=8, random_state=SEED, n_jobs=1,
    )
    return pd.DataFrame(
        {"ap_drop": scores.importances_mean, "shuffle_sd": scores.importances_std},
        index=FEATURES,
    ).sort_values("ap_drop", ascending=False, kind="stable")


def freezing_design(importance):
    item = importance.loc[importance.index.isin(ITEMS)].index[0]
    return {
        "j446": (np.arange(11), (2, 8)),
        "age": (np.arange(20, 61), (25, 55)),
        item: (np.arange(1, 5), (1, 4)),
    }


def typical_profiles(train):
    """Synthetic profiles formed from train age-band medians and modes."""
    rows = []
    for low, high in ((20, 35), (35, 50), (50, 61)):
        group = train.loc[train["age"].ge(low) & train["age"].lt(high), FEATURES]
        if group.count().min() < 5:
            raise ValueError("Insufficient support for a synthetic profile.")
        profile = group.drop(columns="age").mode().iloc[0].to_dict()
        rows.append({"age": group["age"].median(), **profile})
    return pd.DataFrame(rows, columns=FEATURES, dtype=float)


def frozen_inputs(reference, design):
    return {
        feature: pd.concat(
            [reference.assign(**{feature: value}) for value in grid], ignore_index=True,
        )
        for feature, (grid, _) in design.items()
    }


def ice_predictions(model, inputs, n_profiles):
    return {
        feature: model.predict_proba(frame)[:, 1].reshape(-1, n_profiles)
        for feature, frame in inputs.items()
    }


def bootstrap_curves(model, train, inputs, n_profiles):
    """Resample train households and hold original checkpoint epoch fixed."""
    network = model[-1]
    epochs = int(np.argmax(network.validation_scores_)) + 1
    step = model.steps[-1][0]
    template = clone(model).set_params(
        **{f"{step}__early_stopping": False, f"{step}__max_iter": epochs},
    )
    household = train["id_h"].where(train["id_h"].gt(0), -train.index.to_numpy())
    group, _ = pd.factorize(household)
    groups = np.split(np.argsort(group, kind="stable"), np.cumsum(np.bincount(group))[:-1])
    x, y = train[FEATURES], train["y"].astype(int)
    rng = np.random.default_rng(SEED)
    curves = {feature: [] for feature in inputs}
    for _ in range(N_BOOTSTRAP):
        drawn = rng.integers(len(groups), size=len(groups))
        positions = np.concatenate([groups[index] for index in drawn])
        with warnings.catch_warnings():
            # Each replicate is intentionally trained for a fixed number of epochs.
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            fitted = clone(template).fit(x.iloc[positions], y.iloc[positions])
        for feature, predictions in ice_predictions(fitted, inputs, n_profiles).items():
            curves[feature].append(predictions.mean(axis=1))
    return {feature: np.stack(values) for feature, values in curves.items()}, epochs


def summarize_freezing(design, main, bootstrap, strict):
    curves, contrasts = {}, []
    for feature, (grid, (low, high)) in design.items():
        a, b = np.searchsorted(grid, [low, high])
        boot = bootstrap[feature]
        delta = main[feature][b] - main[feature][a]
        strict_delta = strict[feature][b] - strict[feature][a]
        lower, upper = np.quantile(boot[:, b] - boot[:, a], [0.025, 0.975])
        p10, p90 = np.quantile(delta, [0.10, 0.90])
        band_low, band_high = np.quantile(boot, [0.025, 0.975], axis=0)
        curves[feature] = pd.DataFrame({
            "value": grid, "main": main[feature].mean(axis=1),
            "lower": band_low, "upper": band_high, "strict": strict[feature].mean(axis=1),
        })
        contrasts.append({
            "feature": feature, "contrast": f"{high} − {low}",
            "main": delta.mean(), "lower": lower, "upper": upper,
            "excludes_zero": bool(lower > 0 or upper < 0),
            "ice_p10": p10, "ice_p90": p90, "strict": strict_delta.mean(),
            "same_strict_sign": bool(np.sign(delta.mean()) == np.sign(strict_delta.mean())),
        })
    return curves, pd.DataFrame(contrasts).set_index("feature")


def explain_shap(model, train, reference):
    background = train[FEATURES].sample(n=16, random_state=SEED).astype(float)

    def positive_probability(rows):
        return model.predict_proba(pd.DataFrame(rows, columns=FEATURES))[:, 1]

    explainer = shap.PermutationExplainer(
        positive_probability, shap.maskers.Independent(background, max_samples=len(background)),
        feature_names=FEATURES, seed=SEED,
    )
    return explainer(reference, max_evals=4 * (2 * len(FEATURES) + 1), silent=True)


def shap_direction(explanation, reference, design):
    values = pd.DataFrame(explanation.values, columns=FEATURES, index=reference.index)
    groups = {"j446": ((0, 2), (8, 10)), "age": ((20, 29), (50, 61))}
    rows = {}
    for feature in design:
        low, high = groups.get(feature, ((1, 2), (3, 4)))
        low_rows = reference[feature].between(*low)
        high_rows = reference[feature].between(*high)
        supported = min(low_rows.sum(), high_rows.sum()) >= 5
        rows[feature] = {
            "low_values": f"{low[0]}–{low[1]}", "high_values": f"{high[0]}–{high[1]}",
            "mean_shap_high_minus_low": (
                values.loc[high_rows, feature].mean() - values.loc[low_rows, feature].mean()
                if supported else np.nan
            ),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def save_figure(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_freezing(curves, profiles, contrasts, directory):
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    profile_colors = ["#986432", "#7662a1", "#54686a"]
    for axis, (feature, curve) in zip(axes, curves.items()):
        grid = curve["value"]
        axis.fill_between(grid, 100 * curve["lower"], 100 * curve["upper"],
                          color="#b5d8d3", label="95%-я бутстрэп-полоса")
        for profile, (label, color) in enumerate(zip(("20–34", "35–49", "50–60"), profile_colors)):
            axis.plot(grid, 100 * profiles[feature][:, profile], ":", color=color,
                      linewidth=1.4, label=f"Профиль {label}")
        axis.plot(grid, 100 * curve["main"], color="#12685d", linewidth=2, label="Основная разметка")
        axis.plot(grid, 100 * curve["strict"], "--", color="#416b9e", label="Строгая разметка")
        unit = {"age": ", лет", "j446": ", баллы"}.get(feature, "")
        axis.set(xlabel=FEATURE_LABELS[feature] + unit, ylabel="Прогноз вероятности, %")
        if feature.startswith("j445_"):
            axis.set_xticks(grid, ["Почти\nвсегда", "Чаще\nвсего", "Иногда", "Почти\nникогда"])
        elif feature == "j446":
            axis.set_xticks(grid)
        axis.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    save_figure(figure, directory / "09_freezing.png")

    figure, axis = plt.subplots(figsize=(7.5, 3.6), layout="constrained")
    positions = np.arange(len(contrasts))
    axis.hlines(positions, 100 * contrasts["lower"], 100 * contrasts["upper"],
                linewidth=3, color="#12685d", label="Main · 95% bootstrap interval")
    axis.scatter(100 * contrasts["main"], positions, c="#12685d", zorder=3, label="Main estimate")
    axis.scatter(100 * contrasts["strict"], positions, c="#416b9e", marker="D",
                 zorder=3, label="Strict estimate")
    axis.axvline(0, color="0.45", linestyle=":")
    axis.set_yticks(positions, [f"{feature.upper()} ({row.contrast})" for feature, row in contrasts.iterrows()])
    axis.invert_yaxis()
    axis.set_xlabel("Mean difference in predicted probability (pp)")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=2, frameon=False)
    save_figure(figure, directory / "10_contrasts.png")


def plot_importance(values, spread, label, color, path, *, limit=12, figsize=(8, 4.9)):
    figure, axis = plt.subplots(figsize=figsize, layout="constrained")
    values.iloc[:limit].iloc[::-1].rename(index=FEATURE_LABELS).plot.barh(
        ax=axis, xerr=spread, color=color,
    )
    axis.set_xlabel(label)
    axis.tick_params(axis="both", labelsize=11)
    axis.axvline(0, color="0.45", linewidth=0.8)
    save_figure(figure, path)


def plot_shap_summary(explanation, reference, importance, directory):
    """Plot binned SHAP contributions with at least five people per dot."""
    top = list(importance.index[:12])
    values = pd.DataFrame(explanation.values, columns=FEATURES, index=reference.index)
    limit = max(0.01, float(np.abs(values[top]).quantile(0.98).max()))
    edges = np.linspace(-limit, limit, 16)
    centers = 100 * (edges[:-1] + edges[1:]) / 2
    colors = ["#416b9e", "#ba5148", "#888888"]
    figure, axis = plt.subplots(figsize=(8.5, 5.4), layout="constrained")
    for pos, feature in enumerate(top):
        raw = reference[feature]
        bins = (np.searchsorted(edges, values[feature], side="right") - 1).clip(0, len(centers) - 1)
        median = raw.median()
        for offset, (mask, color) in enumerate(zip((raw.le(median), raw.gt(median), raw.isna()), colors)):
            counts = np.bincount(bins[mask], minlength=len(centers))
            visible = counts >= 5
            axis.scatter(centers[visible], np.full(visible.sum(), pos + (offset - 1) * 0.20),
                         s=3 * counts[visible], color=color, alpha=0.75, edgecolors="none")
    for label, color in zip(("Code ≤ median", "Code > median", "Missing"), colors):
        axis.scatter([], [], s=30, color=color, label=label)
    axis.axvline(0, color="0.5", linewidth=1)
    axis.set_yticks(np.arange(len(top)), top)
    axis.invert_yaxis()
    axis.set_xlabel("SHAP contribution to P(Y=1) (pp, binned; tails pooled)")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncols=3, frameon=False)
    save_figure(figure, directory / "12_shap_summary.png")
