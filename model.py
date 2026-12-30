
import numpy as np
from scipy.stats import poisson


def match_probabilities(df, home_team, away_team):
    # Tamamlanmış maçları al
    d = df.dropna(
        subset=["home_goals", "away_goals"]
    ).copy()

    if d.empty:
        raise ValueError("Analiz için tamamlanmış maç verisi yok.")

    # Lig gol ortalamaları
    league_home_avg = max(
        float(d["home_goals"].mean()), 0.2
    )
    league_away_avg = max(
        float(d["away_goals"].mean()), 0.2
    )

    # Takımların iç saha ve deplasman maçları
    h = d[d["home_team"] == home_team]
    a = d[d["away_team"] == away_team]

    # Az maçlı takımların ortalamalarını lig ortalamasına yaklaştır
    # k büyüdükçe lig ortalamasının etkisi artar.
    k = 20

    home_scored = (
        (h["home_goals"].sum() + league_home_avg * k)
        / (len(h) + k)
    )

    home_conceded = (
        (h["away_goals"].sum() + league_away_avg * k)
        / (len(h) + k)
    )

    away_scored = (
        (a["away_goals"].sum() + league_away_avg * k)
        / (len(a) + k)
    )

    away_conceded = (
        (a["home_goals"].sum() + league_home_avg * k)
        / (len(a) + k)
    )

    # Beklenen gol hesaplaması
    lam_home = max(
        0.05,
        (home_scored / league_home_avg)
        * (away_conceded / league_home_avg)
        * league_home_avg
    )

    lam_away = max(
        0.05,
        (away_scored / league_away_avg)
        * (home_conceded / league_away_avg)
        * league_away_avg
    )

    # Poisson gol olasılıkları
    max_goals = 10

    goals = np.arange(max_goals + 1)

    home_p = poisson.pmf(goals, lam_home)
    away_p = poisson.pmf(goals, lam_away)

    matrix = np.outer(home_p, away_p)

    # Maç sonucu olasılıkları
    home_win = float(np.tril(matrix, -1).sum())
    draw = float(np.trace(matrix))
    away_win = float(np.triu(matrix, 1).sum())

    # Gol bahisleri için olasılıklar
    over_25 = float(
        sum(
            matrix[i, j]
            for i in range(max_goals + 1)
            for j in range(max_goals + 1)
            if i + j >= 3
        )
    )

    btts = float(
        sum(
            matrix[i, j]
            for i in range(1, max_goals + 1)
            for j in range(1, max_goals + 1)
        )
    )

    return {
        "home_win": home_win,
        "draw": draw,
        "away_win": away_win,
        "over_25": over_25,
        "btts": btts,
        "lambda_home": float(lam_home),
        "lambda_away": float(lam_away),
    }
