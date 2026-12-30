
import numpy as np
from scipy.stats import poisson

MODEL_OLD_NAME = "Eski Poisson modeli (k=0)"
MODEL_NEW_NAME = "Yeni Poisson modeli (k=20)"
NEW_MODEL_K = 20


def _completed_matches(df):
    required = {
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            "Eksik sütunlar: " + ", ".join(sorted(missing))
        )

    data = df.dropna(
        subset=["home_goals", "away_goals"]
    ).copy()

    if data.empty:
        raise ValueError(
            "Analiz için tamamlanmış maç verisi yok."
        )

    return data


def _team_average(goals, league_average, k):
    n = len(goals)

    if n == 0:
        return float(league_average)

    if k == 0:
        return float(goals.sum()) / n

    return float(
        (goals.sum() + league_average * k) / (n + k)
    )


def _match_probabilities(df, home_team, away_team, k):
    data = _completed_matches(df)

    league_home_avg = max(
        float(data["home_goals"].mean()), 0.2
    )

    league_away_avg = max(
        float(data["away_goals"].mean()), 0.2
    )

    home_data = data[
        data["home_team"] == home_team
    ]

    away_data = data[
        data["away_team"] == away_team
    ]

    home_scored = _team_average(
        home_data["home_goals"],
        league_home_avg,
        k
    )

    home_conceded = _team_average(
        home_data["away_goals"],
        league_away_avg,
        k
    )

    away_scored = _team_average(
        away_data["away_goals"],
        league_away_avg,
        k
    )

    away_conceded = _team_average(
        away_data["home_goals"],
        league_home_avg,
        k
    )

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

    goals = np.arange(11)

    home_p = poisson.pmf(goals, lam_home)
    away_p = poisson.pmf(goals, lam_away)

    matrix = np.outer(home_p, away_p)

    home_win = float(np.tril(matrix, -1).sum())
    draw = float(np.trace(matrix))
    away_win = float(np.triu(matrix, 1).sum())

    over_25 = float(
        sum(
            matrix[i, j]
            for i in range(11)
            for j in range(11)
            if i + j >= 3
        )
    )

    btts = float(
        sum(
            matrix[i, j]
            for i in range(1, 11)
            for j in range(1, 11)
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


def match_probabilities_old(df, home_team, away_team):
    return _match_probabilities(
        df, home_team, away_team, k=0
    )


def match_probabilities_new(df, home_team, away_team):
    return _match_probabilities(
        df, home_team, away_team, k=NEW_MODEL_K
    )


def match_probabilities(df, home_team, away_team):
    return match_probabilities_new(
        df, home_team, away_team
    )
