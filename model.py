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
        "away_goals"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            "Eksik sütunlar: " + ", ".join(sorted(missing))
        )

    d = df.dropna(
        subset=["home_goals", "away_goals"]
    ).copy()

    if d.empty:
        raise ValueError(
            "Analiz için tamamlanmış maç verisi yok."
        )

    return d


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

    d = _completed_matches(df)

    league_home_avg = max(
        float(d["home_goals"].mean()), 0.2
    )

    league_away_avg = max(
        float(d["away_goals"].mean()), 0.2
    )

    h = d[d["home_team"] == home_team]
    a = d[d["away_team"] == away_team]

    home_scored = _team_average(
        h["home_goals"],
        league_home_avg,
        k
    )

    home_conceded = _team_average(
        h["away_goals"],
        league_away_avg,
        k
    )

    away_scored = _team_average(
        a["away_goals"],
        league_away_avg,
        k
    )

    away_conceded = _team_average(
        a["home_goals"],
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

    max_goals = 10

    goals = np.arange(max_goals + 1)

    home_p = poisson.pmf(goals, lam_home)
    away_p = poisson.pmf(goals, lam_away)

    matrix = np.outer(home_p, away_p)

    home_win = float(
        np.tril(matrix, -1).sum()
    )

    draw = float(
        np.trace(matrix)
    )

    away_win = float(
        np.triu(matrix, 1).sum()
    )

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
        "lambda_away": float(lam_away)
    }


def match_probabilities_old(
    df,
    home_team,
    away_team
):
    """
    ESKİ MODEL
    Örneklem dengelemesi yoktur.
    k = 0
    """

    return _match_probabilities(
        df,
        home_team,
        away_team,
        k=0
    )


def match_probabilities_new(
    df,
    home_team,
    away_team
):
    """
    YENİ MODEL
    Örneklem dengelemesi vardır.
    k = 20
    """

    return _match_probabilities(
        df,
        home_team,
        away_team,
        k=NEW_MODEL_K
    )


def match_probabilities(
    df,
    home_team,
    away_team
):
    """
    Mevcut uygulamayla uyumluluk fonksiyonu.

    Maç Analizi bölümünde yeni k=20 modeli kullanılır.
    """

    return match_probabilities_new(
        df,
        home_team,
        away_team
    )
