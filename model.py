import numpy as np
from scipy.stats import poisson

def match_probabilities(df, home_team, away_team):
    # Yalnızca seçilen ligdeki tamamlanmış maçların basit gol ortalamaları.
    d = df.dropna(subset=["home_goals", "away_goals"]).copy()
    if d.empty:
        raise ValueError("Analiz için tamamlanmış maç verisi yok.")

    league_home_avg = max(float(d["home_goals"].mean()), 0.2)
    league_away_avg = max(float(d["away_goals"].mean()), 0.2)

    h = d[d["home_team"] == home_team]
    a = d[d["away_team"] == away_team]

    home_scored = float(h["home_goals"].mean()) if len(h) else league_home_avg
    home_conceded = float(h["away_goals"].mean()) if len(h) else league_away_avg
    away_scored = float(a["away_goals"].mean()) if len(a) else league_away_avg
    away_conceded = float(a["home_goals"].mean()) if len(a) else league_home_avg

    lam_home = max(0.05, (home_scored / league_home_avg) * (away_conceded / league_home_avg) * league_home_avg)
    lam_away = max(0.05, (away_scored / league_away_avg) * (home_conceded / league_away_avg) * league_away_avg)

    max_goals = 10
    home_p = poisson.pmf(np.arange(max_goals + 1), lam_home)
    away_p = poisson.pmf(np.arange(max_goals + 1), lam_away)
    matrix = np.outer(home_p, away_p)

    return {
        "home_win": float(np.tril(matrix, -1).sum()),
        "draw": float(np.trace(matrix)),
        "away_win": float(np.triu(matrix, 1).sum()),
        "over_25": float(sum(matrix[i,j] for i in range(max_goals+1) for j in range(max_goals+1) if i+j >= 3)),
        "btts": float(sum(matrix[i,j] for i in range(1,max_goals+1) for j in range(1,max_goals+1))),
        "lambda_home": lam_home,
        "lambda_away": lam_away,
    }
