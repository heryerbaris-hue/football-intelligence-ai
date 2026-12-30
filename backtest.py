"""Modelin başarısını gerçek maç sonuçlarıyla ölçer.

Çalıştırma:  python backtest.py
Veritabanını yalnızca okur, hiçbir şeyi değiştirmez.
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from model import match_probabilities

DB = Path("football_ai.sqlite3")
MIN_MAC = 5  # ev sahibinin iç saha, rakibin deplasman maçı en az bu kadar olmalı


def veriyi_oku():
    sutunlar = "date, league, home_team, away_team, home_goals, away_goals"
    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as con:
        data = pd.concat(
            [pd.read_sql_query(f"SELECT {sutunlar} FROM {tablo}", con)
             for tablo in ("matches", "api_matches")],
            ignore_index=True,
        )
    data = data.dropna(subset=["home_goals", "away_goals"])
    data = data.drop_duplicates(
        subset=["date", "league", "home_team", "away_team"], keep="last"
    )
    return data.sort_values("date")


def skorla(olasilik, sonuc):
    """Brier ve log kaybı. İkisinde de düşük olan daha iyidir."""
    p = np.array(olasilik, dtype=float)
    p = p / p.sum()
    gercek = np.zeros(3)
    gercek[sonuc] = 1
    return ((p - gercek) ** 2).sum(), -np.log(max(p[sonuc], 1e-12))


def test_et(lig_verisi):
    model, referans = [], []

    for mac in lig_verisi.itertuples():
        # Yalnızca bu maçtan ÖNCEKİ günlerin verisi kullanılır
        gecmis = lig_verisi[lig_verisi["date"] < mac.date]
        if ((gecmis["home_team"] == mac.home_team).sum() < MIN_MAC
                or (gecmis["away_team"] == mac.away_team).sum() < MIN_MAC):
            continue

        fark = mac.home_goals - mac.away_goals
        sonuc = 0 if fark > 0 else 1 if fark == 0 else 2

        r = match_probabilities(gecmis, mac.home_team, mac.away_team)
        model.append(skorla([r["home_win"], r["draw"], r["away_win"]], sonuc))

        # Referans: takımlara bakmadan ligin geçmiş sonuç oranları
        farklar = gecmis["home_goals"] - gecmis["away_goals"]
        oranlar = [(farklar > 0).sum() + 1, (farklar == 0).sum() + 1,
                   (farklar < 0).sum() + 1]
        referans.append(skorla(oranlar, sonuc))

    return model, referans


def yazdir(ad, model, referans):
    m_brier, m_log = np.mean(model, axis=0)
    r_brier, r_log = np.mean(referans, axis=0)
    print(f"{ad[:24]:24} {len(model):5}  "
          f"{m_brier:.3f} / {r_brier:.3f}    {m_log:.3f} / {r_log:.3f}")


def main():
    if not DB.exists():
        raise SystemExit("football_ai.sqlite3 bulunamadı.")

    print("Her sütunda: model / referans (düşük olan iyi)")
    print(f"{'Lig':24} {'Maç':>5}  {'Brier':13}    {'Log kaybı'}")

    tum_model, tum_referans = [], []
    for lig, lig_verisi in veriyi_oku().groupby("league"):
        model, referans = test_et(lig_verisi)
        if not model:
            print(f"{lig[:24]:24}     0  yeterli veri yok")
            continue
        yazdir(lig, model, referans)
        tum_model += model
        tum_referans += referans

    if tum_model:
        yazdir("TOPLAM", tum_model, tum_referans)


if __name__ == "__main__":
    main()
