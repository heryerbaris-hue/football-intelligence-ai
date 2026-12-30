"""Modelin başarısını gerçek maç sonuçlarıyla ölçen sayfa."""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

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


def satir(ad, model, referans):
    m_brier, m_log = np.mean(model, axis=0)
    r_brier, r_log = np.mean(referans, axis=0)
    return {
        "Lig": ad,
        "Maç": len(model),
        "Brier (model)": round(float(m_brier), 3),
        "Brier (referans)": round(float(r_brier), 3),
        "Log kaybı (model)": round(float(m_log), 3),
        "Log kaybı (referans)": round(float(r_log), 3),
    }


st.title("Başarı Testi")
st.write("Düşük değer daha iyidir. Referans, takımlara bakmadan yapılan tahmindir.")

if st.button("Testi çalıştır", type="primary"):
    data = veriyi_oku() if DB.exists() else pd.DataFrame()
    rapor, tum_model, tum_referans = [], [], []

    if not data.empty:
        with st.spinner("Geçmiş maçlar test ediliyor..."):
            for lig, lig_verisi in data.groupby("league"):
                model, referans = test_et(lig_verisi)
                if model:
                    rapor.append(satir(lig, model, referans))
                    tum_model += model
                    tum_referans += referans

    if rapor:
        rapor.append(satir("TOPLAM", tum_model, tum_referans))
        st.dataframe(pd.DataFrame(rapor), hide_index=True)
    else:
        st.warning("Yeterli veri yok. Önce ana sayfada Veri Güncelle yapın.")
