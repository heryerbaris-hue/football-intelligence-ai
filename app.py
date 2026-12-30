import sqlite3
import json
import time
import urllib.request
import urllib.error
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from model import (
    match_probabilities,
    match_probabilities_old,
    match_probabilities_new,
    MODEL_OLD_NAME,
    MODEL_NEW_NAME
)


DB = Path("football_ai.sqlite3")
MIN_MAC = 5

LIGLER = {
    "PL": "Premier League",
    "BL1": "Bundesliga",
    "PD": "La Liga",
    "SA": "Serie A",
    "FL1": "Ligue 1",
    "PPL": "Primeira Liga",
    "CL": "UEFA Champions League"
}


st.set_page_config(
    page_title="FOOTBALL INTELLIGENCE AI",
    page_icon="⚽",
    layout="wide"
)


# VERİTABANI

def connect():
    return sqlite3.connect(DB)


def init_db():

    with connect() as con:

        con.execute("""
            CREATE TABLE IF NOT EXISTS matches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                league TEXT NOT NULL,
                home_team TEXT NOT NULL,
                away_team TEXT NOT NULL,
                home_goals INTEGER,
                away_goals INTEGER,
                home_corners REAL,
                away_corners REAL,
                source TEXT DEFAULT 'CSV'
            )
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS api_matches (
                api_id INTEGER PRIMARY KEY,
                date TEXT NOT NULL,
                league TEXT NOT NULL,
                home_team TEXT NOT NULL,
                away_team TEXT NOT NULL,
                home_goals INTEGER,
                away_goals INTEGER,
                home_corners REAL,
                away_corners REAL,
                source TEXT DEFAULT 'football-data.org',
                status TEXT
            )
        """)


def load_data():

    with connect() as con:

        csv_data = pd.read_sql_query("""
            SELECT date, league, home_team, away_team,
                   home_goals, away_goals, home_corners,
                   away_corners, source
            FROM matches
        """, con)

        api_data = pd.read_sql_query("""
            SELECT date, league, home_team, away_team,
                   home_goals, away_goals, home_corners,
                   away_corners, source
            FROM api_matches
        """, con)

    data = pd.concat(
        [csv_data, api_data],
        ignore_index=True
    )

    if not data.empty:

        data["date"] = pd.to_datetime(
            data["date"],
            errors="coerce"
        ).dt.strftime("%Y-%m-%d")

        data["home_goals"] = pd.to_numeric(
            data["home_goals"],
            errors="coerce"
        )

        data["away_goals"] = pd.to_numeric(
            data["away_goals"],
            errors="coerce"
        )

        data = data.sort_values(
            "date",
            ascending=False
        )

    return data


# API İŞLEMLERİ

def get_api_token():

    try:
        return st.secrets["FOOTBALL_API_KEY"]

    except Exception:
        return None


def fetch_competition(code, token):

    url = (
        "https://api.football-data.org/v4/"
        f"competitions/{code}/matches"
    )

    request = urllib.request.Request(
        url,
        headers={"X-Auth-Token": token}
    )

    with urllib.request.urlopen(
        request,
        timeout=30
    ) as response:

        return json.loads(
            response.read().decode("utf-8")
        )


def update_api_data():

    token = get_api_token()

    if not token:

        st.error(
            "API anahtarı bulunamadı. "
            "Streamlit Secrets ayarını kontrol edin."
        )

        return

    total = 0
    counts = {}
    errors = {}

    progress = st.progress(0)
    status_text = st.empty()

    for index, (code, league_name) in enumerate(
        LIGLER.items()
    ):

        status_text.write(
            f"{league_name} verileri alınıyor..."
        )

        try:

            result = fetch_competition(
                code,
                token
            )

            matches = result.get(
                "matches",
                []
            ) or []

            counts[league_name] = len(matches)

            with connect() as con:

                for match in matches:

                    score = (
                        (match.get("score") or {})
                        .get("fullTime") or {}
                    )

                    con.execute("""
                        INSERT INTO api_matches (
                            api_id,
                            date,
                            league,
                            home_team,
                            away_team,
                            home_goals,
                            away_goals,
                            source,
                            status
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)

                        ON CONFLICT(api_id) DO UPDATE SET
                            date=excluded.date,
                            league=excluded.league,
                            home_team=excluded.home_team,
                            away_team=excluded.away_team,
                            home_goals=excluded.home_goals,
                            away_goals=excluded.away_goals,
                            status=excluded.status
                    """, (
                        match["id"],
                        match["utcDate"][:10],
                        league_name,
                        match["homeTeam"]["name"],
                        match["awayTeam"]["name"],
                        score.get("home"),
                        score.get("away"),
                        "football-data.org",
                        match.get("status")
                    ))

            total += len(matches)

        except urllib.error.HTTPError as error:

            errors[league_name] = (
                f"HTTP {error.code}"
            )

        except Exception as error:

            errors[league_name] = str(error)

        progress.progress(
            (index + 1) / len(LIGLER)
        )

        if index < len(LIGLER) - 1:
            time.sleep(7)

    status_text.empty()
    progress.empty()

    st.subheader(
        "Liglere göre veri güncelleme raporu"
    )

    report = []

    for league_name in LIGLER.values():

        if league_name in errors:

            report.append({
                "Lig": league_name,
                "Durum": "Hata: " + errors[league_name]
            })

        else:

            report.append({
                "Lig": league_name,
                "Durum": (
                    f"{counts.get(league_name, 0)} maç"
                )
            })

    st.dataframe(
        pd.DataFrame(report),
        use_container_width=True,
        hide_index=True
    )

    st.success(
        f"API'den toplam {total} maç döndü."
    )


# BAŞARI HESAPLAMA

def skorla(olasilik, sonuc):

    p = np.array(
        olasilik,
        dtype=float
    )

    p = np.clip(
        p,
        1e-12,
        None
    )

    p = p / p.sum()

    gercek = np.zeros(3)
    gercek[sonuc] = 1

    brier = (
        (p - gercek) ** 2
    ).sum()

    log_loss = -np.log(
        max(p[sonuc], 1e-12)
    )

    return (
        float(brier),
        float(log_loss)
    )


def result_vector(result):

    return [
        result["home_win"],
        result["draw"],
        result["away_win"]
    ]


def basari_testi(lig_verisi):

    eski_sonuclar = []
    yeni_sonuclar = []
    referans_sonuclari = []

    olasilik_farklari = []
    mac_detaylari = []

    hata_sayisi = 0

    lig_verisi = lig_verisi.sort_values(
        "date",
        ascending=True
    ).copy()

    for mac in lig_verisi.itertuples():

        gecmis = lig_verisi[
            lig_verisi["date"] < mac.date
        ]

        if gecmis.empty:
            continue

        ev_maclari = (
            gecmis["home_team"] == mac.home_team
        ).sum()

        deplasman_maclari = (
            gecmis["away_team"] == mac.away_team
        ).sum()

        if (
            ev_maclari < MIN_MAC
            or deplasman_maclari < MIN_MAC
        ):
            continue

        if (
            pd.isna(mac.home_goals)
            or pd.isna(mac.away_goals)
        ):
            continue

        fark = (
            mac.home_goals - mac.away_goals
        )

        sonuc = (
            0 if fark > 0
            else 1 if fark == 0
            else 2
        )

        try:

            # ESKİ MODEL

            eski = match_probabilities_old(
                gecmis,
                mac.home_team,
                mac.away_team
            )

            # YENİ MODEL

            yeni = match_probabilities_new(
                gecmis,
                mac.home_team,
                mac.away_team
            )

            eski_p = result_vector(eski)
            yeni_p = result_vector(yeni)

            eski_sonuclar.append(
                skorla(eski_p, sonuc)
            )

            yeni_sonuclar.append(
                skorla(yeni_p, sonuc)
            )

            # REFERANS MODEL

            farklar = (
                gecmis["home_goals"]
                - gecmis["away_goals"]
            )

            oranlar = [
                (farklar > 0).sum() + 1,
                (farklar == 0).sum() + 1,
                (farklar < 0).sum() + 1
            ]

            referans_sonuclari.append(
                skorla(oranlar, sonuc)
            )

            olasilik_farklari.append(
                float(
                    np.mean(
                        np.abs(
                            np.array(eski_p)
                            - np.array(yeni_p)
                        )
                    )
                )
            )

            mac_detaylari.append({

                "Tarih": mac.date,

                "Ev sahibi": mac.home_team,

                "Deplasman": mac.away_team,

                "Gerçek sonuç": (
                    "Ev sahibi"
                    if sonuc == 0
                    else "Beraberlik"
                    if sonuc == 1
                    else "Deplasman"
                ),

                "Eski model 1": eski_p[0],
                "Eski model X": eski_p[1],
                "Eski model 2": eski_p[2],

                "Yeni model 1": yeni_p[0],
                "Yeni model X": yeni_p[1],
                "Yeni model 2": yeni_p[2]

            })

        except Exception:

            hata_sayisi += 1
            continue

    return {
        "old": eski_sonuclar,
        "new": yeni_sonuclar,
        "reference": referans_sonuclari,
        "differences": olasilik_farklari,
        "details": mac_detaylari,
        "errors": hata_sayisi
    }


def ortalama_skor(skorlar):

    if not skorlar:

        return (
            np.nan,
            np.nan
        )

    values = np.array(
        skorlar,
        dtype=float
    )

    return (
        float(values[:, 0].mean()),
        float(values[:, 1].mean())
    )


def basari_satiri(ad, sonuc):

    eski_brier, eski_log = ortalama_skor(
        sonuc["old"]
    )

    yeni_brier, yeni_log = ortalama_skor(
        sonuc["new"]
    )

    ref_brier, ref_log = ortalama_skor(
        sonuc["reference"]
    )

    return {

        "Lig": ad,

        "Test maç": len(sonuc["old"]),

        "Brier eski (k=0)": round(
            eski_brier, 3
        ),

        "Brier yeni (k=20)": round(
            yeni_brier, 3
        ),

        "Brier referans": round(
            ref_brier, 3
        ),

        "Brier farkı": round(
            yeni_brier - eski_brier, 3
        ),

        "Log eski (k=0)": round(
            eski_log, 3
        ),

        "Log yeni (k=20)": round(
            yeni_log, 3
        ),

        "Log referans": round(
            ref_log, 3
        ),

        "Log farkı": round(
            yeni_log - eski_log, 3
        )
    }


# BAŞARI TESTİ EKRANI

def basari_testini_goster(data):

    completed = data.dropna(
        subset=[
            "home_goals",
            "away_goals",
            "date",
            "league",
            "home_team",
            "away_team"
        ]
    ).copy()

    if completed.empty:

        st.warning(
            "Test için tamamlanmış maç verisi bulunamadı."
        )

        return

    completed["date"] = pd.to_datetime(
        completed["date"],
        errors="coerce"
    ).dt.strftime("%Y-%m-%d")

    completed = completed.dropna(
        subset=["date"]
    )

    completed = completed.drop_duplicates(
        subset=[
            "date",
            "league",
            "home_team",
            "away_team"
        ],
        keep="last"
    )

    rapor = []

    tum_eski = []
    tum_yeni = []
    tum_referans = []

    tum_farklar = []
    tum_detaylar = []

    toplam_hata = 0

    with st.spinner(
        "İki model aynı geçmiş maçlarda test ediliyor..."
    ):

        for lig, lig_verisi in completed.groupby(
            "league"
        ):

            sonuc = basari_testi(
                lig_verisi
            )

            if sonuc["old"]:

                rapor.append(
                    basari_satiri(
                        lig,
                        sonuc
                    )
                )

                tum_eski.extend(
                    sonuc["old"]
                )

                tum_yeni.extend(
                    sonuc["new"]
                )

                tum_referans.extend(
                    sonuc["reference"]
                )

                tum_farklar.extend(
                    sonuc["differences"]
                )

                tum_detaylar.extend(
                    sonuc["details"]
                )

                toplam_hata += sonuc["errors"]

    if not tum_eski:

        st.warning(
            "Yeterli geçmiş veri bulunamadı. "
            "Her maç için ev sahibinin en az 5 "
            "önceki iç saha ve deplasman takımının "
            "en az 5 önceki deplasman maçı olmalı."
        )

        return

    toplam_sonuc = {

        "old": tum_eski,

        "new": tum_yeni,

        "reference": tum_referans

    }

    rapor.append(
        basari_satiri(
            "TOPLAM",
            toplam_sonuc
        )
    )

    st.success(
        f"Karşılaştırma tamamlandı. "
        f"İki model aynı {len(tum_eski)} maçta test edildi."
    )

    st.subheader(
        "Lig bazında model karşılaştırması"
    )

    st.dataframe(
        pd.DataFrame(rapor),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Brier ve Log Loss değerlerinde düşük sonuç daha iyidir. "
        "Fark = yeni model - eski model. Negatif değer "
        "yeni modelin daha başarılı olduğunu gösterir."
    )

    eski_brier, eski_log = ortalama_skor(
        tum_eski
    )

    yeni_brier, yeni_log = ortalama_skor(
        tum_yeni
    )

    ref_brier, ref_log = ortalama_skor(
        tum_referans
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Brier farkı",
        f"{yeni_brier - eski_brier:+.4f}",
        delta=f"{yeni_brier - eski_brier:+.4f}",
        delta_color="inverse"
    )

    c2.metric(
        "Log Loss farkı",
        f"{yeni_log - eski_log:+.4f}",
        delta=f"{yeni_log - eski_log:+.4f}",
        delta_color="inverse"
    )

    c3.metric(
        "Referansa göre Brier",
        f"{yeni_brier - ref_brier:+.4f}",
        delta=f"{yeni_brier - ref_brier:+.4f}",
        delta_color="inverse"
    )

    degisen = sum(
        fark > 1e-10
        for fark in tum_farklar
    )

    ortalama_fark = (
        float(np.mean(tum_farklar))
        if tum_farklar
        else 0
    )

    st.subheader(
        "Model değişikliği doğrulaması"
    )

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Tahmini değişen maç",
        f"{degisen}/{len(tum_eski)}"
    )

    m2.metric(
        "Değişen maç oranı",
        f"{degisen / len(tum_eski):.1%}"
    )

    m3.metric(
        "Ortalama olasılık farkı",
        f"{ortalama_fark:.6f}"
    )

    if degisen == 0:

        st.warning(
            "İki modelin tahminleri bu test örnekleminde "
            "aynı çıktı. k=20 değişikliğinin etkisini "
            "veri ve takım örneklemleri açısından "
            "ayrıca incelemeliyiz."
        )

    else:

        st.info(
            "İki modelin tahminleri arasında fark var. "
            "k=20 parametresinin tahminlere uygulandığı "
            "doğrulandı."
        )

    if toplam_hata > 0:

        st.warning(
            f"{toplam_hata} maç hesaplama hatası nedeniyle "
            "ortak test kümesine alınmadı."
        )

    with st.expander(
        "Test edilen maçların ayrıntıları"
    ):

        detay_df = pd.DataFrame(
            tum_detaylar
        )

        st.dataframe(
            detay_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Test ayrıntılarını CSV indir",

            data=detay_df.to_csv(
                index=False
            ).encode("utf-8-sig"),

            file_name="football_ai_model_comparison.csv",

            mime="text/csv"
        )

    st.caption(
        "Her maç yalnızca kendisinden önceki tarihli "
        "karşılaşmalarla tahmin edilir. Aynı gün oynanan "
        "maçlar arasında saat bilgisi olmadığı için "
        "birbirlerinin geçmişi olarak kullanılmaz."
    )


# UYGULAMAYI BAŞLAT

init_db()

st.title(
    "⚽ FOOTBALL INTELLIGENCE AI"
)

st.caption(
    "Futbol istatistikleri • Olasılık modelleri • Maç analizleri"
)


with st.sidebar:

    st.header(
        "Kontrol paneli"
    )

    page = st.radio(
        "Bölüm",
        [
            "Genel Bakış",
            "Veri Güncelle",
            "Veri Yükle",
            "Maç Analizi",
            "Veri Kayıtları",
            "Başarı Testi"
        ]
    )

    st.divider()

    st.caption(
        "Data provided by football-data.org"
    )


data = load_data()


# GENEL BAKIŞ

if page == "Genel Bakış":

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Kayıtlı maç",
        len(data)
    )

    c2.metric(
        "Lig sayısı",
        data["league"].nunique()
        if not data.empty else 0
    )

    api_count = (
        len(
            data[
                data["source"] == "football-data.org"
            ]
        )
        if not data.empty
        else 0
    )

    c3.metric(
        "API kayıtları",
        api_count
    )

    st.subheader(
        "Takip edilen ligler"
    )

    st.write(
        ", ".join(LIGLER.values())
    )

    if not data.empty:

        st.subheader(
            "Son maç kayıtları"
        )

        st.dataframe(
            data.head(20),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Henüz maç verisi yok. "
            "Veri Güncelle bölümünü kullanın."
        )


# VERİ GÜNCELLE

elif page == "Veri Güncelle":

    st.subheader(
        "Otomatik futbol verisi"
    )

    st.write(
        "Football-data.org üzerinden yedi müsabakanın "
        "fikstür ve sonuç verilerini alabilirsiniz."
    )

    if st.button(
        "⚽ Maç verilerini güncelle",
        type="primary"
    ):

        update_api_data()

    st.caption(
        "Ücretsiz API istek sınırına uygun şekilde "
        "istekler sırayla gönderilir."
    )


# VERİ YÜKLE

elif page == "Veri Yükle":

    st.subheader(
        "Geçmiş maç verisi içe aktar"
    )

    st.write(
        "CSV sütunları: date, league, home_team, away_team, "
        "home_goals, away_goals. Korner sütunları isteğe bağlıdır."
    )

    uploaded = st.file_uploader(
        "CSV dosyası seç",
        type=["csv"]
    )

    if uploaded:

        try:

            df = pd.read_csv(uploaded)

            required = {
                "date",
                "league",
                "home_team",
                "away_team",
                "home_goals",
                "away_goals"
            }

            missing = required - set(df.columns)

            if missing:

                st.error(
                    "Eksik sütunlar: "
                    + ", ".join(sorted(missing))
                )

            else:

                df["date"] = pd.to_datetime(
                    df["date"],
                    errors="coerce"
                ).dt.strftime("%Y-%m-%d")

                df["home_goals"] = pd.to_numeric(
                    df["home_goals"],
                    errors="coerce"
                )

                df["away_goals"] = pd.to_numeric(
                    df["away_goals"],
                    errors="coerce"
                )

                df = df.dropna(
                    subset=[
                        "date",
                        "league",
                        "home_team",
                        "away_team",
                        "home_goals",
                        "away_goals"
                    ]
                )

                for col in [
                    "home_corners",
                    "away_corners"
                ]:

                    if col not in df.columns:
                        df[col] = None

                df["source"] = "CSV"

                with connect() as con:

                    df[[
                        "date",
                        "league",
                        "home_team",
                        "away_team",
                        "home_goals",
                        "away_goals",
                        "home_corners",
                        "away_corners",
                        "source"
                    ]].to_sql(
                        "matches",
                        con,
                        if_exists="append",
                        index=False
                    )

                st.success(
                    f"{len(df)} maç kaydedildi."
                )

                st.rerun()

        except Exception as error:

            st.error(
                f"Dosya okunamadı: {error}"
            )

    sample = pd.DataFrame({

        "date": ["2026-08-15"],

        "league": ["Premier League"],

        "home_team": ["Örnek Takım A"],

        "away_team": ["Örnek Takım B"],

        "home_goals": [2],

        "away_goals": [1],

        "home_corners": [6],

        "away_corners": [4]

    })

    st.download_button(

        "Örnek CSV indir",

        data=sample.to_csv(
            index=False
        ).encode("utf-8"),

        file_name="sample_matches.csv",

        mime="text/csv"
    )


# MAÇ ANALİZİ

elif page == "Maç Analizi":

    st.subheader(
        "Maç olasılığı hesapla"
    )

    completed = (
        data.dropna(
            subset=[
                "home_goals",
                "away_goals"
            ]
        )
        if not data.empty
        else data
    )

    if completed.empty:

        st.warning(
            "Önce tamamlanmış maç verisi yüklemelisiniz."
        )

    else:

        league = st.selectbox(
            "Lig",
            sorted(
                completed["league"].dropna().unique()
            )
        )

        ld = completed[
            completed["league"] == league
        ]

        teams = sorted(
            set(ld["home_team"].dropna())
            |
            set(ld["away_team"].dropna())
        )

        if len(teams) < 2:

            st.warning(
                "Bu ligde analiz için yeterli takım yok."
            )

        else:

            home = st.selectbox(
                "Ev sahibi",
                teams
            )

            away = st.selectbox(
                "Deplasman",
                [
                    team
                    for team in teams
                    if team != home
                ]
            )

            if st.button(
                "Olasılıkları hesapla",
                type="primary"
            ):

                try:

                    result = match_probabilities(
                        ld,
                        home,
                        away
                    )

                    st.write(
                        "Geçmiş gol verilerinden hesaplanan "
                        "yaklaşık olasılıklar:"
                    )

                    cols = st.columns(3)

                    cols[0].metric(
                        "Ev sahibi kazanır",
                        f'{result["home_win"]:.1%}'
                    )

                    cols[1].metric(
                        "Beraberlik",
                        f'{result["draw"]:.1%}'
                    )

                    cols[2].metric(
                        "Deplasman kazanır",
                        f'{result["away_win"]:.1%}'
                    )

                    st.write(
                        f'2,5 Üst: **{result["over_25"]:.1%}**'
                    )

                    st.write(
                        f'Karşılıklı gol: **{result["btts"]:.1%}**'
                    )

                    st.subheader(
                        "Modelin kullandığı ek değerler"
                    )

                    detail_cols = st.columns(2)

                    detail_cols[0].metric(
                        "Ev sahibi beklenen gol (λ)",
                        f'{result["lambda_home"]:.2f}'
                    )

                    detail_cols[1].metric(
                        "Deplasman beklenen gol (λ)",
                        f'{result["lambda_away"]:.2f}'
                    )

                    home_sample = ld[
                        ld["home_team"] == home
                    ]

                    away_sample = ld[
                        ld["away_team"] == away
                    ]

                    st.write(
                        f"**Veri örneklemi:** {home} için "
                        f"{len(home_sample)} iç saha maçı; "
                        f"{away} için {len(away_sample)} deplasman maçı."
                    )

                    if (
                        len(home_sample) < 5
                        or len(away_sample) < 5
                    ):

                        st.warning(
                            "Takımlardan en az biri için 5'ten az "
                            "maç verisi var. Olasılıklar oynak olabilir."
                        )

                    st.caption(
                        "Aktif tahmin modeli: k=20 örneklem "
                        "dengeli Poisson modeli. Bu model geçmiş "
                        "gol ortalamalarına dayanır; kesin sonuç "
                        "veya garanti tahmin değildir."
                    )

                except Exception as error:

                    st.error(
                        f"Analiz yapılamadı: {error}"
                    )


# VERİ KAYITLARI

elif page == "Veri Kayıtları":

    st.subheader(
        "Kayıtlı maçlar"
    )

    if data.empty:

        st.info(
            "Henüz kayıt yok."
        )

    else:

        st.dataframe(
            data,
            use_container_width=True,
            hide_index=True
        )


# BAŞARI TESTİ

elif page == "Başarı Testi":

    st.subheader(
        "Eski ve yeni model başarı karşılaştırması"
    )

    st.write(
        "Eski model (k=0) ve yeni model (k=20), "
        "aynı geçmiş maçlarda ve aynı referans tahminiyle "
        "karşılaştırılır."
    )

    st.info(
        "Brier Score ve Log Loss için düşük değer daha iyidir. "
        "Testte her maç yalnızca kendisinden önceki tarihli "
        "verilerle tahmin edilir."
    )

    st.write(
        f"**Eski model:** {MODEL_OLD_NAME}  \n"
        f"**Yeni model:** {MODEL_NEW_NAME}  \n"
        f"**Minimum geçmiş örneklem:** Ev sahibinin 5 iç saha "
        f"ve deplasman takımının 5 deplasman maçı."
    )

    if st.button(
        "İki modeli karşılaştır",
        type="primary"
    ):

        basari_testini_goster(data)
