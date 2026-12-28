import sqlite3
from pathlib import Path
import pandas as pd
import streamlit as st
from model import match_probabilities

DB = Path("football_ai.sqlite3")

st.set_page_config(page_title="FOOTBALL INTELLIGENCE AI", page_icon="⚽", layout="wide")

def connect():
    return sqlite3.connect(DB)

def init_db():
    with connect() as con:
        con.execute('''CREATE TABLE IF NOT EXISTS matches (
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
        )''')

init_db()

st.title("⚽ FOOTBALL INTELLIGENCE AI")
st.caption("Ücretsiz başlangıç sürümü • İstatistik, olasılık ve tahmin arşivi")

leagues = [
    "Premier League", "Bundesliga", "La Liga", "Serie A",
    "Ligue 1", "Primeira Liga", "UEFA Champions League"
]

with st.sidebar:
    st.header("Kontrol paneli")
    page = st.radio("Bölüm", ["Genel Bakış", "Veri Yükle", "Maç Analizi", "Veri Kayıtları"])
    st.divider()
    st.caption("Henüz canlı veri bağlantısı etkin değil.")

with connect() as con:
    data = pd.read_sql_query("SELECT * FROM matches ORDER BY date DESC", con)

if page == "Genel Bakış":
    c1, c2, c3 = st.columns(3)
    c1.metric("Kayıtlı maç", len(data))
    c2.metric("Lig sayısı", data["league"].nunique() if not data.empty else 0)
    c3.metric("Veri durumu", "CSV / yerel")
    st.info("Başlamak için Veri Yükle bölümünden geçmiş maç verisi içeren CSV dosyası yükleyin.")
    st.subheader("Takip edilen ligler")
    st.write(", ".join(leagues))
    if not data.empty:
        st.subheader("Son eklenen maçlar")
        st.dataframe(data.head(20), use_container_width=True, hide_index=True)

elif page == "Veri Yükle":
    st.subheader("Geçmiş maç verisi içe aktar")
    st.write("CSV dosyası şu sütunları içermelidir: date, league, home_team, away_team, home_goals, away_goals. Korner sütunları isteğe bağlıdır.")
    uploaded = st.file_uploader("CSV dosyası seç", type=["csv"])
    if uploaded:
        try:
            df = pd.read_csv(uploaded)
            required = {"date", "league", "home_team", "away_team", "home_goals", "away_goals"}
            missing = required - set(df.columns)
            if missing:
                st.error("Eksik sütunlar: " + ", ".join(sorted(missing)))
            else:
                df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
                df = df.dropna(subset=["date", "league", "home_team", "away_team", "home_goals", "away_goals"])
                for col in ["home_corners", "away_corners"]:
                    if col not in df.columns:
                        df[col] = None
                with connect() as con:
                    df[["date","league","home_team","away_team","home_goals","away_goals","home_corners","away_corners"]].to_sql("matches", con, if_exists="append", index=False)
                st.success(f"{len(df)} maç kaydedildi.")
        except Exception as e:
            st.error(f"Dosya okunamadı: {e}")
    st.download_button("Örnek CSV indir", data=Path("sample_matches.csv").read_bytes(), file_name="sample_matches.csv", mime="text/csv")

elif page == "Maç Analizi":
    st.subheader("Maç olasılığı hesapla")
    if data.empty:
        st.warning("Önce geçmiş maç verisi yüklemelisiniz.")
    else:
        league = st.selectbox("Lig", sorted(data["league"].dropna().unique()))
        ld = data[data["league"] == league]
        teams = sorted(set(ld["home_team"].dropna()) | set(ld["away_team"].dropna()))
        home = st.selectbox("Ev sahibi", teams)
        away = st.selectbox("Deplasman", [t for t in teams if t != home])
        if st.button("Olasılıkları hesapla", type="primary"):
            result = match_probabilities(ld, home, away)
            st.write("Modelin geçmiş gol verilerinden hesapladığı yaklaşık olasılıklar:")
            cols = st.columns(3)
            cols[0].metric("Ev sahibi kazanır", f'{result["home_win"]:.1%}')
            cols[1].metric("Beraberlik", f'{result["draw"]:.1%}')
            cols[2].metric("Deplasman kazanır", f'{result["away_win"]:.1%}')
            st.write(f'2,5 Üst: **{result["over_25"]:.1%}**')
            st.write(f'Karşılıklı gol: **{result["btts"]:.1%}**')
            st.caption("Bu ilk sürümde kadro, sakatlık, xG, oran ve canlı maç bilgileri kullanılmaz.")

elif page == "Veri Kayıtları":
    st.subheader("Kayıtlı maçlar")
    if data.empty:
        st.info("Henüz kayıt yok.")
    else:
        st.dataframe(data, use_container_width=True, hide_index=True)
