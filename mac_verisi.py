"""6 ligin maçlarını football-data.org'dan çeker, SQLite'a kaydeder,
takım istatistiklerini gösterir. Ek kütüphane gerekmez (Python 3.8+).

Kurulum:
  1) football-data.org sitesinden ücretsiz API anahtarı alın.
  2) Windows (PowerShell):  $env:FOOTBALL_API_KEY="anahtarınız"
     Mac/Linux:             export FOOTBALL_API_KEY="anahtarınız"
  3) python mac_verisi.py
"""
import json
import os
import sqlite3
import sys
import time
import urllib.error
import urllib.request

LIGLER = {
    "PL": "İngiltere", "BL1": "Almanya", "FL1": "Fransa",
    "PPL": "Portekiz", "SA": "İtalya", "PD": "İspanya",
}


def cek(kod, anahtar):
    istek = urllib.request.Request(
        f"https://api.football-data.org/v4/competitions/{kod}/matches",
        headers={"X-Auth-Token": anahtar},
    )
    with urllib.request.urlopen(istek, timeout=30) as yanit:
        return json.load(yanit)["matches"]


def kaydet(db, kod, maclar):
    for m in maclar:
        skor = m["score"]["fullTime"]
        db.execute(
            "INSERT OR REPLACE INTO mac VALUES (?,?,?,?,?,?,?,?)",
            (m["id"], kod, m["utcDate"], m["status"],
             m["homeTeam"]["name"], m["awayTeam"]["name"],
             skor["home"], skor["away"]),
        )
    db.commit()


def istatistik(db, kod):
    """Takım başına: oynanan, G, B, M, atılan, yenilen."""
    tablo = {}
    sorgu = ("SELECT ev, dep, ev_gol, dep_gol FROM mac "
             "WHERE lig=? AND durum='FINISHED' AND ev_gol IS NOT NULL")
    for ev, dep, eg, dg in db.execute(sorgu, (kod,)):
        for takim, atilan, yenilen in ((ev, eg, dg), (dep, dg, eg)):
            t = tablo.setdefault(takim, [0, 0, 0, 0, 0, 0])
            t[0] += 1
            t[1 if atilan > yenilen else 2 if atilan == yenilen else 3] += 1
            t[4] += atilan
            t[5] += yenilen
    return tablo


def main():
    anahtar = os.environ.get("FOOTBALL_API_KEY")
    if not anahtar:
        sys.exit("Önce FOOTBALL_API_KEY ortam değişkenini ayarlayın.")

    db = sqlite3.connect("maclar.db")
    db.execute("CREATE TABLE IF NOT EXISTS mac (id INTEGER PRIMARY KEY, lig TEXT, "
               "tarih TEXT, durum TEXT, ev TEXT, dep TEXT, "
               "ev_gol INTEGER, dep_gol INTEGER)")

    for kod, ulke in LIGLER.items():
        try:
            kaydet(db, kod, cek(kod, anahtar))
        except (urllib.error.URLError, TimeoutError) as hata:
            print(f"{ulke}: veri alınamadı ({hata})")
            continue

        print(f"\n=== {ulke} ===")
        print(f"{'Takım':32} O  G  B  M  AG YG")
        sirali = sorted(istatistik(db, kod).items(),
                        key=lambda x: (3 * x[1][1] + x[1][2], x[1][4] - x[1][5]),
                        reverse=True)
        for takim, degerler in sirali:
            print(f"{takim[:32]:32}", " ".join(f"{d:<2}" for d in degerler))
        time.sleep(7)  # ücretsiz planın istek sınırını aşmamak için


if __name__ == "__main__":
    main()
