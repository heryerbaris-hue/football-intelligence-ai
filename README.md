# FOOTBALL INTELLIGENCE AI — başlangıç paketi

Bu proje, ücretsiz kaynaklarla geliştirilecek futbol istatistik ve tahmin panelinin başlangıç iskeletidir.

## İlk sürümde
- Lig ve maç kayıtları için SQLite veritabanı
- CSV ile veri içe aktarma
- Basit takım/maç istatistikleri
- Poisson tabanlı 1X2 ve gol olasılıkları
- Streamlit web paneli

## Bilinmesi gerekenler
- Ücretsiz veri kaynakları bütün liglerde xG, korner, kadro ve canlı maç verisini garanti etmez.
- Telegram bildirimleri ve otomatik veri çekme, veri kaynağı netleştirildikten sonra eklenecek.
- Tahminler garanti değildir; ilk aşamada gerçek para ile kullanım yerine geçmiş veri testi yapılmalıdır.

## Kurulum
1. Python 3.11 veya üzerini kurun.
2. Terminali proje klasöründe açın.
3. `pip install -r requirements.txt`
4. `streamlit run app.py`

## CSV biçimi
`sample_matches.csv` dosyasındaki sütunları örnek alın. Tarihler YYYY-MM-DD olmalıdır.
