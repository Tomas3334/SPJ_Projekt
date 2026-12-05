# GND Subject Finder

Webová aplikácia odporúča päť predmetových hesiel GND z názvu a abstraktu knihy
v angličtine alebo nemčine. Názvy hesiel sa zobrazujú v podobe zo slovníka GND
s odkazom na príslušný záznam. Rozhranie obsahuje ukážkový vstup v oboch jazykoch.

Aplikácia používa vyhodnotený hybrid e5 + TF-IDF s váhami 0,50 a 0,50.
Pre e5 používa 200 susedov a exponent 64, pre TF-IDF 300 susedov a exponent 3.
Index tvorí všetkých 37 397 záznamov z množín train a dev kolekcie
`tib-core-subjects`, teda rovnaký index ako pri finálnom vyhodnotení. Zadávajú sa
knihy, pričom index zahŕňa aj ostatné typy dokumentov zo súboru. Testovacia
množina sa pri príprave indexu nepoužíva.

## Lokálne spustenie

V termináli v koreňovom priečinku projektu aktivujte existujúce prostredie:

```bash
source .venv/bin/activate
python -m pip install -r requirements-app.txt
python download_data.py
python app.py --prepare
python app.py
```

Otvorte [localhost:8080](http://127.0.0.1:8080). Príkaz `--prepare` pripraví index
a vypíše odporúčania pre oba ukážkové vstupy. Ak `runs/cache` už obsahuje e5
embeddingy pre index `train+dev` z finálneho testu, znova sa použijú. Pri prázdnej
cache treba index e5 vypočítať raz vopred. Model a vektorový index sa pri prvom
platnom dopyte načítajú do pamäte a potom sa zdieľajú medzi požiadavkami.
TF-IDF index sa pri novom procese zostaví z dát.

## Príprava nasadenia

Na serveri zopakujte prípravu dát a indexu a pri reštarte zachovajte cache.
Cesty je možné nastaviť premennými `SPJ_DATA_ROOT` a `SPJ_CACHE_DIR`.
Pre stabilnú reprodukciu použite rovnakú verziu dát, nastavenia a verzie
balíkov z overeného prostredia. Verzie nainštalovaných balíkov možno zaznamenať
pomocou `python -m pip freeze`.

Produkčný proces na Linuxe možno spustiť z koreňového priečinka projektu:

```bash
python -m gunicorn --bind 0.0.0.0:8080 --workers 1 --threads 2 --timeout 180 app:app
```

Pri verejnom nasadení nasmerujte HTTPS adresu hostingu na tento port. Po štarte
overte predikciu pre obe ukážky. Aplikačný formulár nezapisuje názvy ani
abstrakty do súborov a výstup sa vypočíta pre každý odoslaný formulár.

Pre používateľské overenie zaznamenajte jazyk použitej knihy, zrozumiteľnosť
výstupu a spätnú väzbu na konkrétne návrhy. Opíšte, čo bolo na základe tejto
spätnej väzby upravené, a nechajte používateľov upravenú verziu skúsiť znova.
