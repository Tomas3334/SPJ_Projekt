# SPJ – druhá etapa

## Výskumné otázky

1. Zvýši spojenie lexikálnych a sémantických kandidátov priemernú úplnosť (avgR) oproti samostatným baseline?
2. Zlepší lokálny model Recall@5 pri rovnakej množine 50 kandidátov? Ako sa pritom zmení F1@5, avgR a čas spracovania?
3. Ako sa prínos líši pri nemeckých a anglických záznamoch a medzi typmi dokumentov?

V prvej etape dosiahol kNN s multilingual-e5-base na oficiálnom teste avgR 0,6371 a Recall@5 0,4837. TF-IDF dosiahol avgR 0,6270 a Recall@5 0,4808. V jazykovej tabuľke bol e5 úspešnejší v nemčine (0,4943 oproti 0,4699), kým TF-IDF bol úspešnejší v angličtine (0,4637 oproti 0,4255). Tieto výsledky motivujú overenie, či sa poradia oboch metód dopĺňajú.

## Vlastné riešenie

Každý baseline dodá najviac 50 unikátnych kódov GND. Zjednotenie oboch zoznamov sa zoradí váženou fúziou Reciprocal Rank Fusion. Pre heslo na pozícii (r) pripočítame (w/(60+r)) zo sémantického poradia a ((1-w)/(60+r)) z lexikálneho. Chýbajúce heslo prispieva z daného zoznamu nulou. Pri rovnakom skóre rozhoduje kód GND. Fúzia pracuje s pozíciami, takže nemusíme kalibrovať rozdielne skóre e5 a TF-IDF. Na dev sa pre (w) skúšajú hodnoty 0,25, 0,50 a 0,75. Porovnáva sa spoločná váha a samostatná váha pre nemčinu a angličtinu. Váhy sa vyberajú podľa avgR s rovnakým vážením skupín typ × jazyk ako v hodnotení. Pri zhode uprednostníme spoločnú váhu.

Lokálny model v Ollama dostane názov a abstrakt dokumentu a prvých 20 alebo 50 kandidátov s názvami a vybranými synonymami zo slovníka GND. Vráti zoradené poradové čísla až desiatich odporúčaných hesiel. Tie sa presunú na začiatok a zvyšné heslá si zachovajú vzájomné poradie. Kód kontroluje rozsah čísiel, počet a duplicity. Pri neplatnom alebo prázdnom výstupe použije pôvodné poradie a uloží dôvod. Kandidát bez záznamu v slovníku sa neposiela modelu, v rebríčku však zostáva. Pri chybe spojenia sa beh ukončí a úspešné odpovede sa pri opakovaní použijú z cache. Porovnanie Recall@50 hybridu a rerankingu slúži ako kontrola zachovania kandidátov.

## Spustenie

Skopírujte obsah balíka do koreňa repozitára prvej etapy. Nainštalujte závislosti a dáta podľa pôvodného README. Všetky príkazy spúšťajte v koreňovom priečinku projektu.

### 1. Predikcie oboch baseline na dev

```bash
python download_data.py
python run_baseline.py --split dev --method knn --encoder dense --k-neighbors 200 --power 64
python run_baseline.py --split dev --method knn --encoder tfidf --k-neighbors 300 --power 3
```

Ak už máte úplné priečinky `runs` z prvého behu s rovnakými parametrami, použite ich. Priložený priečinok `results` obsahoval súhrnné metriky, takže pre fúziu treba vytvoriť predikcie pre každý záznam. Dáta používa skript z commitu `098c35752392f13e2131911ec8aa2d8c1e895e00`.

### 2. Ladenie hybridu na dev

```bash
python run_stage2.py --split dev --out-dir runs/stage2_dev_hybrid
```

`fusion_dev_grid.csv` ukáže výsledky jednotlivých váh. Vybraná konfigurácia je v `frozen_config.json`. Tento krok môžete preskočiť, ak rovno spustíte ladenie s Ollama.

### 3. Ladenie rerankingu na dev

Spustite lokálnu Ollama. Ako počiatočný viacjazyčný model použite uvedený Qwen s 3 miliardami parametrov. Najprv si overte latenciu a pamäť na krátkom pilote so 2 záznamami na skupinu a samostatným výstupným adresárom. Model a rozsah finálneho testu určte pred meraním testovacích výsledkov.

```bash
ollama pull qwen2.5:3b
python run_stage2.py --split dev --out-dir runs/stage2_dev_llm --llm-model qwen2.5:3b --shortlists 20 50 --llm-per-group 25
```

Príkaz vykoná fúziu nad celým dev a varianty LLM nad tou istou náhodnou vzorkou z každej skupiny typ × jazyk. Počet kandidátov vyberie podľa Recall@5, pri zhode podľa F1@5 a potom podľa menšieho počtu kandidátov. Pilot slúži na odhad času a kontrolu formátu. Pre prezentáciu uveďte veľkosť vzorky, model vrátane digestu, verziu Ollama, použité zariadenie, počet preusporiadaných záznamov a počty návratov k pôvodnému poradiu. Pri opakovanom behu použite nový názov výstupného priečinka. Na meranie času bez cache použite nové pracovné prostredie s lokálnou kópiou baseline behu a prázdnou LLM cache.

### 4. Finálne porovnanie

```bash
python run_baseline.py --split test --method knn --encoder dense --k-neighbors 200 --power 64
python run_baseline.py --split test --method knn --encoder tfidf --k-neighbors 300 --power 3
python run_stage2.py --split test --out-dir runs/stage2_test --config runs/stage2_dev_llm/frozen_config.json
```

Na teste zostáva index train + dev. Hybrid sa vyhodnotí na všetkých 4 910 testovacích záznamoch. Ak pilot ukáže, že je LLM beh príliš pomalý, vopred určte pevný limit na skupinu, napríklad `--llm-per-group 50` (najviac 500 záznamov). Výsledky LLM aj všetkých jeho porovnaní potom citujte zo spoločnej vzorky v `llm_comparison/comparison.csv`. Uložte zoznam jej ID. Pre finálny beh samotného hybridu použite konfiguráciu z kroku 2.

## Čo uviesť v správe

| Časť | Výstup | Interpretácia |
|---|---|---|
| Hybrid oproti obom baseline | `comparison.csv`, `bootstrap.json` | Primárne avgR. Uveďte absolútny rozdiel aj 95 % interval spoľahlivosti. |
| Zdroj obmedzenia | `candidate_coverage.json` | Úplnosť zjednotenia oboch zoznamov meria dostupnosť tagov pred orezaním. Oracle Recall@5 meria maximum pri dokonalom poradí v pevnej hybridnej päťdesiatke. |
| Prínos LLM | `llm_comparison/comparison.csv`, `llm_comparison/bootstrap.json` | Primárne Recall@5 oproti hybridu. F1@5, avgR a porovnanie s e5 dopĺňajú výsledok. |
| Ablácia počtu kandidátov | `llm_comparison/comparison.csv` z dev | Porovnajte 20 a 50 pri rovnakých záznamoch, modeli a prompte. |
| Rozdiely medzi skupinami | `metrics_type_lang.csv`, `metrics_language.csv`, `metrics_type.csv` | Pri každom výsledku uveďte počet záznamov. Malé skupiny môžu mať vysokú neistotu. |
| Praktická cena rerankingu | `llm_comparison/diagnostics.json` | Uveďte čas vrátane podmienok cache a počet neplatných alebo prázdnych odpovedí. |

Párový bootstrap pre Recall@5 a avgR opakovane žrebuje tie isté dokumenty pre oba varianty v rámci každej skupiny typ × jazyk. Výsledný rozdiel je makropriemer skupín. Interval obsahujúci nulu znamená, že dané meranie neposkytuje jednoznačný dôkaz o zlepšení. Pri interpretácii uveďte aj veľkosť efektu. Rozdiel v Recall@50 medzi hybridom a LLM by pri rovnakých záznamoch znamenal chybu v experimente.

Rozoberte možné dôvody výsledku. Chýbajúce heslo medzi kandidátmi je problém vyhľadávania, kým relevantné heslo mimo top 5 je problém zoradenia. Posúďte aj príliš všeobecné návrhy, jazykový nesúlad a vhodné heslá chýbajúce v referencii. Medzi ďalšie obmedzenia patria orezanie abstraktu, možné podobné záznamy v indexe a teste, konkrétny výber lokálneho modelu a latencia.

### Voliteľná nadštandardná analýza

Ak máte čas na bonus, ešte pred anotáciou zapíšte pravidlá pre kategórie: chýbajúci kandidát, relevantný kandidát mimo top 5, príliš všeobecné alebo špecifické heslo, jazykový alebo terminologický nesúlad, relevantné heslo mimo referencie, nerelevantné heslo a nejednoznačný prípad. Určte jednotku anotácie a prioritu pri prekrývaní kategórií. Vyžrebujte napríklad 100 dokumentov s chybou z dev, s rozdelením podľa typu a jazyka. Dvaja členovia nech nezávisle posúdia rovnaké položky bez označenia systému. Zverejnite pravidlá, počet prípadov v kategóriách, percentuálnu zhodu, Cohenovo κ a vysvetlenie nezhôd. Podľa najčastejšej riešiteľnej chyby navrhnite konkrétnu zmenu a jej účinok overte na vopred vyhradených dokumentoch, ktoré nevstúpili do analýzy ani ladenia. V správach odlíšte túto nadstavbu od základnej analýzy chýb a ablačného experimentu.

## Stav overenia

TF-IDF baseline bol znovu spustený na oficiálnom dev splite. Pri 5 354 záznamoch sa reprodukovali hodnoty avgR 0,5958, Recall@5 0,4565 a F1@5 0,2582. Tok fúzie, preusporiadania, validácie odpovede, cache a bootstrapu bol overený aj na umelých dátach s testovacou náhradou Ollama. Prínos fúzie a LLM treba vyčísliť po spustení skutočných modelov. Pri odovzdaní aktualizujte záznam o použití AI podľa toho, čo tím využil a overil.

Ollama dokumentácia k formátu odpovedí a vybranému modelu. [Structured Outputs](https://docs.ollama.com/capabilities/structured-outputs) · [Qwen2.5 3B](https://ollama.com/library/qwen2.5:3b)
