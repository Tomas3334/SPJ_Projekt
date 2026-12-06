# SPJ – druhá etapa: hybridné vyhľadávanie a preusporiadanie pomocou LLM

Druhá etapa rozširuje kNN baseline z prvej etapy (pozri [README.md](README.md)) o dva kroky:

1. **Hybrid:** spojenie kandidátov zo sémantického kNN (multilingual-e5-base) a lexikálneho kNN (TF-IDF).
2. **Preusporiadanie lokálnym LLM:** model qwen2.5:3b cez Ollama zoradí prvých kandidátov hybridu nanovo.

**Hlavný výsledok:** hybrid na oficiálnom teste štatisticky významne prekonal oba baseline. Zlepšenie oproti e5 je +2,1 b. v avgR a +2,4 b. v Recall@5. Preusporiadanie pomocou LLM naopak Recall@5 štatisticky významne zhoršilo (−7,1 b.). Výsledným systémom 2. etapy je preto hybrid bez LLM.

## 1. Výskumné otázky

1. Zvýši spojenie lexikálnych a sémantických kandidátov priemernú úplnosť (avgR) oproti samostatným baseline?
2. Zlepší lokálny LLM Recall@5 pri rovnakej množine kandidátov? Ako sa pritom zmení F1@5, avgR a čas spracovania?
3. Ako sa prínos líši pri nemeckých a anglických záznamoch a medzi typmi dokumentov?

**Motivácia.** V prvej etape dosiahol kNN s multilingual-e5-base na teste avgR 0,6371 a kNN s TF-IDF 0,6270. Model e5 bol lepší pri nemeckých záznamoch (R@5 0,494 oproti 0,470) a TF-IDF pri anglických (0,464 oproti 0,426). Oba prístupy sa teda dopĺňajú. Navyše medzi 50 kandidátmi baseline bolo približne 70 % referenčných hesiel, no v top 5 len okolo 48 %. Zostával tak priestor na lepšie zoradenie.

## 2. Metóda

### 2.1 Hybrid (vážené Reciprocal Rank Fusion)

Každý baseline dodá najviac 50 unikátnych kódov GND. Zjednotenie oboch zoznamov sa zoradí váženou fúziou RRF ([src/fusion.py](src/fusion.py)):

```
skóre(heslo) = w / (60 + poradie_e5) + (1 − w) / (60 + poradie_TF-IDF)
```

- Heslo, ktoré v jednom zozname chýba, z neho prispieva nulou.
- Pri rovnakom skóre rozhoduje kód GND, takže poradie je deterministické.
- Výsledkom je 50 hesiel s najvyšším skóre.
- Fúzia pracuje iba s pozíciami. Netreba teda kalibrovať rozdielne škály skóre e5 a TF-IDF.

Na dev sa skúšali váhy w ∈ {0,25; 0,50; 0,75}. Porovnávala sa aj samostatná váha pre nemčinu a angličtinu. Kritériom bolo avgR s rovnakým vážením skupín typ × jazyk ako v oficiálnom hodnotení. Pri zhode sa uprednostní spoločná váha.

### 2.2 Preusporiadanie pomocou LLM

Implementácia je v [src/llm_rerank.py](src/llm_rerank.py):

- Model **qwen2.5:3b** (Ollama, lokálne, bez dolaďovania) dostane názov, abstrakt a jazyk dokumentu.
- K tomu dostane prvých *N* kandidátov hybridu (N = 20 alebo 50). Každý kandidát má názov a najviac 5 synoným zo slovníka GND.
- Názov sa skracuje na 500 znakov, abstrakt na 2 200 znakov a text hesla na 240 znakov.
- Systémový prompt je v [src/llm_rerank.py:12](src/llm_rerank.py#L12). Model vráti JSON s poradovými číslami najviac desiatich najvhodnejších kandidátov. Formát odpovede je vynútený JSON schémou (Ollama structured outputs).
- Nastavenia: `temperature 0`, `seed 2026`, `num_ctx 8192`, `num_predict 128`.
- Vybrané heslá sa presunú na začiatok zoznamu a ostatné si zachovajú pôvodné vzájomné poradie. Množina 50 hesiel sa preto nemení, takže Recall@50 LLM a hybridu musí byť rovnaký. Slúži to ako kontrola správnosti experimentu.
- Kód kontroluje rozsah čísiel, ich počet, duplicity a orezanie odpovede. Pri neplatnom výstupe ponechá pôvodné poradie a zaznamená stav `invalid_output`.
- Odpovede sa ukladajú do cache, ktorej kľúč zahŕňa verziu Ollama, digest modelu a celý požiadavok.

## 3. Experimentálny postup

| Krok | Dáta | Čo sa robí |
|---|---|---|
| Baseline | index train → dopyty dev; index train+dev → dopyty test | kNN e5 (k = 200, p = 64) a kNN TF-IDF (k = 300, p = 3), parametre z 1. etapy |
| Ladenie fúzie | celý dev (5 354) | výber váhy w |
| Ladenie LLM | dev, náhodná vzorka 25 záznamov z každej skupiny typ × jazyk (226 záznamov, seed 2026) | porovnanie 20 a 50 kandidátov (ablácia), výber podľa Recall@5 |
| Zmrazenie | – | `frozen_config.json`: w, počet kandidátov, model, digest modelu, verzia Ollama |
| Test | celý oficiálny test (4 910) | hybrid aj LLM sa vyhodnotia **raz**, so zmrazenou konfiguráciou |

- **Metriky:** sú rovnaké ako v 1. etape a v oficiálnom skripte: P/R/F1@k pre k = 5…50 a hlavná metrika avgR. Celkový výsledok je makropriemer skupín typ × jazyk.
- **Štatistická významnosť:** párový bootstrap s 2 000 opakovaniami. Tie isté dokumenty sa žrebujú pre oba porovnávané varianty, a to v rámci každej skupiny typ × jazyk. Rozdiel je makropriemer skupín. Za preukázaný rozdiel sa považuje 95 % interval, ktorý neobsahuje nulu.
- **Kontrola testu:** pri teste skript overí, že digest modelu a verzia Ollama sú rovnaké ako pri ladení na dev.

## 4. Výsledky

### 4.1 Ladenie fúzie na dev (celý dev, n = 5 354)

| Variant | avgR | R@5 | F1@5 | R@50 |
|---|---|---|---|---|
| kNN e5 | 0,6085 | 0,4705 | 0,2649 | 0,6692 |
| kNN TF-IDF | 0,5959 | 0,4565 | 0,2582 | 0,6602 |
| RRF w = 0,25 | 0,6079 | 0,4755 | 0,2676 | 0,6602 |
| **RRF w = 0,50** | **0,6243** | **0,4815** | **0,2713** | **0,6957** |
| RRF w = 0,75 | 0,6162 | 0,4788 | 0,2694 | 0,6692 |

- Najlepšia bola rovnaká váha oboch zdrojov, w = 0,50.
- Samostatné ladenie pre jazyky vybralo pre nemčinu aj angličtinu tiež 0,50, takže nič nezmenilo. Zmrazená bola spoločná váha 0,50.
- Pri w = 0,25 a 0,75 je R@50 zhodné s R@50 jedného zo vstupov. Pri nerovnomernej váhe totiž prvých 50 miest obsadí takmer výlučne silnejší zoznam.

### 4.2 Ablácia počtu kandidátov pre LLM na dev (vzorka n = 226)

| Variant | avgR | P@5 | R@5 | F1@5 | R@10 | R@20 | R@50 |
|---|---|---|---|---|---|---|---|
| kNN e5 | 0,6192 | 0,188 | 0,4646 | 0,2642 | 0,5503 | 0,6143 | 0,6845 |
| hybrid | **0,6380** | **0,198** | **0,4878** | **0,2780** | **0,5687** | 0,6237 | 0,7086 |
| hybrid + LLM, 20 kandidátov | 0,6299 | 0,166 | 0,4118 | 0,2342 | 0,5646 | 0,6237 | 0,7086 |
| hybrid + LLM, 50 kandidátov | 0,6273 | 0,152 | 0,3621 | 0,2122 | 0,5447 | **0,6422** | 0,7086 |

- Oba varianty LLM zhoršili Recall@5 oproti hybridu. Variant s 50 kandidátmi bol horší.
- Pravidlo výberu počtu kandidátov, stanovené vopred, zvolilo 20. Do testu teda išiel variant s 20 kandidátmi.
- Recall@50 je vo všetkých troch radoch rovnaký. Preusporiadanie teda nestratilo ani nepridalo kandidátov.

### 4.3 Finálne porovnanie na teste (n = 4 910)

| Variant | avgR | P@5 | R@5 | F1@5 | R@10 | R@20 | R@50 |
|---|---|---|---|---|---|---|---|
| kNN e5 (baseline) | 0,6371 | 0,1969 | 0,4837 | 0,2767 | 0,5642 | 0,6307 | 0,7041 |
| kNN TF-IDF | 0,6273 | 0,1951 | 0,4790 | 0,2740 | 0,5528 | 0,6215 | 0,6959 |
| **hybrid (RRF, w = 0,5)** | **0,6582** | **0,2059** | **0,5081** | **0,2899** | 0,5754 | **0,6471** | **0,7271** |
| hybrid + LLM (qwen2.5:3b, 20) | 0,6532 | 0,1752 | 0,4366 | 0,2467 | **0,5817** | **0,6471** | **0,7271** |

Párový bootstrap (rozdiel = druhý variant mínus prvý, 95 % interval):

| Porovnanie | Δ R@5 | 95 % interval | Δ avgR | 95 % interval |
|---|---|---|---|---|
| e5 → hybrid | +0,0244 | [+0,0128; +0,0379] | +0,0212 | [+0,0158; +0,0273] |
| TF-IDF → hybrid | +0,0291 | [+0,0163; +0,0438] | +0,0309 | [+0,0242; +0,0380] |
| hybrid → hybrid + LLM | −0,0714 | [−0,0966; −0,0475] | −0,0050 | [−0,0084; −0,0014] |
| e5 → hybrid + LLM | −0,0470 | [−0,0737; −0,0205] | +0,0162 | [+0,0097; +0,0232] |

S avgR 0,658 by sa hybrid v rebríčku SemEval-2025 pre tib-core umiestnil tesne za víťazným RUC Team (0,66).

### 4.4 Výsledky podľa jazyka (test, oficiálna úroveň „Language“)

| Variant | R@5 de (n = 2 126) | R@5 en (n = 2 784) | avgR de | avgR en |
|---|---|---|---|---|
| kNN e5 | 0,494 | 0,425 | 0,639 | 0,598 |
| kNN TF-IDF | 0,469 | **0,464** | 0,604 | 0,624 |
| hybrid | **0,501** | 0,461 | 0,650 | **0,637** |
| hybrid + LLM | 0,500 | 0,411 | **0,654** | 0,633 |

**Počet záznamov, kde LLM zmenil počet správnych hesiel v top 5 oproti hybridu:**

| Jazyk | zlepšil | zhoršil |
|---|---|---|
| nemčina | 275 | 279 |
| angličtina | 353 | 588 |
| spolu (4 910) | 628 | 867 |

Pri ostatných 3 415 záznamoch sa počet správnych hesiel v top 5 nezmenil.

### 4.5 Výsledky podľa typu dokumentu (test, R@5, oficiálna úroveň „Type“)

| Typ | n | e5 | TF-IDF | hybrid | hybrid + LLM |
|---|---|---|---|---|---|
| Book | 3 397 | 0,479 | 0,495 | **0,506** | 0,479 |
| Thesis | 870 | 0,346 | 0,350 | **0,360** | 0,344 |
| Conference | 424 | 0,456 | 0,466 | **0,469** | 0,439 |
| Report | 185 | 0,462 | 0,435 | **0,476** | 0,442 |
| Article | 34 | 0,787 | 0,772 | **0,875** | 0,441 |

Skupina Article má iba 34 záznamov, takže jej výsledky sú veľmi neisté.

### 4.6 Kde sa strácajú referenčné heslá (test, hybrid)

Súbor `candidate_coverage.json` uvádza dve hodnoty, obe ako makropriemer skupín typ × jazyk:
- **Zjednotenie kandidátov:** v zjednotení oboch zoznamov po 50 je 0,757 referenčných hesiel.
- **Oracle R@5:** pri dokonalom zoradení pevnej hybridnej päťdesiatky by Recall@5 dosiahol 0,724. Skutočný Recall@5 je 0,508.

Rozklad všetkých 11 798 referenčných hesiel testu (mikropriemer, `analysis/summary.json`):

| Kde skončilo referenčné heslo | podiel |
|---|---|
| v top 5 hybridu | 41,5 % |
| na pozíciách 6–50 (problém zoradenia) | 26,0 % |
| v zjednotení oboch zoznamov, ale fúzia ho vyradila z top 50 | 3,4 % |
| nenašiel ho ani jeden baseline (problém vyhľadávania) | 29,2 % |

### 4.7 Príklady chybných predikcií

Úplný zoznam je v `results/stage2/test/analysis/examples.md` a `results/stage2/dev/analysis/examples.md`. Hviezdička (*) označuje heslo z referencie. Tu sú tri typické príklady z dev:

- *Remnants of compact binary mergers and next-generation numerical relativity codes*:
  - referencia: Allgemeine Relativitätstheorie; Gravitationswelle
  - hybrid: Gravitationswelle\*; Schwarzes Loch; Computersimulation; Neutronenstern; Allgemeine Relativitätstheorie\*
  - LLM: Schwarzes Loch; Neutronenstern; Gravitationswelle\*; Gravitation; Astrophysik
  - LLM vytlačil presné heslo všeobecnejšími pojmami.
- *Forecasting with Option-Implied Information*:
  - referencia: Prognoseverfahren
  - hybrid má Prognoseverfahren\* na 1. mieste
  - LLM ho nahradil heslami Stochastische Analysis, Statistik a Risikoanalyse.
- *Organic redox-active materials for redox-flow batteries*:
  - referencia: Redoxpotenzial; Redox-Akkumulator; Energiespeicher
  - Žiadne referenčné heslo nie je medzi 50 kandidátmi, čo je chyba vyhľadávania.
  - LLM napriek tomu navrhol vecne vhodné heslá Energiespeicherung a Redoxreaktion, ktoré však v referencii nie sú.

### 4.8 Praktická cena preusporiadania

Merané na Windows 11 s NVIDIA RTX 3060 Laptop (6 GB), Ollama 0.40.14, qwen2.5:3b (digest `357c53fb659c…`) a s prázdnou cache:

| Beh | záznamy | čas | čas na záznam | neplatné odpovede |
|---|---|---|---|---|
| dev, 20 kandidátov | 226 | 138 s | 0,61 s | 7 (3,1 %) |
| dev, 50 kandidátov | 226 | 229 s | 1,01 s | 9 (4,0 %) |
| test, 20 kandidátov | 4 910 | 2 891 s (48 min) | 0,59 s | 75 (1,5 %) |

Pri neplatnej odpovedi zostalo pôvodné poradie hybridu. Pre porovnanie, samotný hybrid bez LLM spracuje celý test vrátane vyhodnotenia a bootstrapu za približne 30 s, keď sú baseline predikcie hotové.

## 5. Interpretácia a diskusia

**Hybrid (otázka 1):**
- Fúzia e5 a TF-IDF je jednoznačným prínosom. Zlepšila všetky hlavné metriky a oba intervaly spoľahlivosti oproti e5 aj oproti TF-IDF ležia celé nad nulou.
- Najväčší zisk je v hornej časti rebríčka (R@5 +2,4 b.) a v pokrytí (R@50 +2,3 b.). Zjednotenie dvoch odlišných zoznamov teda prináša nových relevantných kandidátov a zároveň posúva hore heslá, na ktorých sa oba zdroje zhodujú.
- Rozdiel avgR medzi e5 a TF-IDF bol v 1. etape iba hraničný. Ich kombinácia je však zreteľne lepšia než každý z nich, čo potvrdzuje, že sa ich chyby čiastočne nepokrývajú.

**Jazyk a typ (otázka 3):**
- Hybrid zdedil silné stránky oboch zdrojov. V nemčine je lepší než e5 a v angličtine je takmer na úrovni TF-IDF v R@5 (0,461 oproti 0,464), pričom má vyššie avgR (0,637 oproti 0,624).
- Zlepšenie je prítomné vo všetkých typoch dokumentov.
- Najťažšie zostávajú záverečné práce (R@5 0,36). Majú špecifické témy, ktoré sa v trénovacích dátach vyskytujú zriedka.

**LLM (otázka 2):**
- Preusporiadanie malým lokálnym modelom zlyhalo pri hlavnom cieli: zhoršilo R@5 o 7,1 b. a F1@5 o 4,3 b. Na dev aj na teste je efekt rovnaký, nejde teda o náhodu vzorky.
- Model mierne zvýšil R@10 (0,582 oproti 0,575). Heslá, ktoré presúva dopredu, teda nie sú úplne nesúvisiace, ale zoraďuje ich horšie než fúzia.

Pravdepodobné príčiny zlyhania LLM:
1. **Jazykový nesúlad.** V nemčine je LLM približne neutrálny (275 zlepšení a 279 zhoršení). V angličtine výrazne škodí (353 a 588). Heslá GND sú nemecké, takže 3B model musí pri anglickom dokumente zároveň prekladať a posudzovať odbornú nemeckú terminológiu.
2. **Kandidáti z kNN už nesú silný signál.** Ich poradie vychádza z toho, ako skutoční knihovníci anotovali podobné dokumenty. LLM vidí iba názov a abstrakt a nepozná zvyklosti katalogizácie TIB, napríklad ktoré heslo sa preferuje pri synonymných pojmoch.
3. **Sklon k všeobecným heslám.** Model často uprednostní nadradený pojem (Astrophysik, Statistik) pred presným heslom z referencie.
4. **Dĺžka vstupu.** Pri 50 kandidátoch je výsledok ešte horší než pri 20. Malý model sa v dlhom zozname orientuje horšie, čo zodpovedá zisteniu [2] zo správy 1. etapy.

Rozklad chýb ukazuje, že približne 29 % referenčných hesiel chýba medzi kandidátmi. Takúto chybu nemôže opraviť žiadne preusporiadanie. Ďalších 26 % hesiel je v kandidátoch, ale mimo top 5, takže priestor na lepšie zoradenie existuje (oracle R@5 0,724 oproti 0,508). Malý lokálny LLM ho však nevyužil.

## 6. Obmedzenia

- **Neúplné referenčné anotácie.** Niektoré návrhy LLM a hybridu sú vecne správne, ale v referencii chýbajú (príklad s redox-flow batériami v časti 4.7). Automatické metriky preto môžu skutočnú kvalitu podhodnocovať. Platí to najmä pre LLM, ktorý sa od zvyklostí anotátorov odchyľuje viac.
- **Iba jeden lokálny model.** Testovaný bol jeden malý model (3B) s jedným promptom, vybraný podľa dostupného hardvéru. Výsledok nehovorí nič o väčších modeloch ani o modeloch doladených na GND. Ablácie veľkosti modelu a podoby promptu plánované v 1. etape sa nevykonali.
- **Vstup je iba názov a abstrakt.** Abstrakt sa pre LLM navyše skracuje na 2 200 znakov.
- **Podobné záznamy v indexe a teste.** kNN prenáša heslá z podobných záznamov. Ak sú v indexe takmer rovnaké záznamy ako v teste (napríklad viac dielov tej istej publikácie), výsledky môžu byť optimistické.
- **Ladenie LLM na malej vzorke.** Počet kandidátov sa vyberal na 226 záznamoch z dev. Na teste sa však LLM vyhodnotil na všetkých záznamoch a výsledok sa s dev zhoduje.
- **Malé skupiny.** Article (34 záznamov na teste) a Report (185) majú vysokú neistotu.
- **Latencia a reprodukovateľnosť LLM.** Preusporiadanie predlžuje spracovanie testu z približne 30 s na približne 48 minút. Odpovede LLM sa môžu mierne líšiť medzi hardvérom (pozri časť 8), hoci `temperature` je 0 a seed je pevný.

## 7. Záver

- Vážená fúzia poradí z kNN nad embeddingmi multilingual-e5-base a nad TF-IDF je jednoduché a lacné rozšírenie baseline. Na oficiálnom teste štatisticky významne zvýšila avgR z 0,637 na 0,658 a R@5 z 0,484 na 0,508.
- V avgR je hybrid najlepší v oboch jazykoch a v R@5 vo všetkých typoch dokumentov. V angličtine je jeho R@5 na úrovni TF-IDF.
- Preusporiadanie kandidátov lokálnym modelom qwen2.5:3b kvalitu prvých návrhov naopak zhoršilo, najmä pri anglických záznamoch. Výsledným systémom je preto hybrid bez LLM.
- Ďalšie zlepšenie by si vyžadovalo dve veci:
  - lepšie vyhľadávanie kandidátov, lebo približne 29 % referenčných hesiel medzi nimi chýba;
  - silnejší alebo na GND doladený model na zoradenie (napríklad cross-encoder trénovaný na dvojiciach dokument – heslo), ktorý by využil zvyšný priestor medzi R@5 0,508 a oracle 0,724.

## 8. Reprodukovateľnosť

### Prostredie výsledkov uvedených vyššie

| | |
|---|---|
| OS / HW | Windows 11, NVIDIA RTX 3060 Laptop 6 GB |
| Python | 3.12.3, numpy 2.5.4, pandas 3.1.0 |
| LLM | Ollama 0.40.14, qwen2.5:3b, digest `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b` |
| Dáta | `download_data.py`, commit `098c35752392f13e2131911ec8aa2d8c1e895e00` |
| Seed | 2026 (vzorka pre LLM, LLM, bootstrap) |

### Postup

Prostredie a dáta pripravte podľa [README.md](README.md), kroky 0–3. Potom nainštalujte [Ollama](https://ollama.com). Po inštalácii sa otvorí jej uvítacie okno, ktoré stačí zavrieť, Ollama ďalej beží na pozadí. Stiahnite model:

```powershell
ollama pull qwen2.5:3b
```

**1. Predikcie oboch baseline (dev aj test):**
```powershell
python run_baseline.py --split dev  --method knn --encoder dense --k-neighbors 200 --power 64
python run_baseline.py --split dev  --method knn --encoder tfidf --k-neighbors 300 --power 3
python run_baseline.py --split test --method knn --encoder dense --k-neighbors 200 --power 64
python run_baseline.py --split test --method knn --encoder tfidf --k-neighbors 300 --power 3
```

**2. Ladenie na dev (fúzia na celom dev a LLM na vzorke 25 záznamov zo skupiny), približne 7 min:**
```powershell
python run_stage2.py --split dev --out-dir runs/stage2_dev_llm --llm-model qwen2.5:3b --shortlists 20 50 --llm-per-group 25
```
Vznikne `runs/stage2_dev_llm/frozen_config.json`. Bez `--llm-model` sa vyladí iba fúzia.

**3. Finálny test so zmrazenou konfiguráciou, približne 50–65 min:**
```powershell
python run_stage2.py --split test --out-dir runs/stage2_test --config runs/stage2_dev_llm/frozen_config.json
```
LLM beží na celom teste. Na vzorku ho obmedzíte parametrom `--llm-per-group N`. Skript odmietne beh, ak sa digest modelu alebo verzia Ollama líšia od ladenia na dev. Výstupný priečinok nesmie existovať. Pri opakovaní teda použite nový názov alebo starý priečinok zmažte. Odpovede LLM sa ukladajú do `runs/stage2_llm_cache`. Ak chcete merať čas bez cache, cache vymažte.

V konzole sa vypíšu iba e5, TF-IDF a hybrid. Výsledky s LLM sú v `runs/stage2_test/llm_comparison/comparison.csv` a `bootstrap.json`, čas behu LLM a počet neplatných odpovedí v `llm_comparison/diagnostics.json` a celkový čas v `run_info.json`.

**4. Doplnková analýza (rozpis podľa jazyka a typu, rozklad chýb, príklady):**
```powershell
python analyze_stage2.py --run-dir runs/stage2_dev_llm --split dev
python analyze_stage2.py --run-dir runs/stage2_test --split test
```

### Zhoda s nezávislým behom

Experiment najprv spustila Eliška Mišková na MacBooku Air, výsledky sú v `results/stage2/povodny_beh_macbook_*`. Na tom MacBooku nebol test LLM dokončený. Tu uvedené výsledky vznikli opakovaním celého postupu na inom počítači (Windows a RTX 3060). Porovnanie:

| Metrika | MacBook Air | RTX 3060 |
|---|---|---|
| zvolená váha fúzie / počet kandidátov | 0,5 / 20 | 0,5 / 20 |
| test: avgR hybridu | 0,6592 | 0,6582 |
| test: R@5 hybridu | 0,5079 | 0,5081 |
| test: Δ avgR hybrid − e5 [95 % interval] | +0,0221 [0,0168; 0,0284] | +0,0212 [0,0158; 0,0273] |
| dev vzorka: R@5 LLM-20 / LLM-50 | 0,442 / 0,362 | 0,412 / 0,362 |
| dev: čas LLM-20 / LLM-50 | 310 s / 1 150 s | 138 s / 229 s |

Malé rozdiely v baseline vznikajú numerickými rozdielmi medzi platformami (výpočet embeddingov, TF-IDF), ktoré menia poradie pri takmer rovnakom skóre. Rozdiely LLM vznikajú rozdielnym hardvérovým výpočtom, keďže GPU a Apple Metal nedávajú bitovo zhodné výsledky ani pri `temperature 0`. Všetky závery sú na oboch počítačoch rovnaké.

**Nezávislá reprodukcia mimo tímu.** Juraj F. spustil projekt iba podľa tejto dokumentácie (commit `23e6d31`, Windows 11 Pro, RTX 4060 Laptop 8 GB, Python 3.12.10, torch 2.11.0, Ollama 0.40.21, rovnaký digest modelu):

| Metrika (test) | RTX 3060 (tím) | RTX 4060 (Juraj F.) |
|---|---|---|
| e5: avgR / R@5 | 0,6371 / 0,4837 | 0,6375 / 0,4842 |
| TF-IDF: avgR / R@5 | 0,6273 / 0,4790 | 0,6273 / 0,4790 |
| hybrid: avgR / R@5 | 0,6582 / 0,5081 | 0,6587 / 0,5096 |
| Δ avgR hybrid − e5 [95 % interval] | +0,0212 [0,0158; 0,0273] | +0,0212 [0,0157; 0,0275] |
| zvolený počet kandidátov pre LLM | 20 | 50 |
| hybrid + LLM: R@5 | 0,4366 | 0,3913 |

Baseline a hybrid sa zhodujú s odchýlkou najviac 0,0015. Pri LLM vybralo ladenie na dev 50 kandidátov (dev vzorka: LLM-20 0,405, LLM-50 0,424), pravdepodobne pre novšiu verziu Ollamy a iný hardvér. Záver, že LLM zhoršuje R@5 oproti hybridu, platí aj tu (Δ R@5 −0,118 [−0,144; −0,093]).

## 9. Výstupy

`results/stage2/dev/` a `results/stage2/test/` obsahujú kópiu výstupov `run_stage2.py` bez predikcií po dokumentoch. Úplné predikcie sú v `runs/` a nie sú v gite.

| Súbor | Obsah |
|---|---|
| `comparison.csv` | e5, TF-IDF a hybrid na celej množine |
| `fusion_dev_grid.csv` (dev) | výsledky všetkých váh fúzie |
| `frozen_config.json` | zvolená konfigurácia (váha, model, digest, verzia Ollama) |
| `candidate_coverage.json` | pokrytie zjednotenia kandidátov a oracle R@5 |
| `bootstrap.json` (test) | hybrid oproti e5 a TF-IDF |
| `e5/`, `tfidf/`, `hybrid/metrics_*.csv` | metriky podľa typu × jazyka, typu a jazyka |
| `llm_comparison/comparison.csv` | všetky varianty na množine, kde bežal LLM |
| `llm_comparison/bootstrap.json` (test) | LLM oproti hybridu a e5 |
| `llm_comparison/diagnostics.json` | stavy odpovedí a čas behu |
| `llm_comparison/llm_*_records.csv` | počet správnych hesiel v top 5 pre každý záznam |
| `llm_comparison/records.json` | ID záznamov, na ktorých bežal LLM |
| `analysis/` | výstupy `analyze_stage2.py`: rozpis, rozklad chýb, príklady |
| `run.log` | výpis behu |

## Voliteľná nadštandardná analýza (bonus, zatiaľ nerealizovaná)

Plán: ešte pred anotáciou zapísať pravidlá pre kategórie chýb:
- chýbajúci kandidát;
- relevantný kandidát mimo top 5;
- príliš všeobecné alebo príliš špecifické heslo;
- jazykový alebo terminologický nesúlad;
- relevantné heslo mimo referencie;
- nerelevantné heslo;
- nejednoznačný prípad.

Postup:
1. Vyžrebovať približne 100 chybných dokumentov z dev, rozdelených podľa typu a jazyka.
2. Dvaja členovia tímu ich nezávisle posúdia bez toho, aby videli, ktorý systém návrh vytvoril.
3. Zverejniť zhodu anotátorov (percentuálnu zhodu a Cohenovo κ) a vysvetliť nezhody.
4. Podľa najčastejšej riešiteľnej chyby navrhnúť zmenu a overiť ju na dokumentoch, ktoré nevstúpili do analýzy ani do ladenia.
