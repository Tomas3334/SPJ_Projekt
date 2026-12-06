# Automatické priraďovanie GND hesiel (LLMs4Subjects, kolekcia tib-core)

Kód projektu *Automatické priraďovanie predmetových tagov k dokumentom z knižničného katalógu*
(SemEval-2025 Task 5 – LLMs4Subjects).

**Úloha:** zo zadaného názvu a abstraktu záznamu z katalógu TIBKAT (EN alebo DE) vrátiť
zoradený zoznam 50 predmetových hesiel GND.

| Etapa | Obsah | Dokumentácia |
|---|---|---|
| 1. etapa | kNN baseline (multilingual-e5-base, TF-IDF, zero-shot) | tento súbor |
| 2. etapa | hybrid e5 + TF-IDF (fúzia RRF) a preusporiadanie lokálnym LLM | [ETAPA2.md](ETAPA2.md), súhrn [nižšie](#2-etapa-hybrid-a-preusporiadanie-pomocou-llm) |
| doplnok | webová aplikácia GND Subject Finder | [APP.md](APP.md) |

**Súhrn výsledkov na oficiálnom teste (4 910 záznamov):**

| Systém | avgR | R@5 | F1@5 |
|---|---|---|---|
| kNN multilingual-e5-base (baseline, 1. etapa) | 0,637 | 0,484 | 0,277 |
| **hybrid e5 + TF-IDF (2. etapa)** | **0,658** | **0,508** | **0,290** |
| hybrid + preusporiadanie qwen2.5:3b (2. etapa) | 0,653 | 0,437 | 0,247 |

## Čo baseline robí (1. etapa)

```
názov + abstrakt ──► embedding (multilingual-e5-base, bez dolaďovania)
                          │
                          ▼
     kosínusová podobnosť so všetkými trénovacími záznamami
                          │
                          ▼
     k najpodobnejších záznamov ──► ich GND heslá ──► skóre(heslo) = Σ sim^p
                                                         │
                                                         ▼
                                              top 50 hesiel (JSON, oficiálny formát)
```

* **Hlavný baseline (`--method knn`)** je zjednodušená reimplementácia prístupu **RUC Team**.
  Tento tím vyhral kvantitatívne hodnotenie kolekcie tib-core v SemEval-2025 Task 5
  (priemerný recall 0,66). RUC použil model Arctic-Embed 2.0 a index Faiss. My používame
  verejný model `intfloat/multilingual-e5-base` a presné vyhľadávanie maticovým súčinom,
  ktoré dáva rovnaké výsledky ako Faiss `IndexFlatIP`. Ich doplnkové príznaky (pozícia termínu,
  výskyt v názve) vynechávame. Verejný kód RUC Team nie je dostupný.
* **Kontrolný variant (`--encoder tfidf`)** robí ten istý kNN, ale nad TF-IDF vektormi
  (bez neurónovej siete, beží za ~1 min na CPU). Ukazuje, koľko pridáva sémantický model.
* **Zero-shot variant (`--method label`)** porovnáva dokument priamo s názvami hesiel GND
  (prístup silp_nlp / TartuNLP). Slúži na porovnanie.

Baseline nič netrénuje ani nedolaďuje a nepoužíva LLM ani platené API. LLM pribudol až
v 2. etape, a to iba lokálne cez Ollama.

## Požiadavky

| | |
|---|---|
| OS | otestované na Windows 11 a Linuxe; návod je písaný pre Windows (PowerShell) |
| Python | **3.12** (oficiálny eval skript vyžaduje ≥ 3.12), inštalácia v kroku 0 |
| git | potrebný na stiahnutie projektu a dát ([git-scm.com](https://git-scm.com/download/win)), inštalácia v kroku 0 |
| GPU | odporúčaná NVIDIA (cieľová: RTX 3060 Laptop 6 GB); funguje aj CPU, len pomalšie |
| disk | ~0,5 GB dáta + ~1,1 GB model (+ ~1,9 GB model qwen2.5:3b pre 2. etapu) |
| Ollama | iba pre LLM v 2. etape: [ollama.com](https://ollama.com), overené na verziách 0.40.14 a 0.40.21 |

Testované verzie: torch 2.11 a 2.14, sentence-transformers 6.2, transformers 5.20, scikit-learn 1.9, numpy 2.5, pandas 3.0.

## Návod na spustenie (Windows / PowerShell)

### 0. Python 3.12, git a stiahnutie projektu
Ak Python 3.12 alebo git ešte nemáte, nainštalujte ich, napríklad cez winget:
```powershell
winget install Python.Python.3.12
winget install Git.Git
```
Po inštalácii **zatvorte a znova otvorte PowerShell**, inak sa príkazy `py` a `git` nenájdu.
Overte inštaláciu príkazmi `py -3.12 --version` a `git --version`. Ak máte nainštalované
aj iné verzie Pythonu, nevadí to, návod si vyberie 3.12 cez `py -3.12`.

Potom stiahnite projekt a prejdite do jeho priečinka:
```powershell
git clone https://github.com/Tomas3334/SPJ_Projekt
cd SPJ_Projekt
```
**Všetky ďalšie príkazy sa spúšťajú v tomto koreňovom priečinku repozitára.**

### 1. Virtuálne prostredie
PowerShell predvolene blokuje spúšťanie skriptov, a tým aj aktiváciu prostredia. Pred prvou
aktiváciou to povoľte pre svojho používateľa:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```
Potom vytvorte a aktivujte prostredie:
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```
Skontrolujte, že riadok v PowerShelli teraz začína `(.venv)`. Ak nie, prostredie nie je
aktívne a ďalšie príkazy by inštalovali balíky do globálneho Pythonu.
```powershell
python -m pip install --upgrade pip
```

### 2. PyTorch s CUDA + ostatné balíky
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```
Ak by `cu128` nefungoval, vyberte príkaz pre Windows / pip / CUDA na
[pytorch.org/get-started](https://pytorch.org/get-started/locally/).
Posledný príkaz musí vypísať `True` a názov GPU. Ak vypíše `False`, aktualizujte ovládač NVIDIA.
Bez GPU všetko funguje aj na CPU, len pomalšie. Nainštaluje sa aktuálna verzia torch pre CUDA 12.8,
overené sú verzie 2.11 aj 2.14.

### 3. Dáta
```powershell
python download_data.py
```
Stiahne len potrebnú časť oficiálneho repozitára
[jd-coderepos/llms4subjects](https://github.com/jd-coderepos/llms4subjects) na pevnom commite
`098c3575`. Výsledok je v `data/llms4subjects/`:

| množina | priečinok | záznamov |
|---|---|---|
| train | `…/tib-core-subjects/data/train` | 32 043 |
| dev | `…/tib-core-subjects/data/dev` | 5 354 |
| test (s gold heslami) | `…/tib-core-subjects/data/test/gold-standard-testset` | 4 910 |

### 4. Rýchly test funkčnosti (~1 min)
```powershell
python run_baseline.py --split dev --encoder tfidf --limit 300
```

### 5. Ladenie parametrov na dev množine
Index = train, dopyty = dev. Skript vyskúša všetky kombinácie a vypíše tabuľku:
```powershell
python run_baseline.py --split dev --method knn --k-neighbors 30 50 100 150 200 300 --power 1 8 16 32 64 128 256
```
Pri prvom spustení sa stiahne model (~1,1 GB) a zakódujú sa texty. Podľa rýchlosti pripojenia
môže prvý beh trvať aj 20 minút, samotné kódovanie trvá na GPU iba niekoľko minút. Varovania
o chýbajúcom `HF_TOKEN` a o nepodporovaných symbolických odkazoch (symlinks) vo Windows
nemajú vplyv na výsledky a môžete ich ignorovať.
Embeddingy sa uložia do `runs/cache/`, takže ďalšie behy trvajú ~1 min. Z výpisu
(alebo z `runs/knn_multilingual-e5-base_tib-core-subjects_dev/grid.csv`) zoberte kombináciu
s najvyšším `avgR` (priemerný recall@5…50, hlavná metrika súťaže). Ak optimum padne na kraj gridu,
grid rozšírte.

U nás vyšlo optimum **k = 200, power = 64** (avgR na dev 0,6085). Embeddingy e5 majú podobnosti
sústredené v úzkom pásme (~0,8–0,9), preto pri power 1–4 nie je takmer žiadny rozdiel. Vysoký
exponent zostrí váženie v prospech najbližších susedov, podobne ako nízka teplota pri softmaxe.

### 6. Finálne vyhodnotenie na teste (iba raz, s parametrami z dev)
Index = train + dev, dopyty = gold test:
```powershell
python run_baseline.py --split test --method knn --k-neighbors 200 --power 64
```

### 7. Kontrolné a porovnávacie varianty
```powershell
# TF-IDF kNN (parametre z dev: k=300, p=3)
python run_baseline.py --split dev  --encoder tfidf --k-neighbors 100 150 200 300 --power 1 1.5 2 3
python run_baseline.py --split test --encoder tfidf --k-neighbors 300 --power 3
# zero-shot porovnanie s heslami GND
python run_baseline.py --split test --method label
```

### 8. (Voliteľné) Overenie oficiálnym eval skriptom
```powershell
python data\llms4subjects\shared-task-eval-script\llms4subjects-evaluation.py `
  --team_name knn_e5 `
  --true_labels_dir data\llms4subjects\shared-task-datasets\TIBKAT\tib-core-subjects\data\test\gold-standard-testset `
  --pred_labels_dir runs\knn_multilingual-e5-base_tib-core-subjects_test\predictions `
  --results_dir runs\official
```
Naša implementácia metrík (`src/evaluation.py`) dáva **rovnaké čísla** ako oficiálny skript.
Overené na TF-IDF behu: R@5 0,4808, F1@10 0,1906.

## Výstupy

`runs/<názov_behu>/`
* `predictions/<Typ>/<jazyk>/<id>.json` – top 50 hesiel v oficiálnom formáte `{"dcterms:subject": [...]}`
* `metrics.xlsx` – rovnaké 3 hárky ako oficiálny skript (typ × jazyk, typ, jazyk), P/R/F1 pre k = 5…50
* `metrics_*.csv`, `grid.csv` (ladenie), `run_info.json` (parametre, verzie, čas behu)

## Metodika vyhodnotenia

* Metriky: Precision@k, Recall@k, F1@k pre k = 5, 10, …, 50, rovnako ako v oficiálnom skripte.
  P a R sa priemerujú v rámci skupín typ × jazyk, F1 sa počíta z priemerov a „Overall“ je priemer skupín.
  Systémy v súťaži sa zoraďovali podľa **priemerného recallu** cez všetky k (`avgR`).
* Parametre (`k_neighbors`, `power`) sa ladia **iba na dev**. Test sa spúšťa raz s vybranými parametrami.
* Pri teste sa do indexu pridáva aj dev množina (train + dev). Ide o štandardný postup, test sa nikde nepoužíva na učenie.
* Priemerne má záznam len ~2,4 správneho hesla. P@k je preto zhora obmedzené (napr. P@50 ≤ ~0,05),
  dôležitejší je recall.

## Výsledky (tib-core)

| variant | dáta | parametre (z dev) | avgR | P@5 | R@5 | F1@5 | R@10 | R@20 | R@50 |
|---|---|---|---|---|---|---|---|---|---|
| kNN TF-IDF | dev | k=300, p=3 | 0.5958 | 0.1833 | 0.4565 | 0.2582 | 0.5266 | 0.5868 | 0.6602 |
| kNN TF-IDF | **test** | k=300, p=3 | **0.6270** | 0.1957 | 0.4808 | 0.2749 | 0.5532 | 0.6208 | 0.6965 |
| kNN multilingual-e5-base | dev | k=200, p=64 | 0.6085 | 0.1875 | 0.4705 | 0.2649 | 0.5424 | 0.6020 | 0.6692 |
| **kNN multilingual-e5-base (hlavný baseline)** | **test** | k=200, p=64 | **0.6371** | 0.1969 | 0.4837 | 0.2767 | 0.5642 | 0.6307 | 0.7041 |
| zero-shot (doc → heslo) e5 | test | – | 0.2448 | 0.0535 | 0.1293 | 0.0751 | 0.1714 | 0.2281 | 0.3196 |

Recall@5 podľa jazyka (test, úroveň „Language“):

| variant | de | en |
|---|---|---|
| kNN TF-IDF | 0.4699 | 0.4637 |
| kNN e5 | 0.4943 | 0.4255 |
| zero-shot e5 | 0.1759 | 0.1003 |

Pre porovnanie, oficiálne výsledky SemEval-2025 na tib-core (avgR, test): RUC Team 0.66 (1. miesto),
Annif 0.59, LA²I²F 0.58, silp_nlp 0.49, TartuNLP 0.40. Baseline organizátorov (GPT-4o) skončil
pod všetkými účastníkmi.

TF-IDF výsledky boli namerané na CPU (2 jadrá, ~1 min na beh). Výsledky e5 boli namerané na
Windows 11, Python 3.12.3 a RTX 3060 Laptop. Test trval 227 s vrátane kódovania. Na tom istom
počítači sa zopakovali aj čísla TF-IDF testu funkčnosti, čo potvrdzuje reprodukovateľnosť.

Pri opakovaní TF-IDF testu na počítači s Windows a RTX 3060 (2. etapa) vyšlo avgR 0,6273
a R@5 0,4790. Malý rozdiel oproti tabuľke vzniká numerickými rozdielmi medzi platformami,
ktoré menia poradie hesiel s takmer rovnakým skóre. V 2. etape sa všetky varianty porovnávajú
na predikciách z toho istého behu.

## 2. etapa: hybrid a preusporiadanie pomocou LLM

Úplný popis metódy, experimentov, interpretácie a obmedzení je v [ETAPA2.md](ETAPA2.md).

* **Hybrid** ([src/fusion.py](src/fusion.py)) spája zoznamy 50 kandidátov z kNN e5 a kNN TF-IDF
  váženou fúziou Reciprocal Rank Fusion. Váha w = 0,5 bola zvolená na dev z hodnôt 0,25 / 0,5 / 0,75.
* **Preusporiadanie pomocou LLM** ([src/llm_rerank.py](src/llm_rerank.py)): lokálny model
  qwen2.5:3b (Ollama) dostane názov a abstrakt dokumentu a prvých 20 kandidátov hybridu
  s názvami zo slovníka GND. Vráti až 10 najvhodnejších, ktoré sa presunú na začiatok zoznamu.
  Počet kandidátov (20 alebo 50) bol zvolený na vzorke z dev.

### Spustenie (po krokoch 1–7 vyššie)

Nainštalujte [Ollama](https://ollama.com). Po inštalácii sa otvorí jej uvítacie okno, ktoré stačí
zavrieť, Ollama ďalej beží na pozadí. Overte ju príkazom `ollama --version`.

```powershell
ollama pull qwen2.5:3b
python run_baseline.py --split dev --method knn --encoder tfidf --k-neighbors 300 --power 3
python run_baseline.py --split test --method knn --encoder tfidf --k-neighbors 300 --power 3
# ladenie na dev (~7 min na RTX 3060)
python run_stage2.py --split dev --out-dir runs/stage2_dev_llm --llm-model qwen2.5:3b --shortlists 20 50 --llm-per-group 25
# finálny test so zmrazenou konfiguráciou z dev (~50–65 min, takmer celý čas zaberá LLM)
python run_stage2.py --split test --out-dir runs/stage2_test --config runs/stage2_dev_llm/frozen_config.json
# rozpis podľa jazyka a typu, rozklad chýb, príklady
python analyze_stage2.py --run-dir runs/stage2_test --split test
```

`run_stage2.py` potrebuje úplné behy oboch baseline v `runs/` s parametrami e5 k = 200, p = 64
a TF-IDF k = 300, p = 3. Ak chýbajú alebo majú iné parametre, skript sa ukončí s chybou.
Krátky beh s `--limit` nestačí.

**Kde nájdete výsledky.** `run_stage2.py` vypíše v konzole iba e5, TF-IDF a hybrid. Výsledky
s LLM a čas behu sú v súboroch v priečinku `runs/stage2_test/`:

| súbor | obsah |
|---|---|
| `comparison.csv`, `bootstrap.json` | e5, TF-IDF, hybrid a ich porovnanie |
| `llm_comparison/comparison.csv` | všetky varianty vrátane LLM |
| `llm_comparison/bootstrap.json` | LLM oproti hybridu a e5 |
| `llm_comparison/diagnostics.json` | čas behu LLM a počet neplatných odpovedí |
| `run_info.json` | celkový čas behu (`runtime_s`) a verzie |

Na inom hardvéri alebo s inou verziou Ollamy môže ladenie na dev zvoliť iný počet kandidátov
pre LLM. V nezávislom behu s Ollama 0.40.21 vyšlo 50 namiesto 20. Záver, že LLM zhoršuje R@5,
sa tým nemení.

### Výsledky (test, 4 910 záznamov)

| variant | avgR | P@5 | R@5 | F1@5 | R@10 | R@20 | R@50 |
|---|---|---|---|---|---|---|---|
| kNN e5 (baseline) | 0.6371 | 0.1969 | 0.4837 | 0.2767 | 0.5642 | 0.6307 | 0.7041 |
| kNN TF-IDF | 0.6273 | 0.1951 | 0.4790 | 0.2740 | 0.5528 | 0.6215 | 0.6959 |
| **hybrid (RRF, w = 0,5)** | **0.6582** | **0.2059** | **0.5081** | **0.2899** | 0.5754 | 0.6471 | 0.7271 |
| hybrid + LLM (qwen2.5:3b, 20 kandidátov) | 0.6532 | 0.1752 | 0.4366 | 0.2467 | 0.5817 | 0.6471 | 0.7271 |

Párový bootstrap, 95 % interval:

| porovnanie | Δ avgR | Δ R@5 |
|---|---|---|
| hybrid − e5 | +0.021 [0.016; 0.027] | +0.024 [0.013; 0.038] |
| hybrid − TF-IDF | +0.031 [0.024; 0.038] | +0.029 [0.016; 0.044] |
| hybrid + LLM − hybrid | −0.005 [−0.008; −0.001] | −0.071 [−0.097; −0.047] |

* Hybrid celkovo štatisticky významne prekonal oba baseline. V avgR je najlepší v oboch jazykoch
  a v R@5 vo všetkých typoch dokumentov. Jediná výnimka: v angličtine je R@5 hybridu
  na úrovni TF-IDF (0,461 oproti 0,464).
* Preusporiadanie malým lokálnym LLM R@5 výrazne zhoršilo, najmä pri anglických záznamoch,
  kde musí model posudzovať nemecké heslá GND. Výsledným systémom je preto hybrid bez LLM.
* Približne 29 % referenčných hesiel nenájde ani jeden baseline, takže ich nemôže
  doplniť ani preusporiadanie.

Výsledky boli namerané na Windows 11, RTX 3060 Laptop 6 GB, Ollama 0.40.14. Súhrnné výstupy sú
v [results/stage2/](results/stage2/). Výsledky pôvodného behu na MacBooku Air
(`povodny_beh_macbook_*`) sa zhodujú v rámci ±0,001 avgR hybridu. Nezávislý beh osoby mimo tímu
(Windows 11, RTX 4060 Laptop) zopakoval výsledky baseline a hybridu s odchýlkou najviac 0,0015
(pozri [ETAPA2.md](ETAPA2.md#zhoda-s-nezávislým-behom)).

## Riešenie problémov

* **`CUDA out of memory`** → `--batch-size 16`
* **`torch.cuda.is_available()` je `False`** → nainštalovaná je CPU verzia torch. Odinštalujte ju (`pip uninstall torch`) a zopakujte krok 2.
* **Eval skript hlási `SyntaxError` pri f-stringu** → používate Python < 3.12.
* **Pomalé na CPU** → `--model intfloat/multilingual-e5-small` (menší model).
* **`running scripts is disabled on this system`** pri aktivácii prostredia → `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (krok 1).
* **`git` alebo `py` sa nenašiel** hneď po inštalácii → zatvorte a znova otvorte PowerShell.
* **Varovania `HF_TOKEN` alebo symlinks** pri sťahovaní modelu → neškodné, výsledky neovplyvňujú.

## Štruktúra

```
spj_baseline/
├── README.md             – tento návod (1. etapa + súhrn 2. etapy)
├── ETAPA2.md             – dokumentácia 2. etapy (metóda, výsledky, diskusia, obmedzenia)
├── APP.md                – webová aplikácia GND Subject Finder
├── requirements.txt
├── requirements-app.txt  – navyše pre webovú aplikáciu
├── download_data.py      – stiahnutie dát (git sparse checkout, pevný commit)
├── run_baseline.py       – 1. etapa: dáta → embeddingy → kNN → predikcie → metriky
├── run_stage2.py         – 2. etapa: fúzia, preusporiadanie pomocou LLM, bootstrap
├── analyze_stage2.py     – 2. etapa: rozpis podľa jazyka a typu, rozklad chýb, príklady
├── app.py                – webová aplikácia (Flask)
├── templates/, static/   – šablóna a štýly aplikácie
├── results/              – súhrnné metriky behov (predikcie sú iba v runs/, mimo gitu)
│   └── stage2/           – dev/, test/ a pôvodný beh na MacBooku
└── src/
    ├── data.py           – načítanie JSON-LD záznamov a slovníka GND
    ├── encoders.py       – multilingual-e5 (sentence-transformers) a TF-IDF
    ├── retrieval.py      – vyhľadávanie susedov a kNN skórovanie hesiel
    ├── evaluation.py     – P/R/F1@k zhodné s oficiálnym skriptom
    ├── fusion.py         – vážené RRF, vzorkovanie, párový bootstrap, pokrytie kandidátov
    └── llm_rerank.py     – preusporiadanie kandidátov lokálnym LLM cez Ollama
```
