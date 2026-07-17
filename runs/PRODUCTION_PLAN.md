# SUJBOT — produkční RAG pipeline: plán + best practices

Destilát ze všech benchmarkových verdiktů (`REPORT.md` + `EXTENSIONS.md`, ViDoRe v3 + MMDocIR,
significance = párový Fisher randomization test). Všechny modely v doporučené cestě jsou **Apache-2.0**
→ komerčně nasaditelné.

---

## TL;DR — verdikt

```
DOTAZ ──► [1] vizuální retrieval (obrázky stránek)   Qwen3-VL-Embedding-8B / image   Apache-2.0
          [2] rerank top-20 nad PARSOVANÝM TEXTEM     Qwen3-VL-Reranker-8B            Apache-2.0   (+5.4 nDCG)
          [3] generace nad PARSOVANÝM TEXTEM top-5    Qwen3.5-35B-A3B                              (text > image)
```

Každý stupeň preferuje jinou modalitu: **obrázek pro retrieval, text pro rerank i generaci.**

---

## 1. Architektura — co nasadit

### Offline (indexace korpusu, jednorázově / při změně)
| krok | co | model / nástroj | proč |
|---|---|---|---|
| A | render každé stránky → obrázek (1.5 Mpx) → 1 vektor → ANN index (cosine, HNSW/FAISS) | **Qwen3-VL-Embedding-8B** (image) | obrázek > text všude (+5–7 nDCG), nezávisle na jazyce |
| B | parse každé stránky → text, ulož keyed by `page_id` | **parser, viz §2** | text živí rerank (B) i generaci (3) |
| C | *jen dlouhé/vícestránkové dokumenty:* chunkuj a max-pooling embeddingů (`maxp`) | — | +2.1 nDCG na MMDocIR; na page-level korpusu žádný zisk |

### Online (dotaz)
| krok | co | model | latence (měřeno) |
|---|---|---|---|
| 1 | embed dotazu (text) → ANN search image indexu → top-K (K≈100, recall@100 ≈ 0.90) | Qwen3-VL-Embedding-8B | ~0.01 s/dotaz |
| 2 | rerank top-20 nad **parsovaným textem** těch stránek, batchni páry do 1 GPU passu | **Qwen3-VL-Reranker-8B** | 0.252 s × hloubka (laditelné, §5) |
| 3 | top-5 → jejich **parsovaný text** jako kontext agentovi | Qwen3.5-35B-A3B(-FP8) | dle LLM |

### Klíčová čísla (ViDoRe v3, EN, nDCG@10)
| stupeň | hodnota | komentář |
|---|---|---|
| VL-image single-stage | 0.599 | baseline retrieval, Apache |
| **+ reranker (čte text)** | **0.654** | +5.4 = největší zisk v celém benchmarku |
| ColEmbed v2 single-stage | 0.639 | **prohrává** s reranked Qwen, navíc **CC-BY-NC** → ne do produkce |
| generace: text kontext | 1.287 | **> image (1.182), p=0.022**, a 2.4× levnější na tokeny |
| generace: hybrid (text+image) | 1.348 | numericky nej, ale **NEvýznamně** > text (p=0.066) za 3.5× tokenů → nevyplatí se |

---

## 2. Parser — doporučení

Plný korpus (19k stránek, 6 jazyků), nDCG@10, Qwen3-VL text mode, Fisher significance:

| parser | nDCG@10 | rychlost | verdikt |
|---|---|---|---|
| **NV-Ingest** (dataset-provided) | **0.538** | — | nejlepší kvalita; reálný NVIDIA microservice — zvaž, pokud ho můžeš provozovat |
| **unstructured hi_res** (`infer_table_structure`) | **0.530** | ~0.15 str/s (nejpomalejší) | **nejlepší parser, který si pustíš sám**, sig. > docling; ale drahý |
| **docling FAST** | 0.509 | ~1.5 str/s (10× rychlejší) | nejlepší poměr rychlost/kvalita; **FAST == ACCURATE** (žádný rozdíl) |
| mineru (hybrid i VLM) | 0.466 | — | **nejhorší, nepoužívat** — VLM backend nepomáhá (vyvrací OHR-Bench hypotézu) |

**Rozhodovací pravidlo:**
- Parsuje se **offline jednorázově** → latence parseru je vedlejší → ber kvalitu: **NV-Ingest**, jinak **unstructured hi_res**.
- Velký objem / časté re-parsování → **docling FAST** (10× rychlejší, ztráta jen −2.1 nDCG, a FAST je stejně dobrý jako ACCURATE — nemá smysl platit ACCURATE).
- Pozn.: i nejlepší text (0.538) prohrává s obrázkem (0.585) → proto text **až ve stupních 2 a 3**, ne v retrievalu.

---

## 3. Best practices z benchmarků (do / don't)

**DĚLEJ:**
- **Retrieval z obrázků stránek**, ne z textu. Náskok +5–7 nDCG je vlastnost úlohy, ne slabého text-toweru (dedikovaný SOTA Qwen3-Embedding-8B 0.489 je *horší* než text-mode multimodálního modelu 0.538).
- **Přidej reranker** — největší jednotlivý zisk (+5.4). Reranker **čte text stejně dobře jako obrázky** (0.654 ≈ 0.653) → rerankuj nad parsovaným textem, ~3× levněji.
- **Generace nad textem**, ne obrázky (+0.105, p=0.022, a 2.4× levnější).
- **Fallback render-text-to-image** (0.566, dorovná ~70 % image-text mezery) jen tam, kde nemáš kvalitní obrázek stránky.
- **Chunking + maxp jen u dlouhých vícestránkových dokumentů** (+2.1 na MMDocIR).

**NEDĚLEJ:**
- **Žádný BM25 / RRF hybrid** — na tomto korpusu negativní (kolabuje cross-lingválně: ES 0.085). *Výjimka k ověření:* český monolingvální zákonný korpus s přesnými § citacemi (lexikální shoda tam může pomoct).
- **Žádný ColEmbed/ColQwen/jina-v4 do produkce** — všechny CC-BY-NC (nekomerční). Reranked Qwen je kvalitnější *i* Apache.
- **Žádný MinerU**, žádný docling ACCURATE (== FAST, jen dražší).
- **Žádný hybrid kontext** pro generaci — 3.5× tokenů za nevýznamný zisk.
- **Žádné sub-page chunkování** na page-level korpusu.

---

## 4. Implementační plán (kroky)

1. **Indexer (batch):** vLLM/serving Qwen3-VL-Embedding-8B na L40S → embed image každé stránky → ANN index (cosine). int8 kvantizace vektorů pro úsporu paměti.
2. **Parser job (batch):** spusť parser z §2, ulož `page_id → text` (markdown). Poběží paralelně s indexerem.
3. **Reranker service:** Qwen3-VL-Reranker-8B; vstup = (dotaz, parsovaný text kandidáta); **batchni všech 20 kandidátů do jednoho forward passu** (viz §5).
4. **Query orchestrace:** embed dotazu → ANN top-100 → rerank top-20 nad textem → top-5.
5. **Generace:** Qwen3.5-35B-A3B-FP8, kontext = parsovaný text top-5 stránek.
6. **Eval harness:** drž stejný `bench` pipeline na produkčním korpusu pro regresní kontrolu před každým nasazením.

---

## 5. Latenční knoflíky (reranker = bottleneck, ne embedder)

- **Batchuj rerank páry** — v benchmarku jelo 0.252 s/pár sekvenčně (batch 1). Jeden GPU forward pass přes všech 20 kandidátů → latence přestane být lineární v hloubce. **První věc k optimalizaci.**
- **Laď hloubku** — zisk je v top kandidátech; `d10 ≈ 2.5 s`, `d14 ≈ 3.5 s` sekvenčně. Mělčí rerank ztratí málo.
- **Rerankuj text, ne obrázky** — stejná kvalita, ~3× levnější.
- Embedder retrieval je ~0.01 s/dotaz — není co řešit.

---

## 6. Co dověřit před go-live (důležité pro český právní korpus)

1. **Late-interaction na dlouhých dokumentech:** na MMDocIR (vícestránkové) je náskok ColEmbedu **+0.10** (vs +0.05 na ViDoRe v3) a chunking pomáhá. České zákony jsou dlouhé → pokud potřebuješ Apache, sleduj benchmark **ColNomic-7b** (jediný Apache-2.0 late-interaction; adapter `src/bench/adapters/colnomic.py` + config už v tree). Mohl by nahradit první stupeň, pokud dosáhne ColEmbed kvality.
2. **BM25 revize na § citacích** — na monolingválním českém korpusu s přesnými citacemi může lexikální shoda pomoct (na multilingválním ViDoRe byla negativní).
3. **Chunking + maxp** zapni, pokud korpus tvoří dlouhé vícestránkové dokumenty.
4. **Latenční rozpočet** — změř reálnou batchovanou latenci rerankeru na tvém HW a podle ní zafixuj hloubku.
