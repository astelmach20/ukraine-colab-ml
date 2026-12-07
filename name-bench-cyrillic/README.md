# `cyrillic_cis`: Deterministic-ID-Verified Cyrillic / Russian–Ukrainian–CIS Entity Resolution Benchmark

A 400-pair (200 positive, 200 hard-negative) entity resolution benchmark for
`opensanctions/nomenklatura/contrib/name_bench`, constructed **100% verbatim**
from public OpenSanctions bulk FollowTheMoney (FtM) datasets and labelled
strictly by deterministic government identifiers — **zero LLM-generated or
synthetically mutated names**.

## Motivation

`opensanctions/nomenklatura/contrib/name_bench/cases.csv` currently contains
1,123 pairs, of which only **22 rows (<2.0%)** contain any Cyrillic characters.
Meanwhile, Russian/Ukrainian/CIS sanctions screening is OpenSanctions' largest
production domain, with systematic challenges around Cyrillic↔Latin
transliteration, Ukrainian vs. Russian orthography, Slavic patronymics,
CIS legal-form swaps (`ООО`/`ТОВ`/`LLC`, `ПАО`/`PJSC`, `АО`/`JSC`), real-world
mixed-script homoglyph corruption in official feeds, and numbered defense
plants.

`cyrillic_cis` adds **400 deterministic-ID-verified pairs** (311/400 containing
Cyrillic characters across **549 unique real-world entities**).

## Provenance & Labelling Rules

All records were fetched on 2026-12-06 from public OpenSanctions bulk endpoints
(`https://data.opensanctions.org/datasets/latest/<dataset>/entities.ftm.json`):

- `ua_nsdc_sanctions` (National Security and Defense Council of Ukraine)
- `ua_war_sanctions` (Ukraine Main Directorate of Intelligence / War & Sanctions)
- `us_ofac_sdn` (US Treasury OFAC SDN List)
- `eu_fsf` (EU Financial Sanctions File)
- `gb_fcdo_sanctions` (UK FCDO Sanctions List)
- `ru_cbr_banks` (Central Bank of Russia Licensed Banks)

Deterministic ground-truth rules (following `opensanctions/nomenklatura#407` and `#386`):

- **Positives (`is_match=true`, 200 pairs):** Both names come verbatim from
  records sharing the exact same official government identifier (`INN`, `OGRN`,
  or `IMO`) and canonical entity. Even the 28 `homoglyph-corruption` pairs use
  **real mixed-script corruptions present verbatim in live EU FSF, UK FCDO,
  US OFAC, and UA NSDC records** (e.g., `Акционерное Обществo РНТ`,
  `ОOO РУСХИМАЛЬЯНС`, `Іrkut-autotrans LLC`, `Леньшин Роман Юрiйович`,
  `NР DUDINKA`).
- **Hard negatives (`is_match=false`, 200 pairs):** Both names come from
  distinct canonical entities with **strictly disjoint** government identifier
  sets (`INN` / `OGRN` / `IMO`). For every `Person` negative pair (90/90),
  both individuals also carry known, **strictly disjoint `birthDate`s**, and
  identical/equivalent Ukrainian–Russian name pairs without distinguishing
  patronymics are excluded as undecidable by name alone.
- **Quality tiers (`STRONG` / `MEDIUM` / `WEAK`):** Assigned strictly by
  pre-registered structural rules (never tuned on matcher scores), matching
  `contrib/name_bench/README.md`, `#386`, and `#407`.

## Schema Compatibility with `contrib/name_bench/cases.csv`

Verified directly against `/tmp/oss-ukraine/nomenklatura/contrib/name_bench/cases.csv`:

- Exact v1 header: `case_group,schema,name1,name2,is_match,quality,category,notes`
- Line endings: CRLF (`\r\n`)
- `case_group`: `cyrillic_cis`
- Schemas: `Person` (199), `Company` (175), `Organization` (13), `Vessel` (13)
- Duplicate derived `case_id`s: `0` internal, `0` collisions with existing `cases.csv`
- Ready to append directly to `contrib/name_bench/cases.csv` without any harness changes.

## `logic-v2` Evaluation Results (Threshold `0.70`)

Evaluated with `nomenklatura 4.18.1` (`LogicV2.default_config()`) + `rigour 2.6.3`
(verified 0/122 diffs / 4-decimal parity against `contrib/name_bench/run_data/logicv2-frozen.csv`):

| Comparator | n | TP | FP | TN | FN | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`logicv2`** | 400 | 146 | 32 | 168 | 54 | **0.820** | **0.730** | **0.772** | **0.785** |
| `levenshtein` | 400 | 17 | 28 | 172 | 183 | 0.378 | 0.085 | 0.139 | 0.472 |

### By Quality Tier (`logicv2` @ `0.70`)

| Quality | n | TP | FP | TN | FN | P | R | F1 | Acc | Mean (+) | Mean (-) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `STRONG` | 150 | 91 | 0 | 46 | 13 | 1.000 | 0.875 | 0.933 | 0.913 | 0.874 | 0.373 |
| `MEDIUM` | 231 | 55 | 32 | 116 | 28 | 0.632 | 0.663 | 0.647 | 0.740 | 0.773 | 0.549 |
| `WEAK` | 19 | 0 | 0 | 6 | 13 | 0.000 | 0.000 | 0.000 | 0.316 | 0.138 | 0.233 |

### By Category (`logicv2` @ `0.70`)

| Category | Label | n | TP | FP | TN | FN | Acc |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyrillic-latin-person` | match | 40 | 38 | 0 | 0 | 2 | 0.950 |
| `ukrainian-russian-variant` | match | 37 | 32 | 0 | 0 | 5 | 0.865 |
| `legal-form-swap` | match | 37 | 32 | 0 | 0 | 5 | 0.865 |
| `homoglyph-corruption` | match | 28 | 21 | 0 | 0 | 7 | 0.750 |
| `patronymic-omission` | match | 30 | 13 | 0 | 0 | 17 | 0.433 |
| `acronym-alias` | match | 25 | 9 | 0 | 0 | 16 | 0.360 |
| `vessel-cyrillic-latin` | match | 3 | 1 | 0 | 0 | 2 | 0.333 |
| `same-surname-diff-patronymic` | non-match | 45 | 0 | 0 | 45 | 0 | 1.000 |
| `near-homonymous-org` | non-match | 45 | 0 | 0 | 45 | 0 | 1.000 |
| `parent-vs-distinct-subsidiary` | non-match | 20 | 0 | 0 | 20 | 0 | 1.000 |
| `vessel-near-name` | non-match | 10 | 0 | 0 | 10 | 0 | 1.000 |
| `similar-translit-person` | non-match | 45 | 0 | 1 | 44 | 0 | 0.978 |
| `numbered-plant-or-branch` | non-match | 35 | 0 | 31 | 4 | 0 | 0.114 |

## Key Failure Modes Uncovered in `logic-v2`

1. **Numbered defense plants (31/35 FP — 97% of all FPs):** `match_name_symbolic`
   for `Company`/`Organization` does not apply a `numbers_mismatch` penalty like
   `match_object_names` does. Distinct Russian/Ukrainian defense repair plants
   sharing 4–6 generic words score `0.72–0.84` (e.g., `170` vs `720` Repair Plant
   = `0.8438`; `195` vs `69` Rocket-Artillery Repair Plant = `0.8060`).
2. **Real homoglyph corruption breaks legal-form/symbol tagging (7/28 FN, all STRONG):**
   A single Latin `o` in `Акционерное Обществo РНТ` vs `Акционерное общество "РНТ"`
   yields `0.0000`. Mixed-script `ОOO` (`ОOO РУСХИМАЛЬЯНС`, `Пелла-Маш ОOO`,
   `ОOO Аеон Девелопмент`) drops to `0.47–0.68`; Latin `C`/`i` in Cyrillic person
   names (`Артыш Михайлович CАТ`, `Леньшин Роман Юрiйович`) drops to `0.6667`.
3. **Cross-script Vessel matching returns `0.0000` (2/3 FN, STRONG):**
   `match_object_names` compares `normalize_name()` output with `strict_levenshtein`
   without Cyrillic→Latin transliteration (`Балтик Лидер` vs `BALTIC LEADER` = `0.0000`;
   `Пегас` vs `Pegas` = `0.0000`).
4. **Slavic patronymic omission clusters just below threshold (17/30 FN, R=0.433):**
   Unmatched query-side Slavic patronymics systematically drop exact 2-part matches
   to `0.6786` (0.0214 below `0.70`), even though conflicting patronymics are
   rejected `45/45` (`100%` TN).
5. **Ukrainian↔Russian org morphology & legal-form swaps (10/74 FN):**
   Full Ukrainian `ТОВ` vs transliterated `OOO` (`Товариство з обмеженою відповідальністю "Альфа-Лізинг"`
   vs `ALFA-LIZING OOO` = `0.6296`) and Ukrainian lexical shifts (`Перша експедиційна компанія`
   vs `Первая экспедиционная компания` = `0.3333`).
6. **Acronyms including explicit parenthetical tags score `0.0000` (16/25 FN):**
   `NSD` vs `National Settlement Depository (NSD)` and `VGTRK` vs
   `Всероссийская государственная телевизионная и радиовещательная компания (ВГТРК)`
   both score `0.0000`.

## Files & Reproduction

- `build_benchmark.py` — deterministic builder reading `data/*.ftm.json`
- `cases.csv` — 400-pair benchmark in `name_bench` v1 CSV schema (CRLF)
- `provenance.json` — full audit trail (entity IDs, INN/OGRN/IMO, DOBs, source datasets)
- `evaluate.py` — evaluation runner wrapping `contrib/name_bench/run.py`
- `results/logicv2-results.csv` — per-case `logicv2` scores and outcomes
- `results/levenshtein-results.csv` — per-case `levenshtein` floor scores
- `results/eval_report.json` — structured metrics, threshold sweep, STRONG failures, top FPs/FNs

```bash
/tmp/oss-ukraine/.venv/bin/python /tmp/ukraine-ml/name-bench-cyrillic/build_benchmark.py
/tmp/oss-ukraine/.venv/bin/python /tmp/ukraine-ml/name-bench-cyrillic/evaluate.py --top 15
```
