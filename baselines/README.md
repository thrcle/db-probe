# Baselines

Four existing methods, reimplemented as in the paper: the SQL generator and the prompt stay the same and
only the database information changes. No overall length cap is applied to a hint, but individual
parts are shortened: DBDescGen keeps the first sentence of each table description (at most 40 Qwen tokens)
and at most 25 words per column description (`dbdescgen_hint.py`).

| Method | What goes into the prompt | Code here | Upstream (not included) |
|---|---|---|---|
| DBDescGen | descriptions written by an LLM, as a hint | `dbdescgen_generate.py`, `dbdescgen_hint.py` | [XiYan-DBDescGen](https://github.com/XGenerationLab/XiYan-DBDescGen) `c38fb5e3d0a72b8ca7718d9e73ae0ae69bd085fb` (Apache-2.0) |
| M-Schema | M-Schema text instead of the DDL | `mschema.py` | same repository |
| ROWS3 | first three rows of each table, as a hint | `rows3.py` | – |
| CodeS | values retrieved by BM25 and fuzzy matching, as a hint | `codes.py` | [CodeS](https://github.com/RUCKBReasoning/codes) `11a9f1ceb292d6e9887990e7b108204d94c82cb0` (Apache-2.0); `codes.py` follows its indexing and matching steps |

Clone the upstream repositories and check out those commits. The paper ran them in separate environments:
`requirements-codes.txt` (Python 3.11 and Java 21) and `requirements-xiyan.txt` (Python 3.12).

All builders take `--questions`, `--tables`, `--db-dir`, `--out` and write `{"question id": text}`.

```bash
python -m baselines.rows3 --dataset bird_dev --questions dev.json --tables dev_tables.json --db-dir dev_databases --out results/rows3.json
python -m baselines.codes --upstream path/to/codes --questions dev.json --tables dev_tables.json --db-dir dev_databases --out results/codes.json
python -m baselines.mschema --upstream path/to/XiYan-DBDescGen --dataset bird_dev --questions dev.json --tables dev_tables.json --db-dir dev_databases --out results/mschema.json
```

M-Schema + DB-Probe (DB-Probe values as the M-Schema examples):

```bash
python scripts/build_hints.py --questions dev.json --tables dev_tables.json --db-dir dev_databases --out results/probe.json
python -m baselines.mschema --upstream path/to/XiYan-DBDescGen --dataset bird_dev --probe-hints results/probe.json --questions dev.json --tables dev_tables.json --db-dir dev_databases --out results/mschema_probe.json
```

DBDescGen (generate once per database, then convert):

```bash
python -m baselines.dbdescgen_generate --upstream path/to/XiYan-DBDescGen --model qwen --db dev_databases/superhero/superhero.sqlite --db-id superhero --out-dir results/desc
python -m baselines.dbdescgen_hint --generated-dir results/desc --questions dev.json --tables dev_tables.json --db-dir dev_databases --out results/dbdescgen.json
```

The paper's Qwen server used `--max-model-len 8192`; three BIRD dev databases (california_schools,
card_games, european_football_2) needed 16384 for description generation.

Then generate SQL: `--condition hints` for ROWS3, CodeS and DBDescGen, `--condition schema` for M-Schema.

```bash
python scripts/generate.py --model qwen --condition hints --file results/rows3.json --questions dev.json --tables dev_tables.json --db-dir dev_databases --out results/rows3_qwen.jsonl
```

## Agreement with the experiments

Inputs rebuilt with this code, compared with the inputs used in the paper:

| Input | BIRD dev (1,534) | KaggleDBQA (185) |
|---|---|---|
| ROWS3 | identical | identical |
| CodeS | identical | identical |
| M-Schema | identical | identical |
| M-Schema + DB-Probe | identical | identical |
| DBDescGen hint from the stored descriptions (Qwen and Luna) | identical | identical |

The descriptions themselves were not regenerated: LLM output is not guaranteed to repeat, and
`dbdescgen_generate.py` has only been run against a stand-in model server. The stored descriptions are
not part of this repository.
