# DB-Probe

Database exploration-based hint generation for Text-to-SQL.

For every text column, DB-Probe picks the stored values most similar to the question and puts them in the
prompt, so the SQL generator can write literals the way the database stores them ("blonde" → `Blond`).
It needs an embedding model only; no LLM is called to build the hint.

## Method

1. **Index** – up to 10,000 most frequent distinct values per text column (stripped, deduplicated).
2. **Spans** – every 1–6 word phrase of the question.
3. **Score** – for each value, the best character-trigram Jaccard and the best embedding cosine
   (bge-large-en-v1.5) over all spans.
4. **Select** – fuse the two per-column rankings with reciprocal rank fusion (k=60), keep the top 5.
5. **Hint** – one `table.column: v1 | v2 | …` line per column, in schema order. Values are cut at 40 characters.

Text columns are the columns typed `text` in a Spider/BIRD style `tables.json`.

## Use

```bash
pip install -r requirements.txt
```

```bash
python -m dbprobe --db superhero.sqlite --tables dev_tables.json --db-id superhero --question "How many superheroes with blonde hair are there?"
```

```python
from dbprobe import DBProbe

probe = DBProbe()
index = probe.build_index("my.sqlite", schema)   # one entry of tables.json
hint = probe.hint(index, "How many superheroes with blonde hair are there?")
```

## Agreement with the experiments

Hints rebuilt with this code were compared with the hints stored from the paper's experiment:

| Dataset | Questions | Identical |
|---|---:|---:|
| BIRD dev | 1,534 | 1,534 |
| KaggleDBQA test | 185 | 185 |

Checked on an RTX 5080 (fp16). On other hardware, embedding rounding may change the order of close values.
`scripts/compare_hints.py` runs this comparison; the reference hints are not part of this repository.

## Data

BIRD and KaggleDBQA are not redistributed here. Download them from their official sources.
The database files are opened read-only.

## Status

Core method only. SQL generation, evaluation and baseline code are not included yet. No license has been chosen.
