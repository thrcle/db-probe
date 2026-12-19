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

## Install

Python 3.10 or newer. The first run downloads `BAAI/bge-large-en-v1.5` from Hugging Face.

```bash
pip install -r requirements.txt
```

## Build a hint

```bash
python -m dbprobe --db superhero.sqlite --tables dev_tables.json --db-id superhero --question "How many superheroes with blonde hair are there?"
```

```python
from dbprobe import DBProbe

probe = DBProbe()
index = probe.build_index("my.sqlite", schema)   # one entry of tables.json
hint = probe.hint(index, "How many superheroes with blonde hair are there?")
```

## Results

Recompute the table from the stored per-question outcomes (no model or database needed):

```bash
python scripts/table2.py
```

Execute the stored SQL again against the databases:

```bash
python scripts/rescore.py --dataset bird_dev --gold dev.json --db-dir dev_databases
```

Generate new SQL (Qwen3-14B-AWQ on a local vLLM server, or gpt-6-luna with `OPENAI_API_KEY`):

```bash
python scripts/generate.py --model qwen --condition db-probe --questions dev.json --tables dev_tables.json --db-dir dev_databases --out results/run.jsonl
```

For KaggleDBQA, build its `tables.json` first with `scripts/make_kaggle_tables.py`.

### About the stored results

- `results/predictions/<model>__<dataset>__<condition>.jsonl`: question id, database, predicted SQL, EX, execution status.
- Baseline rows (DBDescGen, M-Schema, ROWS3, CodeS) are reimplementations with the same generator and prompt,
  not numbers reported by the original authors.
- Each cell is a **single run**. The hosted model's answers vary between runs, so a new generation will not
  match exactly. For Kaggle / Luna the paper also reports a three-run average.
- EX compares result rows after trimming and lower-casing values; row order counts only when the gold SQL
  has ORDER BY, and duplicate rows count. This differs from the official BIRD evaluation.
- The "evidence" condition on KaggleDBQA (database documentation) was limited to 1,000 tokens, which cut
  34 of 185 questions.

## Limitations

- **English only.** Trigram matching keeps only `a-z0-9` (`dbprobe/score.py`), so non-ASCII text such as
  Korean or accented letters gets a Jaccard score of 0, and the embedding model is the English `bge-large-en-v1.5`.
- **Truncated index.** Each column indexes at most 10,000 distinct values, most frequent first. For columns
  where most values occur once, which values are kept is not defined, so the right literal can be missing.
- **Hardware.** Embeddings are fp16 on GPU and fp32 on CPU, so near-ties can rank differently between
  machines. `scripts/compare_hints.py` compares hints built in two environments.
- **Small samples.** KaggleDBQA has 185 questions, so differences of a few points are within noise.
  Results are single runs; confidence intervals resample questions only and are not corrected for the
  number of comparisons.

## Data

BIRD and KaggleDBQA are not redistributed here. Download them from their official sources.
The database files are opened read-only.

## Status

Hint building, prompt, generation, scoring and the four baselines ([baselines/](baselines/README.md)) are
included.

## License

[Apache License 2.0](LICENSE). The upstream projects and datasets keep their own licenses.
