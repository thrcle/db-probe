"""Write the DB-Probe hint of every question to a JSON file {"<question id>": hint}."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.common import db_path, load, parser, write_new  # noqa: E402
from dbprobe import DBProbe  # noqa: E402


def main():
    args = parser(__doc__).parse_args()
    by_db, schemas = load(args)
    probe, out = DBProbe(), {}
    for db, questions in by_db.items():
        index = probe.build_index(db_path(args, db), schemas[db])
        out.update({str(q["qid"]): probe.hint(index, q["question"]) for q in questions})
        print(db, len(questions), flush=True)
    write_new(args.out, out)


if __name__ == "__main__":
    main()
