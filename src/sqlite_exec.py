"""In-memory SQLite execution sandbox and SQL evaluation metrics."""

from collections import Counter
import json
import random
import re
import sqlite3
import time

from src.config import SANITY_CASES_PATH, SEED


def _column_kind(col_type: str) -> str:
    upper = col_type.upper()
    if "INT" in upper or "BOOL" in upper:
        return "int"
    if any(tok in upper for tok in ("REAL", "FLOA", "DOUB", "DEC", "NUM")):
        return "float"
    return "text"


def _extract_gold_literals(gold_sql: str) -> tuple[list[int], list[float], list[str]]:
    text_literals = [s.replace("''", "'") for s in re.findall(r"'((?:[^']|'')*)'", gold_sql)]
    no_strings = re.sub(r"'(?:[^']|'')*'", " ", gold_sql)

    int_literals = []
    float_literals = []
    for raw in re.findall(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])", no_strings):
        if "." in raw:
            val = float(raw)
            float_literals.extend([round(val - 1.0, 2), round(val, 2), round(val + 1.0, 2)])
        else:
            val = int(raw)
            # Include neighbors so strict inequalities (<, >) still match synthetic rows.
            int_literals.extend([val - 1, val, val + 1, val + 10])

    return list(dict.fromkeys(int_literals)), list(dict.fromkeys(float_literals)), list(dict.fromkeys(text_literals))


def build_db(schema_sql: str, gold_sql: str, seed: int = SEED) -> sqlite3.Connection:
    """Create an in-memory SQLite DB from schema_sql and populate synthetic rows."""
    db = sqlite3.connect(":memory:")
    normalized_schema = re.sub(r"\)\s*(CREATE\s+TABLE)", r"); \1", schema_sql, flags=re.IGNORECASE)
    db.executescript(normalized_schema)

    rng = random.Random(seed)
    gold_ints, gold_floats, gold_texts = _extract_gold_literals(gold_sql)

    int_pool = list(dict.fromkeys([1, 2, 3, 4, 5] + gold_ints))
    float_pool = list(dict.fromkeys([1.5, 2.5, 5.0, 10.0, 25.0] + gold_floats))
    text_pool = list(dict.fromkeys(["alpha", "beta", "gamma"] + gold_texts))

    tables = [
        row[0]
        for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    ]

    for table in tables:
        safe_table = table.replace('"', '""')
        cols = db.execute(f'PRAGMA table_info("{safe_table}")').fetchall()
        if not cols:
            continue

        col_names = [f'"{col[1].replace(chr(34), chr(34) * 2)}"' for col in cols]
        placeholders = ", ".join(["?"] * len(cols))
        insert_sql = f'INSERT INTO "{safe_table}" ({", ".join(col_names)}) VALUES ({placeholders})'

        n_rows = rng.randint(30, 50)
        for row_idx in range(n_rows):
            row_values = []
            # Bias early rows toward gold literals so compound WHERE filters hit rows.
            use_gold_bias = row_idx < 10
            for _, _, col_type, _, _, is_pk in cols:
                kind = _column_kind(col_type)
                if kind == "int":
                    if is_pk:
                        val = row_idx + 1
                    elif use_gold_bias and gold_ints:
                        val = rng.choice(gold_ints)
                    else:
                        val = rng.choice(int_pool)
                elif kind == "float":
                    if use_gold_bias and gold_floats:
                        val = rng.choice(gold_floats)
                    else:
                        val = rng.choice(float_pool)
                else:
                    if is_pk:
                        base = rng.choice(gold_texts) if gold_texts else "item"
                        val = f"{base}_{row_idx + 1}"
                    elif use_gold_bias and gold_texts:
                        val = rng.choice(gold_texts)
                    else:
                        val = rng.choice(text_pool)
                row_values.append(val)

            try:
                db.execute(insert_sql, row_values)
            except sqlite3.IntegrityError:
                continue

    db.commit()
    return db


def run_query(db: sqlite3.Connection, sql: str, timeout_sec: float = 2.0) -> tuple[list[tuple] | None, bool]:
    """Execute one SQL query with a timeout and return (rows, is_error)."""
    cleaned = sql.strip()
    if not cleaned:
        return None, True

    deadline = time.monotonic() + timeout_sec

    def _abort_on_timeout() -> int:
        return 1 if time.monotonic() > deadline else 0

    db.set_progress_handler(_abort_on_timeout, 10000)
    try:
        rows = db.execute(cleaned).fetchall()
        return rows, False
    except sqlite3.Error:
        return None, True
    finally:
        db.set_progress_handler(None, 0)


def _normalize_rows(rows: list[tuple]) -> list[tuple]:
    normalized = []
    for row in rows:
        normalized.append(tuple(round(v, 6) if isinstance(v, float) else v for v in row))
    return normalized


def results_match(pred_rows: list[tuple], gold_rows: list[tuple], ordered: bool = False) -> bool:
    """Compare query results as ordered lists or unordered multisets with rounded floats."""
    norm_pred = _normalize_rows(pred_rows)
    norm_gold = _normalize_rows(gold_rows)
    if ordered:
        return norm_pred == norm_gold
    return Counter(norm_pred) == Counter(norm_gold)


def exec_accuracy_for_example(schema: str, gold: str, pred: str, seed: int = SEED) -> str:
    """Return 'match', 'mismatch', 'invalid_sql', or 'gold_empty' for one example."""
    db = build_db(schema, gold, seed=seed)
    try:
        gold_rows, gold_err = run_query(db, gold)
        if gold_err or not gold_rows:
            return "gold_empty"

        pred_rows, pred_err = run_query(db, pred)
        if pred_err or pred_rows is None:
            return "invalid_sql"

        has_order_by = bool(re.search(r"\bORDER\s+BY\b", gold, re.IGNORECASE))
        return "match" if results_match(pred_rows, gold_rows, ordered=has_order_by) else "mismatch"
    finally:
        db.close()


def normalized_exact_match(pred: str, gold: str) -> bool:
    """Compare SQL strings after lowercasing, collapsing whitespace, and stripping trailing semicolons."""
    def _norm(sql: str) -> str:
        return " ".join(sql.strip().rstrip(";").lower().split())

    return _norm(pred) == _norm(gold)


def run_sanity_cases() -> None:
    cases = json.loads(SANITY_CASES_PATH.read_text(encoding="utf-8"))
    passed = 0
    failed = 0
    gold_empty = 0

    for case in cases:
        verdict = exec_accuracy_for_example(case["schema"], case["gold"], case["pred"])
        if verdict == "gold_empty":
            gold_empty += 1
        ok = verdict == case["expect"]
        if ok:
            passed += 1
        else:
            failed += 1
        status = "PASS" if ok else "FAIL"
        em = normalized_exact_match(case["pred"], case["gold"])
        print(f"Case {case['id']}: {status} (got={verdict}, expect={case['expect']}, exact_match={em})")

    print(f"Summary: {passed} passed, {failed} failed, {gold_empty} gold_empty skipped")


if __name__ == "__main__":
    run_sanity_cases()
