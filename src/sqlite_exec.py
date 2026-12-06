"""In-memory SQLite execution sandbox and SQL evaluation metrics."""

from collections import Counter
import json
import random
import re
import sqlite3
import time

from sqlglot import exp, parse_one
from sqlglot.errors import ParseError

from src.config import SANITY_CASES_PATH, SEED

_FLIP_OP = {
    "=": "=",
    "!=": "!=",
    ">": "<",
    ">=": "<=",
    "<": ">",
    "<=": ">=",
}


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
            # Include neighbors so strict inequalities (<, >) still match random pool rows.
            int_literals.extend([val - 1, val, val + 1, val + 10])

    return list(dict.fromkeys(int_literals)), list(dict.fromkeys(float_literals)), list(dict.fromkeys(text_literals))


def _literal_value(node: exp.Expression) -> tuple[str, int | float | str] | None:
    if isinstance(node, exp.Literal):
        if node.is_string:
            return "text", node.this
        if node.is_number:
            if "." in node.this:
                return "float", float(node.this)
            return "int", int(node.this)
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal) and node.this.is_number:
        if "." in node.this.this:
            return "float", -float(node.this.this)
        return "int", -int(node.this.this)
    return None


def _extract_where_conditions(gold_sql: str) -> list[tuple[str | None, str, str, str, int | float | str]]:
    """Parse WHERE predicates as (table_or_none, column, op, val_kind, literal)."""
    try:
        tree = parse_one(gold_sql, read="sqlite")
    except ParseError:
        return []

    where = tree.find(exp.Where)
    if where is None:
        return []

    alias_map = {}
    for tbl in tree.find_all(exp.Table):
        if tbl.name:
            tname = tbl.name.lower()
            alias_map[tname] = tname
            if tbl.alias:
                alias_map[tbl.alias.lower()] = tname

    cmp_types = {
        exp.EQ: "=",
        exp.NEQ: "!=",
        exp.GT: ">",
        exp.GTE: ">=",
        exp.LT: "<",
        exp.LTE: "<=",
        exp.Like: "LIKE",
        exp.ILike: "LIKE",
    }

    conditions = []

    def _walk(node: exp.Expression) -> None:
        if isinstance(node, exp.Paren):
            _walk(node.this)
            return
        if isinstance(node, exp.And):
            _walk(node.left)
            _walk(node.right)
            return

        op = cmp_types.get(type(node))
        if op is None:
            return

        left, right = node.left, node.right
        if isinstance(left, exp.Column):
            lit = _literal_value(right)
            col_node = left
        elif isinstance(right, exp.Column) and op in _FLIP_OP:
            lit = _literal_value(left)
            col_node = right
            op = _FLIP_OP[op]
        else:
            return

        if lit is None or not col_node.name:
            return

        tbl_name = alias_map.get(col_node.table.lower(), col_node.table.lower()) if col_node.table else None
        conditions.append((tbl_name, col_node.name.lower(), op, lit[0], lit[1]))

    _walk(where.this)
    return conditions


def _coerce_numeric(val: int | float, col_kind: str) -> int | float:
    return int(round(val)) if col_kind == "int" else round(float(val), 2)


def _satisfy_value(
    col_conds: list[tuple[str, str, int | float | str]],
    col_kind: str,
    rng: random.Random,
):
    for op, _, lit in col_conds:
        if op == "=":
            return lit
        if op == "LIKE":
            return str(lit).replace("%", "test").replace("_", "a")

    if col_kind in ("int", "float"):
        low, low_strict = None, False
        high, high_strict = None, False
        neq_vals = set()

        for op, _, lit in col_conds:
            if isinstance(lit, str):
                continue
            if op == ">":
                if low is None or lit >= low:
                    low, low_strict = lit, True
            elif op == ">=":
                if low is None or lit > low:
                    low, low_strict = lit, False
            elif op == "<":
                if high is None or lit <= high:
                    high, high_strict = lit, True
            elif op == "<=":
                if high is None or lit < high:
                    high, high_strict = lit, False
            elif op == "!=":
                neq_vals.add(lit)

        if low is not None and high is not None:
            mid = (low + high) / 2
            candidate = _coerce_numeric(mid, col_kind)
            if low_strict and candidate <= low:
                candidate = _coerce_numeric(low + 1, col_kind)
            if high_strict and candidate >= high:
                candidate = _coerce_numeric(high - 1, col_kind)
            return candidate
        if low is not None:
            delta = rng.choice([1, 5, 10]) if col_kind == "int" else rng.choice([0.5, 1.0, 5.0])
            offset = delta if low_strict else rng.choice([0, delta])
            return _coerce_numeric(low + offset, col_kind)
        if high is not None:
            delta = rng.choice([1, 5, 10]) if col_kind == "int" else rng.choice([0.5, 1.0, 5.0])
            offset = delta if high_strict else rng.choice([0, delta])
            return _coerce_numeric(high - offset, col_kind)
        if neq_vals:
            val = next(iter(neq_vals))
            return _coerce_numeric(val + 1, col_kind)

    op, _, lit = col_conds[0]
    text_lit = str(lit)
    if op == "!=":
        return f"{text_lit}_other"
    if op == ">":
        return f"{text_lit}z"
    if op == "<":
        return "" if text_lit else "a"
    return text_lit


def _violate_value(op: str, lit: int | float | str, col_kind: str):
    if col_kind in ("int", "float") and not isinstance(lit, str):
        if op in ("=", ">=", ">"):
            return _coerce_numeric(lit - 1, col_kind)
        if op in ("<", "<=", "!="):
            return _coerce_numeric(lit + 1, col_kind) if op != "!=" else lit
    text_lit = str(lit)
    if op == "!=":
        return text_lit
    if op == "LIKE":
        return "__nomatch__"
    return f"{text_lit}_other"


def _fill_pool_value(
    col_kind: str,
    is_pk: int,
    pk_counter: int,
    int_pool: list[int],
    float_pool: list[float],
    text_pool: list[str],
    rng: random.Random,
):
    if col_kind == "int":
        return pk_counter if is_pk else rng.choice(int_pool)
    if col_kind == "float":
        return rng.choice(float_pool)
    if is_pk:
        return f"{rng.choice(text_pool)}_{pk_counter}"
    return rng.choice(text_pool)


def _get_schema_identifiers(db: sqlite3.Connection) -> set[str]:
    identifiers = set()
    tables = [
        row[0]
        for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    ]
    for table in tables:
        identifiers.add(table.lower())
        safe_table = table.replace('"', '""')
        for col in db.execute(f'PRAGMA table_info("{safe_table}")').fetchall():
            identifiers.add(col[1].lower())
    return identifiers


def _rewrite_double_quotes(sql: str, identifiers: set[str]) -> str:
    """Convert non-identifier double-quoted tokens into single-quoted SQL string literals."""
    def _replace(match: re.Match) -> str:
        if match.group(1) is not None:
            return match.group(0)
        raw_inner = match.group(2).replace('""', '"')
        if raw_inner.lower() in identifiers:
            return match.group(0)
        escaped = raw_inner.replace("'", "''")
        return f"'{escaped}'"

    return re.sub(r"('(?:[^']|'')*')|\"((?:[^\"]|\"\")*)\"", _replace, sql)


_TEXT_TYPE_RE = re.compile(
    r"^(\s*(?:\"(?:[^\"]|\"\")+\"|`[^`]+`|\[[^\]]+\]|\S+)\s+)"
    r"((?:TEXT|VARCHAR|NVARCHAR|NCHAR|CLOB|CHARACTER\s+VARYING|CHARACTER|CHAR)"
    r"(?:\s*\(\s*\d+(?:\s*,\s*\d+)?\s*\))?)"
    r"(.*)$",
    re.IGNORECASE | re.DOTALL,
)
_TABLE_CONSTRAINT_RE = re.compile(
    r"^\s*(?:PRIMARY\s+KEY|FOREIGN\s+KEY|UNIQUE|CHECK|CONSTRAINT)\b",
    re.IGNORECASE,
)
_CREATE_TABLE_HEAD_RE = re.compile(
    r"CREATE\s+(?:TEMP\s+|TEMPORARY\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
    r"(?:\"(?:[^\"]|\"\")*\"|`[^`]*`|\[[^\]]*\]|[^\s(]+)\s*\(",
    re.IGNORECASE,
)


def _split_top_level_commas(text: str) -> list[str]:
    parts = []
    start = 0
    depth = 0
    quote = None
    i = 0
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == quote:
                if i + 1 < len(text) and text[i + 1] == quote:
                    i += 1
                else:
                    quote = None
        elif ch in ("'", '"', "`"):
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
        i += 1
    parts.append(text[start:])
    return parts


def _add_collate_nocase(schema_sql: str) -> str:
    """Append COLLATE NOCASE to text columns so SQLite text comparisons ignore case."""
    out = []
    pos = 0
    while pos < len(schema_sql):
        match = _CREATE_TABLE_HEAD_RE.search(schema_sql, pos)
        if not match:
            out.append(schema_sql[pos:])
            break

        out.append(schema_sql[pos : match.end()])
        body_start = match.end()
        depth = 1
        quote = None
        i = body_start
        while i < len(schema_sql) and depth > 0:
            ch = schema_sql[i]
            if quote:
                if ch == quote:
                    if i + 1 < len(schema_sql) and schema_sql[i + 1] == quote:
                        i += 1
                    else:
                        quote = None
            elif ch in ("'", '"', "`"):
                quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            i += 1

        if depth != 0:
            out.append(schema_sql[body_start:])
            break

        body = schema_sql[body_start : i - 1]
        new_items = []
        for item in _split_top_level_commas(body):
            if _TABLE_CONSTRAINT_RE.match(item):
                new_items.append(item)
                continue
            col_match = _TEXT_TYPE_RE.match(item)
            if col_match and "COLLATE" not in col_match.group(3).upper():
                new_items.append(
                    f"{col_match.group(1)}{col_match.group(2)} COLLATE NOCASE{col_match.group(3)}"
                )
            else:
                new_items.append(item)

        out.append(",".join(new_items) + ")")
        pos = i

    return "".join(out)


def build_db(
    schema_sql: str,
    gold_sql: str,
    seed: int = SEED,
    case_insensitive: bool = True,
) -> sqlite3.Connection:
    """Create an in-memory SQLite DB from schema_sql and populate witness and random rows."""
    db = sqlite3.connect(":memory:")
    normalized_schema = re.sub(r"\)\s*(CREATE\s+TABLE)", r"); \1", schema_sql, flags=re.IGNORECASE)
    if case_insensitive:
        normalized_schema = _add_collate_nocase(normalized_schema)
    try:
        db.executescript(normalized_schema)
    except sqlite3.Error:
        db.close()
        raise

    identifiers = _get_schema_identifiers(db)
    rewritten_gold = _rewrite_double_quotes(gold_sql, identifiers)

    rng = random.Random(seed)
    gold_ints, gold_floats, gold_texts = _extract_gold_literals(rewritten_gold)
    where_conds = _extract_where_conditions(rewritten_gold)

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
        col_lower = [col[1].lower() for col in cols]
        col_set = set(col_lower)
        placeholders = ", ".join(["?"] * len(cols))
        insert_sql = f'INSERT INTO "{safe_table}" ({", ".join(col_names)}) VALUES ({placeholders})'

        table_conds = [
            (col_name, op, val_kind, lit)
            for tbl_name, col_name, op, val_kind, lit in where_conds
            if col_name in col_set and (tbl_name is None or tbl_name == table.lower())
        ]

        rows_to_insert = []
        pk_counter = 1

        if table_conds:
            conds_by_col = {}
            for col_name, op, val_kind, lit in table_conds:
                conds_by_col.setdefault(col_name, []).append((op, val_kind, lit))

            # Witness rows satisfy every parsed WHERE condition for this table.
            for _ in range(rng.randint(3, 5)):
                row_values = []
                for idx, (_, _, col_type, _, _, is_pk) in enumerate(cols):
                    kind = _column_kind(col_type)
                    cname = col_lower[idx]
                    if cname in conds_by_col:
                        val = _satisfy_value(conds_by_col[cname], kind, rng)
                    else:
                        val = _fill_pool_value(kind, is_pk, pk_counter, int_pool, float_pool, text_pool, rng)
                    row_values.append(val)
                pk_counter += 1
                rows_to_insert.append(row_values)

            # Partial rows violate one condition at a time so missing/wrong filters diverge.
            for violate_idx in range(len(table_conds)):
                violate_col, violate_op, _, violate_lit = table_conds[violate_idx]
                row_values = []
                for idx, (_, _, col_type, _, _, is_pk) in enumerate(cols):
                    kind = _column_kind(col_type)
                    cname = col_lower[idx]
                    if cname == violate_col:
                        val = _violate_value(violate_op, violate_lit, kind)
                    elif cname in conds_by_col:
                        val = _satisfy_value(conds_by_col[cname], kind, rng)
                    else:
                        val = _fill_pool_value(kind, is_pk, pk_counter, int_pool, float_pool, text_pool, rng)
                    row_values.append(val)
                pk_counter += 1
                rows_to_insert.append(row_values)

        n_random = rng.randint(30, 50)
        for _ in range(n_random):
            row_values = []
            for _, _, col_type, _, _, is_pk in cols:
                kind = _column_kind(col_type)
                row_values.append(
                    _fill_pool_value(kind, is_pk, pk_counter, int_pool, float_pool, text_pool, rng)
                )
            pk_counter += 1
            rows_to_insert.append(row_values)

        for row_values in rows_to_insert:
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
    return [tuple(round(v, 6) if isinstance(v, float) else v for v in row) for row in rows]


def results_match(pred_rows: list[tuple], gold_rows: list[tuple], ordered: bool = False) -> bool:
    """Compare query results as ordered lists or unordered multisets with rounded floats."""
    norm_pred = _normalize_rows(pred_rows)
    norm_gold = _normalize_rows(gold_rows)
    if ordered:
        return norm_pred == norm_gold
    return Counter(norm_pred) == Counter(norm_gold)


def exec_accuracy_for_example(
    schema: str,
    gold: str,
    pred: str,
    seed: int = SEED,
    case_insensitive: bool = True,
) -> str:
    """Return 'match', 'mismatch', 'invalid_sql', 'gold_empty', or 'schema_error'."""
    try:
        db = build_db(schema, gold, seed=seed, case_insensitive=case_insensitive)
    except sqlite3.Error:
        return "schema_error"

    try:
        identifiers = _get_schema_identifiers(db)
        rewritten_gold = _rewrite_double_quotes(gold, identifiers)
        rewritten_pred = _rewrite_double_quotes(pred, identifiers)

        gold_rows, gold_err = run_query(db, rewritten_gold)
        if gold_err or not gold_rows or (len(gold_rows) == 1 and all(v is None for v in gold_rows[0])):
            return "gold_empty"

        pred_rows, pred_err = run_query(db, rewritten_pred)
        if pred_err or pred_rows is None:
            return "invalid_sql"

        has_order_by = bool(re.search(r"\bORDER\s+BY\b", rewritten_gold, re.IGNORECASE))
        return "match" if results_match(pred_rows, gold_rows, ordered=has_order_by) else "mismatch"
    finally:
        db.close()


def _schema_identifiers_from_sql(schema_sql: str) -> set[str]:
    db = sqlite3.connect(":memory:")
    normalized = re.sub(r"\)\s*(CREATE\s+TABLE)", r"); \1", schema_sql, flags=re.IGNORECASE)
    try:
        db.executescript(normalized)
        return _get_schema_identifiers(db)
    except sqlite3.Error:
        return set()
    finally:
        db.close()


def normalized_exact_match(pred: str, gold: str, schema: str | None = None) -> bool:
    """Compare SQL strings after normalizing quotes, whitespace, trailing semicolons, and unquoted case."""
    identifiers = _schema_identifiers_from_sql(schema) if schema else set()

    def _norm(sql: str) -> str:
        rewritten = _rewrite_double_quotes(sql, identifiers).strip().rstrip(";").strip()
        parts = re.split(r"('(?:[^']|'')*')", rewritten)
        normalized = []
        for part in parts:
            if len(part) >= 2 and part.startswith("'") and part.endswith("'"):
                # Keep quoted string literals exact in case and internal spacing.
                normalized.append(part)
            else:
                normalized.append(re.sub(r"\s+", " ", part.lower()))
        return "".join(normalized).strip()

    return _norm(pred) == _norm(gold)


def run_exact_match_checks() -> None:
    schema = "CREATE TABLE employees (name TEXT, dept TEXT)"
    checks = [
        (
            "quote_style_and_semicolon",
            'SELECT "name" FROM employees WHERE dept = "HR";',
            "SELECT \"name\" FROM employees WHERE dept = 'HR'",
            True,
        ),
        (
            "different_where_value",
            "SELECT name FROM employees WHERE dept = 'HR'",
            "SELECT name FROM employees WHERE dept = 'IT'",
            False,
        ),
    ]
    for label, pred, gold, expect in checks:
        got = normalized_exact_match(pred, gold, schema=schema)
        assert got is expect, f"Exact-match check {label} failed: got={got}, expect={expect}"
        print(f"ExactMatch {label}: PASS (got={got}, expect={expect})")


def run_sanity_cases() -> None:
    cases = json.loads(SANITY_CASES_PATH.read_text(encoding="utf-8"))
    passed = 0
    failed = 0
    gold_empty = 0
    schema_error = 0

    for case in cases:
        verdict = exec_accuracy_for_example(case["schema"], case["gold"], case["pred"])
        if verdict == "gold_empty":
            gold_empty += 1
        elif verdict == "schema_error":
            schema_error += 1
        ok = verdict == case["expect"]
        if ok:
            passed += 1
        else:
            failed += 1
        status = "PASS" if ok else "FAIL"
        em = normalized_exact_match(case["pred"], case["gold"], schema=case["schema"])
        print(f"Case {case['id']}: {status} (got={verdict}, expect={case['expect']}, exact_match={em})")

    print(
        f"Summary: {passed} passed, {failed} failed, "
        f"{gold_empty} gold_empty skipped, {schema_error} schema_error skipped"
    )
    run_exact_match_checks()


if __name__ == "__main__":
    run_sanity_cases()
