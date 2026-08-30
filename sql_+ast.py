"""
sql_ast_hash.py

Parses a SQL query with sqlglot, extracts key structural components
(tables, select columns, filters, group by, order by, limit, joins,
window functions, CTEs, unions, distinct/aggregates), strips out
literals/parameters to produce a normalized "skeleton" query, and
returns a stable hash of that skeleton for exact/near-duplicate
template matching.

Usage:
    python sql_ast_hash.py
    (or import extract_sql_info() / hash_sql() into your tool)
"""

import hashlib
import json

import sqlglot
from sqlglot import exp


def _strip_literals(tree: exp.Expression) -> exp.Expression:
    """Replace every literal value (numbers, strings, booleans, nulls)
    and every bind parameter/placeholder with a generic '?' placeholder,
    so queries that differ only in their literal values normalize to the
    same skeleton."""
    tree = tree.copy()
    for node in tree.find_all(exp.Literal, exp.Parameter, exp.Placeholder):
        node.replace(exp.Var(this="?"))
    return tree

def _strip_aliases(sql: str, dialect: str) -> exp.Expression:
    tree = sqlglot.parse_one(sql, read=dialect)

    # Remove SELECT-list aliases (AS order_count, AS lifetime_value, etc.)
    for alias in tree.find_all(exp.Alias):
        alias.replace(alias.this)

    # Remove table aliases (customers AS c -> customers), and rewrite any
    # column references that used the alias back to the table name
    for table in tree.find_all(exp.Table):
        if table.alias:
            old_alias = table.alias
            table.set("alias", None)
            for col in tree.find_all(exp.Column):
                if col.table == old_alias:
                    col.set("table", table.name)

    return tree
def _col_name(col_expr: exp.Expression) -> str:
    """Best-effort readable name for a SELECT expression (handles aliases,
    functions, star, etc.)."""
    if isinstance(col_expr, exp.Alias):
        return col_expr.alias_or_name
    return col_expr.sql(dialect=None)


def extract_sql_info(sql: str, dialect: str = "postgres") -> dict:
    """Parse SQL and pull out the structural pieces we care about."""
    tree = sqlglot.parse_one(sql, read=dialect)

    info = {
        "tables": [],
        "select_columns": [],
        "filters": [],
        "group_by": [],
        "having": [],
        "order_by": [],
        "limit": None,
        "offset": None,
        "joins": [],
        "window_functions": [],
        "aggregates": [],
        "ctes": [],
        "is_distinct": False,
        "set_operation": None,   # UNION / INTERSECT / EXCEPT
        "subqueries": 0,
    }

    # --- Tables (including those referenced only inside joins/subqueries) ---
    info["tables"] = sorted({t.name for t in tree.find_all(exp.Table) if t.name})

    # --- CTEs (WITH ... AS (...)) ---
    info["ctes"] = [cte.alias_or_name for cte in tree.find_all(exp.CTE)]

    # --- Set operations (UNION / INTERSECT / EXCEPT) ---
    for op_type in (exp.Union, exp.Intersect, exp.Except):
        if isinstance(tree, op_type) or tree.find(op_type):
            info["set_operation"] = op_type.__name__.upper()
            break

    # Work on the primary SELECT (first one found) for column/clause-level detail
    select = tree.find(exp.Select)
    if select:
        info["is_distinct"] = select.args.get("distinct") is not None

        # --- Select columns ---
        info["select_columns"] = [_col_name(e) for e in select.expressions]

        # --- Joins ---
        for j in select.find_all(exp.Join):
            join_table = j.this.name if j.this else None
            info["joins"].append({
                "type": (j.kind or "INNER"),
                "table": join_table,
                "on": j.args["on"].sql() if j.args.get("on") else None,
            })

        # --- WHERE filters ---
        where = select.args.get("where")
        if where:
            # flatten AND-connected conditions into separate filter strings
            conditions = list(where.this.flatten()) if isinstance(where.this, exp.And) else [where.this]
            info["filters"] = [c.sql() for c in conditions]

        # --- GROUP BY ---
        group = select.args.get("group")
        if group:
            info["group_by"] = [e.sql() for e in group.expressions]

        # --- HAVING ---
        having = select.args.get("having")
        if having:
            info["having"] = [having.this.sql()]

        # --- ORDER BY ---
        order = select.args.get("order")
        if order:
            info["order_by"] = [e.sql() for e in order.expressions]

        # --- LIMIT / OFFSET ---
        limit = select.args.get("limit")
        if limit:
            info["limit"] = limit.expression.sql()
        offset = select.args.get("offset")
        if offset:
            info["offset"] = offset.expression.sql()

    # --- Window functions (OVER (...)) anywhere in the query ---
    info["window_functions"] = [w.sql() for w in tree.find_all(exp.Window)]

    # --- Aggregate functions (COUNT, SUM, AVG, MIN, MAX, etc.) ---
    agg_types = (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max)
    info["aggregates"] = [a.sql() for a in tree.find_all(*agg_types)]

    # --- Subqueries (nested SELECTs, excluding the outer one itself) ---
    info["subqueries"] = len(list(tree.find_all(exp.Subquery)))

    return info


def build_skeleton(sql: str, dialect: str = "postgres") -> str:
    """Strip literals/parameters and return a normalized SQL skeleton string."""
    tree = sqlglot.parse_one(sql, read=dialect)
    stripped = _strip_literals(tree)
    normed = _strip_literals(tree)
    # normalize=True produces consistent casing/formatting so that
    # cosmetic differences (case, whitespace, quoting) don't affect the hash
    return stripped.sql(dialect=dialect, normalize=True, pretty=False)


def hash_sql(sql: str, dialect: str = "postgres") -> str:
    """Return a stable sha256 hash of the literal-stripped, normalized skeleton."""
    skeleton = build_skeleton(sql, dialect=dialect)
    return hashlib.sha256(skeleton.encode("utf-8")).hexdigest()


def analyze(sql: str, dialect: str = "postgres") -> dict:
    """Convenience wrapper: returns skeleton, hash, and extracted components together."""
    return {
        "skeleton": build_skeleton(sql, dialect=dialect),
        "ast_hash": hash_sql(sql, dialect=dialect),
        "components": extract_sql_info(sql, dialect=dialect),
        "normed": _strip_aliases(sql, dialect=dialect),
    }


if __name__ == "__main__":
    sample_sql = """
    SELECT c.customer_id, c.name, COUNT(o.id) AS order_count,
           SUM(o.total) AS lifetime_value,
           RANK() OVER (PARTITION BY c.region ORDER BY SUM(o.total) DESC) AS region_rank
    FROM customers c
    JOIN orders o ON o.customer_id = c.customer_id
    WHERE o.created_at > '2024-01-01' AND o.status = 'completed'
    GROUP BY c.customer_id, c.name, c.region
    HAVING COUNT(o.id) > 3
    ORDER BY lifetime_value DESC
    LIMIT 50
    """

    result = analyze(sample_sql)
    print(json.dumps(result, indent=2, default=str))

    # Demonstrate that a query differing only in literals hashes the same
    sample_sql_2 = sample_sql.replace("2024-01-01", "2023-06-15").replace("3", "5").replace("50", "100")
    print("\nSame skeleton hash for literal-only variation?",
          hash_sql(sample_sql) == hash_sql(sample_sql_2))