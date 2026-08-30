"""
sql_simhash.py

SimHash for approximate structural similarity between SQL queries.

Unlike SHA-256 (used for exact-match hashing), SimHash is a
locality-sensitive hash: similar inputs produce hashes that differ
in only a few bits, so similarity = how close two hashes are in
Hamming distance, not whether they're identical.

Works directly off the `components` dict produced by extract_sql_info()
in sql_ast_hash.py.
"""

import hashlib
from itertools import combinations


# ---------------------------------------------------------------------------
# 1. Turn extracted SQL components into weighted "features" (shingles)
# ---------------------------------------------------------------------------

def sql_features(components: dict) -> dict:
    """
    Convert extracted SQL components into a dict of {feature: weight}.
    Weight lets you emphasize structurally important features
    (e.g. tables/joins) over less important ones (e.g. column order).
    """
    features: dict[str, float] = {}

    def add(feature: str, weight: float = 1.0):
        features[feature] = features.get(feature, 0.0) + weight

    for t in components.get("tables", []):
        add(f"table:{t}", weight=3.0)          # tables matter most

    for j in components.get("joins", []):
        add(f"join:{j.get('table')}:{j.get('type')}", weight=2.5)

    def strip_alias(col_ref: str) -> str:
        """'o.created_at' -> 'created_at' — drop the table alias prefix so
        alias naming (c/x, o/y, ...) doesn't affect the feature set."""
        return col_ref.split(".")[-1] if col_ref else col_ref

    for g in components.get("group_by", []):
        add(f"groupby:{strip_alias(g)}", weight=2.0)

    for f in components.get("filters", []):
        # use just the left-hand side (column) so literal differences
        # and alias naming don't create spurious feature mismatches
        col = f.split()[0] if f else f
        add(f"filter_col:{strip_alias(col)}", weight=1.5)

    for o in components.get("order_by", []):
        add(f"orderby:{strip_alias(o)}", weight=1.0)

    for w in components.get("window_functions", []):
        add(f"window:{w.split('(')[0]}", weight=2.0)   # function name only

    for a in components.get("aggregates", []):
        add(f"agg:{a.split('(')[0]}", weight=1.5)

    if components.get("is_distinct"):
        add("distinct", weight=1.0)

    if components.get("set_operation"):
        add(f"setop:{components['set_operation']}", weight=2.0)

    for cte in components.get("ctes", []):
        add(f"cte:{cte}", weight=1.5)

    add(f"select_col_count:{len(components.get('select_columns', []))}", weight=0.5)

    return features


# ---------------------------------------------------------------------------
# 2. SimHash core
# ---------------------------------------------------------------------------

HASH_BITS = 64


def _feature_hash(feature: str) -> int:
    """Hash a single feature string to a HASH_BITS-bit integer."""
    digest = hashlib.sha256(feature.encode("utf-8")).digest()
    return int.from_bytes(digest[: HASH_BITS // 8], byteorder="big")


def simhash(features: dict) -> int:
    """
    Compute a SimHash fingerprint from {feature: weight}.
    Returns a HASH_BITS-bit integer.
    """
    v = [0.0] * HASH_BITS

    for feature, weight in features.items():
        h = _feature_hash(feature)
        for bit in range(HASH_BITS):
            if (h >> bit) & 1:
                v[bit] += weight
            else:
                v[bit] -= weight

    fingerprint = 0
    for bit in range(HASH_BITS):
        if v[bit] > 0:
            fingerprint |= (1 << bit)

    return fingerprint


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Number of differing bits between two SimHash fingerprints."""
    return bin(hash_a ^ hash_b).count("1")


def similarity_score(hash_a: int, hash_b: int, bits: int = HASH_BITS) -> float:
    """Convert Hamming distance to a 0.0-1.0 similarity score (1.0 = identical)."""
    return 1.0 - (hamming_distance(hash_a, hash_b) / bits)


# ---------------------------------------------------------------------------
# 3. Convenience wrapper: components -> fingerprint, ready to store as e.g.
#    a BIGINT column in Postgres (fingerprint fits in a signed/unsigned 64-bit int)
# ---------------------------------------------------------------------------

def sql_simhash(components: dict) -> int:
    return simhash(sql_features(components))


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from sql_ast_hash import extract_sql_info

    query_a = """
    SELECT c.customer_id, c.name, COUNT(o.id) AS order_count, SUM(o.total)
    FROM customers c
    JOIN orders o ON o.customer_id = c.customer_id
    WHERE o.created_at > '2024-01-01' AND o.status = 'completed'
    GROUP BY c.customer_id, c.name
    ORDER BY order_count DESC
    LIMIT 50
    """

    # Same structure, different literals + different alias names -> should be very close
    query_b = """
    SELECT x.customer_id, x.name, COUNT(y.id) AS order_count, SUM(y.total)
    FROM customers x
    JOIN orders y ON y.customer_id = x.customer_id
    WHERE y.created_at > '2023-06-01' AND y.status = 'pending'
    GROUP BY x.customer_id, x.name
    ORDER BY order_count DESC
    LIMIT 100
    """

    # Structurally different query (different tables/joins/group by) -> should be far
    query_c = """
    SELECT p.product_id, p.category, AVG(r.rating)
    FROM products p
    LEFT JOIN reviews r ON r.product_id = p.product_id
    WHERE p.active = true
    GROUP BY p.product_id, p.category
    """

    comp_a = extract_sql_info(query_a)
    comp_b = extract_sql_info(query_b)
    comp_c = extract_sql_info(query_c)

    hash_a = sql_simhash(comp_a)
    hash_b = sql_simhash(comp_b)
    hash_c = sql_simhash(comp_c)

    print(f"hash_a: {hash_a:064b}")
    print(f"hash_b: {hash_b:064b}")
    print(f"hash_c: {hash_c:064b}")
    print()
    print(f"A vs B (same structure, diff literals/aliases) -> "
          f"hamming={hamming_distance(hash_a, hash_b)}, "
          f"similarity={similarity_score(hash_a, hash_b):.3f}")
    print(f"A vs C (different query structure)             -> "
          f"hamming={hamming_distance(hash_a, hash_c)}, "
          f"similarity={similarity_score(hash_a, hash_c):.3f}")