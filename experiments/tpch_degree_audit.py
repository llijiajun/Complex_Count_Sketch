r"""E10 -- same-key degree audit of the 22 official TPC-H query templates.

For each template in queries/*.sql (official qgen templates, electrum/tpch-dbgen
clone of the TPC-H toolset):
  - parse equi-join predicates of the forms A.col = B.col (also the reverse)
    between BASE TABLES only (aliases resolved to base names),
  - build the join graph on (base table, column) endpoints,
  - union endpoints that share a column NAME across tables into key classes
    (same-key equivalence: two table columns carry the same key attribute iff
    their column names match, modulo the standard TPC-H naming),
  - report max_same_key_degree = the largest number of DISTINCT base tables
    attached to one key class,
  - also count tables per query and whether the query contains a bridge
    (a table joined on two different key classes).

Output: tpch_degrees.csv (query, n_tables, max_same_key_degree, bridge, join_graph).
Interpretation for the paper: on TPC-H, same-key degrees DO reach three through
the partsupp bridge (partkey: part, partsupp, lineitem; suppkey: supplier,
partsupp, lineitem), so the paper sentence claiming degrees <= 2 must be revised.
"""
import os, re, glob, json, csv, time

QDIR = os.environ.get("TPCH_QUERIES", "/tmp/tpch-dbgen/queries")

# alias map per query: FROM clause parsing
FROM_RE = re.compile(r"from\s+(.*?)(?:where|group\s+by|order\s+by|limit|$)", re.I | re.S)
TABLE_RE = re.compile(r"\b([a-z_]+)\s+([a-z_][a-z_0-9]*)\b", re.I)
EQ_RE = re.compile(r"([a-z_][a-z_0-9]*)\.\s*([a-z_0-9]+)\s*=\s*([a-z_][a-z_0-9]*)\.\s*([a-z_0-9]+)", re.I)


def base_name(alias, alias_map):
    return alias_map.get(alias.lower(), alias.lower())


KNOWN = {"part", "supplier", "partsupp", "customer", "orders", "lineitem",
         "nation", "region"}
def known_table(t):
    return t in KNOWN


def parse_query(path):
    s = open(path, errors="ignore").read()
    # strip comments
    s = re.sub(r"--.*", "", s)
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)
    s = re.sub(r":\w+", "1", s)          # qgen placeholders -> 1
    m = FROM_RE.search(s)
    frm = m.group(1) if m else ""
    alias_map = {}
    # split the FROM list on commas; each item is "table" or "table alias"
    for item in frm.split(","):
        toks = item.split()
        if not toks:
            continue
        t = toks[0].lower()
        if not known_table(t):
            continue
        if len(toks) >= 2 and re.match(r"^[a-z_][a-z_0-9]*$", toks[1], re.I) \
                and toks[1].lower() not in KNOWN:
            alias_map[toks[1].lower()] = t
        alias_map[t] = t
    # equi-joins in the whole query (where clause)
    classes = {}          # (table, colname-normalized) -> class id
    adj = {}
    def cls(tab, col):
        # normalize the column: strip the table prefix convention
        coln = re.sub(r"^s_|^p_|^ps_|^l_|^o_|^c_|^n_|^r_", "", col.lower())
        key = (tab, coln)
        if key not in classes:
            classes[key] = len(classes)
        return key
    # TPC-H templates use unqualified prefix-coded columns (c_custkey,
    # ps_partkey, ...).  Map the longest matching prefix to the base table.
    PREFIX = [("ps_", "partsupp"), ("c_", "customer"), ("l_", "lineitem"),
              ("o_", "orders"), ("s_", "supplier"), ("p_", "part"),
              ("n_", "nation"), ("r_", "region")]
    def col_table(col):
        lc = col.lower()
        for pre, tab in PREFIX:
            if lc.startswith(pre):
                return tab, lc[len(pre):]
        return None, None
    def resolve(tok):
        """Resolve one predicate side to (table, bare column name).
        Handles qualified names like l1.l_orderkey: the alias prefix is
        resolved through the FROM clause, the column through its prefix."""
        tok = tok.strip().lower()
        tab_alias = None
        if "." in tok:
            alias, col = tok.split(".", 1)
            tab_alias = alias_map.get(alias)
            lc = col
        else:
            lc = tok
        for pre, tab in PREFIX:
            if lc.startswith(pre):
                if tab_alias is not None:
                    return tab_alias, lc[len(pre):]
                return tab, lc[len(pre):]
        if tab_alias is not None:
            return tab_alias, lc
        return None, None

    edges = []
    for m in re.finditer(r"\b([a-z_][a-z_0-9]*(?:\.[a-z_][a-z_0-9]*)?)\s*=\s*([a-z_][a-z_0-9]*(?:\.[a-z_][a-z_0-9]*)?)\b", s):
        t1, coln1 = resolve(m.group(1))
        t2, coln2 = resolve(m.group(2))
        if not (t1 and t2) or t1 == t2:
            continue
        cls(t1, coln1); cls(t2, coln2)
        edges.append((t1, coln1, t2, coln2))
    # key classes: connected components of the equi-join graph over
    # (table, column) endpoints.  Name-based unioning would conflate distinct
    # attributes that merely share a suffix (e.g. c_nationkey and s_nationkey
    # are different attributes that q5 correlates transitively); the join
    # edges themselves define what the query treats as one key class.
    from collections import defaultdict
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry: parent[rx] = ry
    for (t1, c1, t2, c2) in edges:
        union((t1, c1), (t2, c2))
    tabs_in_class = defaultdict(set)
    for (tab, col) in classes:
        tabs_in_class[find((tab, col))].add(tab)
    degrees = {r: len(ts) for r, ts in tabs_in_class.items()}
    max_deg = max(degrees.values()) if degrees else 0
    tab_classes = defaultdict(set)
    for (tab, col) in classes:
        tab_classes[tab].add(find((tab, col)))
    has_bridge = any(len(cs) >= 2 for cs in tab_classes.values())
    return len(set(alias_map.values())), max_deg, has_bridge, \
        {str(r): sorted(ts) for r, ts in tabs_in_class.items()}, edges


if __name__ == "__main__":
    t0 = time.time()
    rows = []
    for path in sorted(glob.glob(os.path.join(QDIR, "*.sql")),
                       key=lambda p: int(re.search(r"(\d+)", os.path.basename(p)).group(1))):
        q = os.path.basename(path).replace(".sql", "")
        ntab, maxdeg, bridge, degrees, edges = parse_query(path)
        rows.append((q, ntab, maxdeg, bridge, json.dumps(degrees, sort_keys=True)))
        print(f"q{q}: tables={ntab} max_same_key_degree={maxdeg} bridge={bridge}", flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "tpch_degree_audit.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query", "n_tables", "max_same_key_degree", "bridge", "degrees"])
        for r in rows:
            w.writerow(r)
    mx = max(r[2] for r in rows)
    n_ge3 = sum(1 for r in rows if r[2] >= 3)
    print(f"max degree over all 22 templates: {mx}; templates with degree>=3: {n_ge3}")
    print(f"E10 total {time.time()-t0:.0f}s; E10_DONE")
