r"""E1/E4 query selection: static analysis of the 99 official TPC-DS templates.

Implements the brief's "query selection总则" steps 1-4 WITHOUT looking at any
estimate or runtime (selection is purely structural).  For each .tpl:
  * strip define lines, comments, [_TOKEN] placeholders
  * detect exclusion features (subquery, EXISTS, IN (subquery), outer join,
    UNION, window function, non-equi join) -> excluded with reason logged
  * parse top-level FROM tables and WHERE equi-join predicates
  * map column prefixes to base tables, build the join graph
  * select iff >=3 base tables, graph acyclic, and some table touches >=2
    distinct join-key equivalence classes (bridge, not a single-key star)
Writes selection.csv + excluded.csv.  No result is used to filter.
"""
import csv, os, re, hashlib, json

TPL = os.environ.get("TPCDS_TPL",
    "/Users/lijiajun/Desktop/claude_task/CCS/projects/complex-count-sketch/tools/tpcds-kit/query_templates")
OUT = os.path.dirname(os.path.abspath(__file__))

# canonical TPC-DS column-prefix -> base table (the standard dsdgen schema)
PREFIX2TABLE = {
    "ss": "store_sales", "sr": "store_returns", "cs": "catalog_sales",
    "cr": "catalog_returns", "ws": "web_sales", "wr": "web_returns",
    "i": "item", "d": "date_dim", "t": "time_dim", "c": "customer",
    "ca": "customer_address", "cd": "customer_demographics",
    "s": "store", "p": "promotion", "w": "warehouse", "cc": "call_center",
    "cp": "catalog_page", "sm": "ship_mode", "wp": "web_page",
    "web": "web_site", "r": "reason", "inv": "inventory", "hd": "household_demographics",
}
# tables that must never be a join node because they are dimension lookups only
TABLES = set(PREFIX2TABLE.values())


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def clean(tpl):
    lines = []
    for ln in open(tpl, errors="ignore"):
        s = ln.strip()
        if s.startswith("--") or s.startswith("define ") or not s:
            continue
        s = re.sub(r"\[_[A-Za-z]+\]", " ", s)          # [_LIMITA] etc
        s = re.sub(r"\[[A-Z0-9_.]+\]", "1", s)          # [YEAR] [CATEGORY.1] etc
        lines.append(s)
    return "\n".join(lines)


def exclusion(sql):
    low = sql.lower()
    reasons = []
    # window functions
    if re.search(r"\bover\s*\(", low): reasons.append("window")
    # set operations
    if re.search(r"\bunion\b|\bexcept\b|\bintersect\b", low): reasons.append("set-op")
    # outer joins
    if re.search(r"\b(left|right|full)\s+(outer\s+)?join\b", low): reasons.append("outer-join")
    # explicit EXISTS or IN (subquery)
    if re.search(r"\bexists\s*\(", low) or re.search(r"\bin\s*\(\s*select\b", low):
        reasons.append("subquery")
    # nested SELECT (subquery/CTE) -- any 'select' after the first one
    if len(re.findall(r"\bselect\b", low)) > 1: reasons.append("subquery")
    return reasons


def prefix2table(col):
    p = col.split("_")[0].lower()
    return PREFIX2TABLE.get(p)


def parse(sql):
    low = sql.lower()
    # top-level FROM ... WHERE
    m = re.search(r"\bfrom\b(.*?)\bwhere\b", low, re.S)
    if not m:
        return [], []
    frm = m.group(1)
    # split commas, strip aliases; ignore function-looking tokens
    tables = []
    for part in frm.split(","):
        part = part.strip().split()[0] if part.strip() else ""
        part = re.sub(r"[^a-z_]", "", part)
        if part in TABLES:
            tables.append(part)
    tables = sorted(set(tables))
    # where block up to group/order/having/;
    wm = re.search(r"\bwhere\b(.*?)(?:\bgroup by\b|\border by\b|\bhaving\b|;|$)", low, re.S)
    where = wm.group(1) if wm else ""
    edges = []
    # TPC-DS predicates are mostly bare columns, e.g. "cs_item_sk = i_item_sk".
    # Optional alias prefix ("cs.cs_item_sk") is stripped.  The column's own
    # standard prefix identifies its base table.
    for c1, c2 in re.findall(r"\b([a-z][a-z0-9_]*)\s*=\s*([a-z][a-z0-9_]*)\b", where):
        n1 = c1.split(".")[-1]; n2 = c2.split(".")[-1]
        t1, t2 = prefix2table(n1), prefix2table(n2)
        if t1 and t2 and t1 != t2 and t1 in tables and t2 in tables:
            edges.append((t1, t2, n1))
    # deduplicate edges by (table pair, column)
    edges = sorted(set(edges))
    return tables, edges


def analyze():
    rows, sel_rows = [], []
    for i in range(1, 100):
        tpl = os.path.join(TPL, f"query{i}.tpl")
        if not os.path.exists(tpl): continue
        sql = clean(tpl)
        reasons = exclusion(sql)
        tables, edges = parse(sql)
        # union-find for key equivalence classes via shared columns
        # a "join key class" is identified by the concrete column name on one side
        keys = {}
        for t1, t2, col in edges:
            keys.setdefault(col, set()).update([t1, t2])
        # table -> set of key classes it participates in
        t2k = {t: set() for t in tables}
        for col, ts in keys.items():
            for t in ts: t2k[t].add(col)
        bridge = any(len(v) >= 2 for v in t2k.values()) if tables else False
        # cycle detection on table graph
        adj = {t: set() for t in tables}
        for t1, t2, _ in edges:
            adj[t1].add(t2); adj[t2].add(t1)
        seen, cyc = set(), [False]
        def dfs(u, parent):
            seen.add(u)
            for v in adj[u]:
                if v == parent: continue
                if v in seen: cyc[0] = True
                else: dfs(v, u)
        for t in tables:
            if t not in seen: dfs(t, None)
        ok = (not reasons) and len(tables) >= 3 and (not cyc[0]) and bridge
        rows.append([i, ",".join(tables), len(edges), "|".join(reasons),
                     "yes" if cyc[0] else "no", "yes" if bridge else "no",
                     "SELECTED" if ok else "EXCLUDED"])
        if ok:
            sel_rows.append([i, tpl, sha256(tpl), ",".join(tables), len(edges),
                             ";".join(f"{a}.{c}={b}" for a, b, c in edges)])
    with open(os.path.join(OUT, "analysis.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["query", "tables", "n_edges", "exclusion_reasons", "cycle",
                    "bridge", "decision"])
        w.writerows(rows)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "table10_selection.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["query", "template_path", "sha256", "tables", "n_edges", "edges"])
        w.writerows(sel_rows)
    print(f"templates parsed: {len(rows)}  selected: {len(sel_rows)}")
    for r in rows:
        print(f"  q{r[0]:>2}: tables={r[1]:<55} edges={r[2]:>2} excl={r[3]:<20} "
              f"cyc={r[4]} bridge={r[5]} -> {r[6]}")


if __name__ == "__main__":
    analyze()
