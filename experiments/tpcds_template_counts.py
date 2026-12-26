r"""Experiment 29 -- frequency evidence for multi-table joins in TPC-DS.

Parses the 99 official TPC-DS query templates shipped with dsdgen
(gregrahn/tpcds-kit, query_templates/query<N>.tpl) and counts, per query,
the distinct schema tables, the fact tables, and the distinct fact key
columns reaching the shared customer or item dimension.

The per-query record is archived in results/exp29_tpcds_query_freq.tsv so
that the aggregate numbers quoted in the paper can be checked without
downloading the generator again.

Usage:
  python3 exp29_tpcds_query_freq.py                 # recompute from archived TSV
  python3 exp29_tpcds_query_freq.py --parse DIR    # reparse DIR/query*.tpl
  python3 exp29_tpcds_query_freq.py --parse DIR --write-tsv
"""
import re, sys, os, glob, collections

HERE = os.path.dirname(os.path.abspath(__file__))
TSV = os.path.join(HERE, "results", "exp29_tpcds_query_freq.tsv")

FACTS = ["store_sales", "store_returns", "catalog_sales", "catalog_returns",
         "web_sales", "web_returns", "inventory"]
DIMS = ["customer", "item", "date_dim", "time_dim", "customer_address",
        "customer_demographics", "household_demographics", "promotion",
        "warehouse", "store", "call_center", "catalog_page", "web_site",
        "web_page", "ship_mode", "reason", "income_band"]
ALL_TABLES = set(FACTS + DIMS)
CUST_KEY = re.compile(r"\b(ss_customer_sk|sr_customer_sk|cs_bill_customer_sk|"
                      r"cs_ship_customer_sk|cr_refunded_customer_sk|"
                      r"ws_bill_customer_sk|ws_ship_customer_sk|wr_refunded_customer_sk)\b")
ITEM_KEY = re.compile(r"\b(ss_item_sk|sr_item_sk|cs_item_sk|cr_item_sk|"
                      r"ws_item_sk|wr_item_sk|inv_item_sk)\b")
CLAUSE_END = (r"(?:\bwhere\b|\bgroup\s+by\b|\border\s+by\b|\bunion\b|\blimit\b|"
              r"\bhaving\b|\bqualify\b|\bon\b|\)|;|$)")


def clean(path):
    out = []
    for ln in open(path, encoding="utf8", errors="replace"):
        t = ln.strip()
        if t.startswith("--") or t.lower().startswith("define "):
            continue
        out.append(re.sub(r"\[[^\]]*\]", " ", ln))
    return "\n".join(out).lower()


def tables_of(sql):
    found = set()
    for m in re.finditer(r"\bfrom\b(.*?)" + CLAUSE_END, sql, re.S):
        for part in m.group(1).split(","):
            tok = re.search(r"\b([a-z_][a-z0-9_]*)\b", part.strip())
            if tok and tok.group(1) in ALL_TABLES:
                found.add(tok.group(1))
    for m in re.finditer(r"\bjoin\s+([a-z_][a-z0-9_]*)", sql):
        if m.group(1) in ALL_TABLES:
            found.add(m.group(1))
    return found


def parse_dir(base):
    rows = []
    for path in sorted(glob.glob(os.path.join(base, "query*.tpl")),
                       key=lambda p: int(re.search(r"query(\d+)\.tpl", p).group(1))):
        q = int(re.search(r"query(\d+)\.tpl", path).group(1))
        sql = clean(path)
        t = tables_of(sql)
        facts = sorted(t & set(FACTS))
        rows.append(dict(q=q, ntables=len(t), nfact=len(facts),
                         ncust=len(set(CUST_KEY.findall(sql))),
                         nitem=len(set(ITEM_KEY.findall(sql))),
                         njoin=len(re.findall(r"\bjoin\b", sql)),
                         tables=";".join(sorted(t)), facts=";".join(facts)))
    return rows


def read_tsv():
    rows = []
    for ln in open(TSV):
        if ln.startswith("#") or not ln.strip():
            continue
        q, nt, nf, nc, ni, nj, tables, facts = ln.rstrip("\n").split("\t")
        rows.append(dict(q=int(q), ntables=int(nt), nfact=int(nf), ncust=int(nc),
                         nitem=int(ni), njoin=int(nj), tables=tables, facts=facts))
    return rows


def write_tsv(rows):
    with open(TSV, "w") as f:
        f.write("# query\tntables\tnfact\tncust\tnitem\tnjoin\ttables\tfacts\n")
        for r in rows:
            f.write(f"{r['q']}\t{r['ntables']}\t{r['nfact']}\t{r['ncust']}\t"
                    f"{r['nitem']}\t{r['njoin']}\t{r['tables']}\t{r['facts']}\n")


def report(rows):
    n = len(rows)
    print(f"TPC-DS official query templates: {n}")
    c = collections.Counter(r["ntables"] for r in rows)
    print("\ndistinct schema tables per query")
    for k in sorted(c):
        print(f"  {k:2d} tables: {c[k]:2d} queries")
    print(f">=3 tables: {sum(1 for r in rows if r['ntables'] >= 3)}")
    print(f">=5 tables: {sum(1 for r in rows if r['ntables'] >= 5)}")
    print(f">=7 tables: {sum(1 for r in rows if r['ntables'] >= 7)}")
    print(f"max {max(r['ntables'] for r in rows)}, "
          f"median {sorted(r['ntables'] for r in rows)[n // 2]}, "
          f"mean {sum(r['ntables'] for r in rows) / n:.2f}")
    print(f"\n>=3 fact tables in one query: {sum(1 for r in rows if r['nfact'] >= 3)}")
    print(f">=6 fact tables in one query: {sum(1 for r in rows if r['nfact'] >= 6)}")
    print(f">=3 distinct customer-key columns: {sum(1 for r in rows if r['ncust'] >= 3)}")
    print(f">=3 distinct item-key columns: {sum(1 for r in rows if r['nitem'] >= 3)}")
    both = [r for r in rows if max(r["ncust"], r["nitem"]) >= 3]
    print(f">=3 shared-dimension key columns (either): {len(both)}")
    print(f"... and >=3 fact tables: {sum(1 for r in both if r['nfact'] >= 3)}")
    print("\nqueries with >=3 fact tables")
    for r in rows:
        if r["nfact"] >= 3:
            print(f"  q{r['q']:2d}: tables={r['ntables']} facts={r['nfact']} "
                  f"joins={r['njoin']} cust={r['ncust']} item={r['nitem']}")


if __name__ == "__main__":
    if "--parse" in sys.argv:
        rows = parse_dir(sys.argv[sys.argv.index("--parse") + 1])
        if "--write-tsv" in sys.argv:
            write_tsv(rows)
    else:
        rows = read_tsv()
    report(rows)
