# Datasets

No data files are shipped. All datasets are public or generated with the
official tools.

## MovieLens 25M
https://grouplens.org/datasets/movielens/25m/
Split ratings.csv and tags.csv into one-column files per attribute
(userId, movieId, ...), one value per line in row order. The scripts read
`ML/ratings/{userId,movieId}` and `ML/tags/...` under `CCS_DATASETS`.

## Airlines on-time performance (10M rows)
The registered runs use `airlines_train_regression_10000000.arff` split
into one-column files `Airlines/{Origin,Dest,CRSArrTime,CRSDepTime,...}`.

## Kasandr
https://www.kasandr.org/ — train_de.csv (15.8M rows). The scripts read the
integer-coded column files `kasandr/train/{userid,category,offerid,...}`;
only relative frequencies matter, so any consistent recoding works.

## TPC-DS SF=1
Official dsdgen v2.13.0:
    ./dsdgen -scale 1 -dir <dir> -force y
Export the directory as TPCDS_DIR. Column indices used by the scripts
(0-based): catalog_sales cs_bill_customer_sk = 3, cs_item_sk = 15;
store_returns sr_item_sk = 2, sr_customer_sk = 3; store_sales
ss_item_sk = 2, ss_customer_sk = 3; web_sales ws_item_sk = 3,
ws_bill_customer_sk = 4; catalog_returns cr_item_sk = 2;
web_returns wr_item_sk = 2.

## TPC-H query templates (E10 only)
Official qgen templates: https://github.com/electrum/tpch-dbgen
(queries/*.sql); export as TPCH_QUERIES. No data generation needed.

## Synthetic streams
Generated inside the scripts with fixed seeds: uniform, Zipf alpha in
{0.5, 0.8, 1.0, 1.1, 1.5, 2.0}, and the equal-probability mixture of
uniform and Zipf 1.1 over D = 10^4 keys.
