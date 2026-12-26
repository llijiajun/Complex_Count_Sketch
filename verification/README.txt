CCS 复核材料使用说明
====================

这是独立核查的计算和结果。所有新测试均使用独立生成的数据或公开数据以及新的实验种子。没有取得本版 CCS 原始程序及制表日志。
第一步可在本目录以 Python 3.13 和 NumPy 运行 python3 check.py，直接检查存档结果。关键输出已保存在 verified.txt。
重跑建议使用本目录的副本，以保留归档数字。脚本用当前目录作为工作目录。
本次环境为 Python 3.13.18、numpy 2.3.5、scipy 1.16.3、duckdb 2.0.1、pymupdf 1.28.2、Apple clang++。跨版本的随机流、分位数及浮点末位可能略有差异。

一、无需大数据文件的核验
-------------------------
python3 algebra.py
python3 sizing.py
python3 ams_compare.py
python3 check_t5.py
python3 check_t16.py
python3 make_columns.py
clang++ -std=c++17 -O3 widths.cpp -o widths
./widths > t16_widths.csv
python3 kas_batches.py
python3 alternatives.py
python3 summarize.py
python3 check.py

表 3 的 kas_batches.py 只需要本目录的 hist_*.csv。每行是“出现次数、具有该次数的键数”，来自 UCI 公开训练数据，不包含用户标识。脚本将同频键的分桶和相位直接按多项分布一次抽取，等价于每键独立分配，另有逐键实现 timestamp.py 可对照。每列的 10 个新种子用单个伪随机数生成器顺序生成的 10 份独立分配代替，按十次连续抽样分组。本次每列每阶做了 20 批。原算法给出偶数个行时用中间两数平均。表 3 的其他分布可查 t3_new.py。
表 5 的原值已从本稿内置进脚本。按 64 行的 80% 向下取整保留 51 行作为 Fixed20，阈值按 NumPy 默认线性分位数。本次每个偏度先抽一列，按每个阶数的独立随机流顺序抽取 1,000 套哈希分配，不是作者的原始种子。t5_rep.csv 中 SE 指同一输入下均值的模拟标准误，不能代表数据集间波动。
表 16 的两种实验复用相同的五组三列输入，不同宽度的实数均值试验在同一部署内耦合分桶以便比较。三数组对照与 CCS 共用桶随机数，符号另抽。均值宽度扫描中的随机数为 SplitMix64 模拟的独立赋值，默认不追求跨平台位级一致。没有重测吞吐量。
图 2 采用原 PDF 页的绘图对象编号与坐标轴线拟合。只适用于本稿及对应版本的 PyMuPDF。使用 python3 fig.py "/完整路径/main(2).pdf"。layers.json 是全 PDF 结构统计。

二、原始数据出处
-----------------
MovieLens 25M   https://files.grouplens.org/datasets/movielens/ml-25m.zip    本地文件名 ml-25m.zip
Airlines        https://data.openml.org/datasets/0004/42728/dataset_42728.pq    本地文件名 airlines.pq
Kasandr         https://archive.ics.uci.edu/static/public/385/kasandr.zip    本地文件名 kasandr.zip
数据使用遵循来源站点条款。Kasandr 数据出处为 Sidana 等，UCI 库 https://archive.ics.uci.edu/dataset/385/kasandr ，提供七列频数统计。三个下载文件的 SHA-256 均列于 data.log 及 klog。
TPC-DS 使用 DuckDB 官方扩展内置的 dsdgen 和 tpcds_queries。第一次安装扩展时可能需要网络。若已有本平台和当前 DuckDB 版本的官方扩展，可在当前目录使用 tpcds.duckdb_extension。

python3 data.py
python3 t3_new.py
python3 pairs.py
python3 stars.py
unzip -p kasandr.zip de.tar.bz2 | tar -xjOf - de/train_de.csv > train_de.csv
python3 kas_data.py
python3 verify_uci.py
python3 timestamp.py
python3 kas_star.py
python3 bridges.py

data.py 解包 MovieLens 的 ratings.csv 和 tags.csv，生成 MovieLens、Airlines 的频数文件。测试时不计 SQL 输入和真值计算数组的字节。表 7 的轮转划分假设原 CSV 顺序，表 8 的客户列选择账单客户键。表 13、14 桥接实验以两端的频数加权，真值见 data.log 和 plain.log，bridges.csv 中的 J_float64 是模拟所用浮点分母，精确整数请查前述原始统计。
kas_data.py 可选地传入文献 26 的项目根目录作为第一个参数，可比对原始频数直方图。other_hist.py 需要该参数，直接使用历史公开的频数直方图进行非同源代码的补充测试。该项目版本为 https://github.com/llijiajun/Learning-based_Property_Estimation_with_Polynomials/tree/a1455771a83e93d9b5f08bf5e9486c7800292e72 。本次归档对应的早期频数表不代表作者采用了同一份预处理文件。
原始时间列秒粒度直接复算的每次误差为 draws_second3.txt、draws_second4.txt 和 draws_second5.txt，另存分箱对照。若只核验秒粒度，可从 hist_utcdate.csv 取出两列并执行 numpy.repeat(频数,键数) 还原频率向量，按非降顺序传给 timestamp.py 的 run 函数。完整新种子保存在 timestamp.csv。

三、JoinSketch 复核方式
----------------------
另建 upstream 目录，放入 https://github.com/JoinSketch/JoinSketch/tree/main/src/include 的 JoinSketch_ver3.h、params.h、Sketch.h、MurmurHash.h 原始字节，保留原换行。prepare.py 用 Git 对象标识核验版本，随后仅将 x86 比较改为同义标量匹配并显式写明 int 上下界。新驱动直接喂入两条不同长度的列。未改 JoinSketch 的分层和估计逻辑。作者本稿修改过的驱动未获取。
公开 main.cpp 的 Git blob 为 0e19be0a8cee266864197d911ac3e82b90fdb6cf，默认深度 3、重阈值 500。四个头文件标识见 prepare.py。full_string 表示用公开头文件里的 MurmurHash32 对完整文本按种子 997 取 32 位，dense 是共同的从 1 开始的连续整数映射。数组字节为每侧重层、 中层、轻层的数据存储，不计指针、编译器分配、驱动和输入映射。重层只会扩张，不会收缩，所以每次取最终容量。结果内并列记录实际字节和名义参数。含有超过上限的配置，使用时请按实际字节筛选。独立驱动的编译使用 C++17。

python3 airfields.py
python3 prepare.py
clang++ -std=c++17 -O3 test_js.cpp -o test_js
./test_js > t11_js.csv
./test_js ml > t11_js_ml.csv
clang++ -std=c++17 -O3 movie_budget.cpp -o budget
./budget ml > t11_budget.csv
clang++ -std=c++17 -O3 movie_holdout.cpp -o holdout
./holdout ml > t11_holdout.csv
python3 summarize.py

t11_summary.csv 中 input budget 是传给公开构造器的参数，max array bytes 是两侧及该组各次运行中的最大单侧数据数组字节数。userId 全键散列与部分超预算配置仅作为排查线索。movieId 标注 holdout 的两组是在查看初始预算扫描后另取 20 个种子进行的复测，仍为同一数据集。
未打包原 PDF、第三方源文件、数据集原始记录或可执行文件。源文件可按上面给出的项目地址与版本定位。
