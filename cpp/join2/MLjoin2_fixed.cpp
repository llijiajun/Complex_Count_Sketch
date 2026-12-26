/*
join2/MLjoin2_fixed.cpp — MovieLens 2-join, JoinSketch driver with a corrected
key interface, plus a budget sweep.
================================================================================
[修正说明] 原驱动(MLjoin2_matched.cpp)把数据行字符串直接传给
Classifier::Insert(const char*),而该接口以 ((unsigned*)str)[0] 取键,
即只读前 4 个字节。MovieLens 的 userId/movieId 长达 6-7 个十进制位,
超过 4 字节的前缀被截断:例如 "123456" 与 "123499" 都塌缩为 "1234"。
两侧表按同一规则截断,join 估计量看到的是合并后前缀频率的乘积和
Σ_P F1(P)F2(P) ≥ 真值 Σ_u f1(u)f2(u),系统性高估(userId 行实测高估
约 10 倍,即论文旧版表 7 中 9.7E+00 的来源;Airlines 的键 ≤4 字符,
不受影响,旧数字仍有效)。

本驱动改用 MurmurHash32(整行字符串, 固定种子) 生成 32 位键后调用
Classifier::Insert(unsigned),消去截断;Heavy 层对该 32 位键做精确匹配,
1.6e5 个不同键在 2^32 空间的碰撞概率可忽略。

同时对同一预算系数扫描 W ∈ {21845, 43690, 87380}(即论文匹配预算 131,072
计数器的 1x/2x/4x),各 3 个种子,报告估计值与真值。
*/

#include <iostream>
#include <vector>
#include <fstream>
#include <iomanip>
#include "countsketch.hpp"

int Heavy_Thes=500;
int BILI=4;

using namespace std;

static inline unsigned key_id(const string& s){
    return (unsigned)MurmurHash32(s.data(), (int)s.size(), 20260926u);
}

int main(int argc,char *argv[]){
    // 三档预算: 1x / 2x / 4x 匹配预算
    int budgets[3] = {21845, 43690, 87380};

    std::ofstream outfile("ML2join_fixed.txt");
    outfile << "# truth userId=1243199075 movieId=10883253790 (full scans)" << endl;
    outfile << "# key interface: MurmurHash32(full string); budget sweep 1x/2x/4x" << endl;

    vector<string> list ={"userId","movieId"};
    double truth[2] = {1243199075.0, 10883253790.0};

    for(int j=0;j<(int)list.size();j++){
        ifstream if1("../datasets/ML/tags/"+list[j]);
        ifstream if2("../datasets/ML/ratings/"+list[j]);
        vector<string> data1, data2;
        if(if1.is_open()){ string index; while(getline(if1,index)) data1.push_back(index); }
        if(if2.is_open()){ string index; while(getline(if2,index)) data2.push_back(index); }
        cout << "loaded " << list[j] << ": " << data1.size() << " x " << data2.size() << endl;

        for(int b=0;b<3;b++){
            int W = budgets[b];
            for(int seed=0; seed<5; seed++){
                sketch::Classifier js1 = sketch::Classifier(W, 6, seed);
                sketch::Classifier js2 = sketch::Classifier(W, 6, seed);
                for(size_t ind=0; ind<data1.size(); ind++)
                    js1.Insert( key_id(data1[ind]) );
                for(size_t ind=0; ind<data2.size(); ind++)
                    js2.Insert( key_id(data2[ind]) );
                double est = (double)js1.Join(&js2);
                double rel = fabs(est - truth[j]) / truth[j];
                cout << list[j] << " W=" << W << " seed=" << seed
                     << " est=" << est << " rel=" << rel << endl;
                outfile << list[j] << ",W" << W << ",seed" << seed << ","
                        << est << "," << rel << endl;
            }
        }
    }
    outfile.close();
    return 0;
}
