# 新闻因子挖掘 (Datamining Groupwork)

基于财联社公司电报历史新闻（2022-01-01 ~ 2026-08-08）与 `BAAI/bge-small-zh-v1.5` 中文句向量模型构造的 A 股日频新闻情绪因子及回测框架。

## 项目结构

```text
├── src/
│   ├── get_news.py            # 按日抓取财联社公司电报新闻
│   ├── readnprocess_data.py   # 新闻清洗、股票名称/代码映射并按日拆分
│   ├── calculate_factor.py    # 向量化、主题原型方向轴打分、EMA 递归生成日频因子
│   ├── backtest.py            # 全 A 股行情抓取与 Alphalens 回测分析
│   └── visualize_prototype_umap.py  # 25 组利好/利空配对原型的 UMAP 可分性检查
├── data/
│   ├── rawdata/               # 财联社历史新闻与股票代码
│   ├── processed_data/        # 清洗映射后的日频新闻
│   ├── factor/                # 日频情绪因子
│   ├── cache/                 # 句向量与行情缓存（news_embeddings.npy 使用 Git LFS）
│   └── backtest/              # 回测图表与明细（factor_data.csv 使用 Git LFS）
└── .gitignore
```

## 因子构造流程

1. **数据清洗与映射**：将财联社电报通过标题与正文括号前缀映射到 6 位股票代码（`data/processed_data/`）。
2. **句向量编码**：使用 `BAAI/bge-small-zh-v1.5` 将新闻 `content` 与 25 组对称利好/利空多句原型模板编码为单位向量。
3. **情绪打分**：
   - 每组主题取多句原型质心并归一化为 $(\bar{p}_k, \bar{n}_k)$；
   - 选择与新闻最接近的主题组 $k^* = \arg\max_k \max(x \cdot \bar{p}_k, x \cdot \bar{n}_k)$；
   - 在该主题的归一化方向轴 $d_{k^*} = \text{normalize}(\bar{p}_{k^*} - \bar{n}_{k^*})$ 上投影得到情绪得分 $s(x) = x \cdot d_{k^*}$。
4. **日频聚合与递归**：
   - 按 `(股票, 自然日)` 对当日新闻得分求和得到当日信号；
   - 按自然日递归：$\text{factor}_t = 0.31 \cdot \text{factor}_{t-1} + 0.9 \cdot \text{signal}_t$。
5. **回测评估**：使用前复权全 A 股收盘价与 `alphalens`（1D / 5D / 10D，5 分组）评估 IC、分组收益与换手率。

## 运行步骤

```bash
# 1. 抓取财联社历史新闻
python src/get_news.py

# 2. 清洗、映射股票代码并按日保存
python src/readnprocess_data.py

# 3. 计算日频情绪因子
python src/calculate_factor.py

# 4. 运行回测并生成图表
python src/backtest.py

# 5. （可选）绘制 25 组利好/利空配对原型的 UMAP 图并输出分离度诊断
python -m pip install umap-learn
python src/visualize_prototype_umap.py
```

第 5 步读取 `data/cache/dict_proto_embeddings.npy`，不会重新编码模型。默认输出到
`data/visualization/prototype_umap.png`，并在同目录生成逐点坐标 CSV 和
`prototype_umap_metrics.json`。可用 `--metric cosine`、`--n-neighbors` 等参数检查降维结论的敏感性。

## 备注

- 原始新闻、处理后数据、日频因子、缓存和回测明细均已纳入仓库。`data/cache/news_embeddings.npy` 与 `data/backtest/factor_data.csv` 超过 GitHub 单文件 100MB 限制，使用 Git LFS 存储；克隆后请先安装 Git LFS 并执行 `git lfs pull`。
- 若更新了 `src/calculate_factor.py` 中的多句原型模板并希望用 `BAAI/bge-small-zh-v1.5` 重新编码，删除本地 `data/cache/dict_proto_embeddings.npy` 后重新运行即可。
