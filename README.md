# 新闻因子挖掘 (Datamining Groupwork)

基于财联社公司电报历史新闻（2022-01-01 ~ 2026-08-08）与 `BAAI/bge-small-zh-v1.5` 中文句向量模型构造的 A 股日频新闻情绪因子及回测框架。

## 项目结构

```text
├── src/
│   ├── get_news.py            # 按日抓取财联社公司电报新闻
│   ├── readnprocess_data.py   # 新闻清洗、股票名称/代码映射并按日拆分
│   ├── calculate_factor.py    # 向量化、主题原型方向轴打分、EMA 递归生成日频因子
│   └── backtest.py            # 全 A 股行情抓取与 Alphalens 回测分析
├── data/
│   └── backtest/*.png         # 回测结果图表（原始/中间数据及大体积缓存已通过 .gitignore 忽略）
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
```

## 备注

- 为控制仓库体积，原始新闻、日频因子 CSV、句向量缓存（`news_embeddings.npy`）及回测明细（`factor_data.csv`）已加入 `.gitignore`，运行脚本后会在本地自动生成或缓存。
- 若更新了 `src/calculate_factor.py` 中的多句原型模板并希望用 `BAAI/bge-small-zh-v1.5` 重新编码，删除本地 `data/cache/dict_proto_embeddings.npy` 后重新运行即可。
