"""
因子构造流程：
1. 读取 data/processed_data 下的日频新闻，拼接成一个 DataFrame，并去掉 related_code 为空的行；
2. 用 BGE 中文句向量模型把每条新闻的 content 向量化，得到 df["embedding"]；
3. 生成 20 条典型利好消息 + 20 条典型利空消息，同样向量化为 40 条“字典向量”；
4. 每条新闻向量与 25 组（利好/利空）多句原型质心求余弦相似度，只取最接近的那一组主题；
5. 每条新闻的情绪得分 = 新闻向量在该主题归一化方向轴 normalize(pos_proto - neg_proto) 上的投影；
6. 股票每天的"被哄抬度" = 当天与该股票有关新闻的总解释度之和（无新闻则为 0）；
7. 因子值按自然日递归：factor_t = 0.31 * factor_{t-1} + 0.9 * 被哄抬度_t，且 2022-01-01 当天所有股票的因子值为 0。

输出：data/factor 下按 {年}-{月}-{日}.csv 保存全市场股票每日因子值。
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "rawdata"
PROCESSED_DATA_DIR = DATA_DIR / "processed_data"
FACTOR_DIR = DATA_DIR / "factor"
CACHE_DIR = DATA_DIR / "cache"

START_DATE = pd.Timestamp("2022-01-01")
END_DATE = pd.Timestamp("2026-08-08")

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cpu")

# EMA 递归权重：factor_t = EMA_DECAY * factor_{t-1} + EMA_GAIN * 被哄抬度_t
EMA_DECAY = 0.31
EMA_GAIN = 0.9

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# 25 组多句利好原型模板（每组 3 句，覆盖同义与反转表达，与利空组严格对称）
POSITIVE_TEMPLATE_GROUPS = [
    [
        "公司发布业绩预增公告，净利润同比大幅增长。",
        "公司预计实现盈利且同比扭亏为盈，业绩显著改善。",
        "公司净利润同比大幅上升，预计业绩预盈并持续向好。",
    ],
    [
        "公司获得大额订单，新增订单量显著增长。",
        "公司在手订单充足，新签订单金额同比大幅增加。",
        "公司近期屡获大单，下游需求旺盛带动订单高增。",
    ],
    [
        "公司推出高比例现金分红方案，股息率提升。",
        "公司拟大额派发现金红利，股东回报水平明显提高。",
        "公司提高分红比例并实施中期分红，回报股东。",
    ],
    [
        "公司公告回购股份，彰显对未来发展信心。",
        "公司拟以自有资金回购股份用于注销或激励。",
        "公司终止减持计划或承诺不减持，抛压缓解。",
    ],
    [
        "公司获得政府补贴与税收优惠，利润得到增厚。",
        "公司收到大额财政补助资金，计入当期收益。",
        "公司享受高新技术税收减免优惠，盈利能力提升。",
    ],
    [
        "公司新产品获批上市，业务增长空间打开。",
        "公司药品或产品取得注册批件，获准上市销售。",
        "公司重点新品审批通过，商业化进程加速。",
    ],
    [
        "公司中标重大项目，未来收入确定性增强。",
        "公司成为重大工程或采购项目中标候选人并中标。",
        "公司预中标大额项目合同，中标金额占营收比重较高。",
    ],
    [
        "公司签署战略合作协议，业务协同进一步加强。",
        "公司与行业龙头达成战略合作，共同拓展市场。",
        "公司深化战略合作关系，合作项目顺利推进。",
    ],
    [
        "公司上调业绩指引，盈利预期持续改善。",
        "公司调高全年营收与净利润预期，经营景气度向上。",
        "公司上调业绩目标，未来盈利增长确定性增强。",
    ],
    [
        "公司获得核心专利授权，技术优势得到巩固。",
        "公司多项发明专利获授权，知识产权壁垒增强。",
        "公司专利纠纷胜诉或撤销，法律风险消除。",
    ],
    [
        "公司并购优质资产，产业整合顺利推进。",
        "公司推进重大资产重组并收购优质标的资产。",
        "公司完成资产收购并表，主业竞争力和规模扩大。",
    ],
    [
        "公司产能扩张项目落地，产量与交付能力提升。",
        "公司新建生产线投产达产，产能利用率持续上升。",
        "公司扩产项目顺利竣工，交付规模显著扩大。",
    ],
    [
        "公司海外市场拓展顺利，出口订单快速增长。",
        "公司境外业务收入大幅提升，出海布局成效显著。",
        "公司产品进入海外主流市场，国际订单持续放量。",
    ],
    [
        "公司获得大股东增持，市场信心明显增强。",
        "公司控股股东及实控人增持股份，彰显长期看好。",
        "公司高管及重要股东自愿增持，维护股价稳定。",
    ],
    [
        "公司推出股权激励计划，管理层利益深度绑定。",
        "公司发布限制性股票或期权激励草案，考核目标积极。",
        "公司实施员工持股计划，核心团队凝聚力增强。",
    ],
    [
        "公司产品提价，毛利率有望持续提升。",
        "公司上调主力产品销售价格，盈利空间扩大。",
        "公司受益于行业涨价周期，产品售价稳步走高。",
    ],
    [
        "公司获得优质大客户，客户结构显著优化。",
        "公司通过头部客户认证并进入核心供应链体系。",
        "公司斩获重要战略客户定点，合作份额提升。",
    ],
    [
        "公司研发取得突破，核心产品竞争力增强。",
        "公司关键技术研发成功，产品性能达到行业领先。",
        "公司创新项目临床或测试数据优异，研发进展超预期。",
    ],
    [
        "公司业绩超市场预期，营收与利润双增长。",
        "公司季度财报表现亮眼，扣非净利润大幅超预期。",
        "公司盈利能力超预期改善，毛利率与净利率双升。",
    ],
    [
        "公司获得重要资质认证，进入高壁垒市场。",
        "公司取得行业准入许可与权威资质证书。",
        "公司通过国际体系认证，具备高端市场准入资格。",
    ],
    [
        "公司签署重大销售合同，合同金额超出预期。",
        "公司债务展期成功或顺利兑付，偿债压力缓解。",
        "公司经营性现金流充沛，资信评级获上调。",
    ],
    [
        "公司获得机构密集调研与买入评级，市场关注度提升。",
        "公司监管事项结案或消除风险，合规经营恢复正常。",
        "公司获多家券商上调评级，一致盈利预期走高。",
    ],
    [
        "公司主营业务量价齐升，经营现金流明显改善。",
        "公司资产质量优化，大额坏账或减值风险出清。",
        "公司产品销量与单价齐涨，核心业务盈利高增。",
    ],
    [
        "公司战略转型顺利，新业务贡献业绩增量。",
        "公司控股股东质押率大幅下降，控制权保持稳定。",
        "公司第二增长曲线放量，业务结构持续优化。",
    ],
    [
        "公司受益于政策支持，行业景气度上行。",
        "公司获得融资授信支持，项目资金保障充足。",
        "公司所处行业迎来利好政策，发展环境持续改善。",
    ],
]

# 25 组多句利空原型模板（与利好组严格一一对称）
NEGATIVE_TEMPLATE_GROUPS = [
    [
        "公司发布业绩预亏公告，净利润同比大幅下滑。",
        "公司预计出现亏损且由盈转亏，业绩大幅恶化。",
        "公司净利润同比大幅下降或预减，亏损幅度扩大。",
    ],
    [
        "公司新增订单大幅减少，在手订单明显下滑。",
        "公司订单量萎缩，下游需求疲软导致接单不及预期。",
        "公司大额订单被取消或推迟，订单金额明显下降。",
    ],
    [
        "公司大幅削减现金分红，股息率明显下降。",
        "公司公告不进行现金分红，股东回报不及预期。",
        "公司降低分红比例，取消或减少派息方案。",
    ],
    [
        "公司遭重要股东减持，抛售压力明显加大。",
        "公司大股东发布减持计划，拟大额套现离场。",
        "公司终止或取消股份回购计划，市场信心受挫。",
    ],
    [
        "公司政府补贴退坡，利润受到一定影响。",
        "公司财政补助大幅减少，非经常性损益下滑。",
        "公司税收优惠资格取消或到期，税负成本上升。",
    ],
    [
        "公司产品审批受阻，上市进展不及预期。",
        "公司新产品注册申请被退回或暂停，审批延迟。",
        "公司新品商业化落地受阻，上市时间大幅推迟。",
    ],
    [
        "公司项目投标失利或流标，订单预期落空。",
        "公司未能中标重大项目，竞争失利影响后续收入。",
        "公司重大项目中标资格被取消或项目终止。",
    ],
    [
        "公司终止战略合作，业务拓展受到阻碍。",
        "公司解除与重要伙伴的合作协议，协同效应落空。",
        "公司战略合作项目搁浅或暂停推进。",
    ],
    [
        "公司下调业绩指引，盈利预期明显恶化。",
        "公司调低全年营收与净利润预期，经营承压。",
        "公司撤回或下修业绩目标，盈利前景转弱。",
    ],
    [
        "公司陷入专利纠纷，面临侵权赔偿风险。",
        "公司核心专利遭无效宣告或侵权起诉，面临诉讼。",
        "公司涉及知识产权争议，相关产品面临禁售风险。",
    ],
    [
        "公司终止重大资产重组，转型计划受挫。",
        "公司并购交易告吹或被否决，产业整合失败。",
        "公司取消收购标的资产，外延扩张预期落空。",
    ],
    [
        "公司产能受限或开工率下降，供应受到影响。",
        "公司生产线停产减产，产能利用率显著下滑。",
        "公司扩产项目延期或终止，交付能力受限。",
    ],
    [
        "公司海外业务受阻，出口订单明显下滑。",
        "公司境外市场拓展受挫，出海业务收入萎缩。",
        "公司遭遇海外贸易壁垒或制裁，出口受限制。",
    ],
    [
        "公司遭大股东减持，市场信心受到打击。",
        "公司控股股东及实控人减持股份，引发担忧。",
        "公司高管及核心股东密集减持套现。",
    ],
    [
        "公司终止股权激励计划，管理层激励落空。",
        "公司取消限制性股票或期权激励，业绩考核未达标。",
        "公司员工持股计划提前终止或折价退出。",
    ],
    [
        "公司产品降价，毛利率面临下行压力。",
        "公司下调主力产品销售价格，行业价格战加剧。",
        "公司产品售价持续下跌，盈利空间被大幅压缩。",
    ],
    [
        "公司核心客户流失，收入来源受到冲击。",
        "公司失去大客户订单或被踢出供应链体系。",
        "公司主要客户采购额锐减，合作关系终止。",
    ],
    [
        "公司研发进展不及预期，产品竞争力下降。",
        "公司关键技术研发失败或临床试验终止。",
        "公司重点研发项目延期，技术优势削弱。",
    ],
    [
        "公司业绩不及市场预期，营收利润承压。",
        "公司季度财报表现低迷，扣非净利润大幅低于预期。",
        "公司盈利能力恶化，毛利率与净利率双降。",
    ],
    [
        "公司资质认证失效或受限，经营受到影响。",
        "公司行业准入许可被吊销或暂停，合规资质受损。",
        "公司未通过监管认证审核，业务开展受阻。",
    ],
    [
        "公司发生债务违约，流动性风险明显上升。",
        "公司重大合同违约或终止，应收账款面临坏账。",
        "公司债券逾期未能兑付，信用评级遭下调。",
    ],
    [
        "公司收到监管问询函或被立案调查。",
        "公司因信披违规遭证监会处罚或警示函。",
        "公司遭到机构下调评级或集中看空。",
    ],
    [
        "公司计提大额商誉减值，业绩受到拖累。",
        "公司主营业务量价齐跌，经营现金流大幅恶化。",
        "公司计提大额资产减值准备，侵蚀当期利润。",
    ],
    [
        "公司股东质押爆仓，控制权存在变数。",
        "公司控股股东高比例质押面临平仓或司法冻结风险。",
        "公司战略转型失败，新业务亏损拖累整体业绩。",
    ],
    [
        "公司资金链紧张，项目进展不及预期。",
        "公司融资受阻或银行账户被冻结，现金流告急。",
        "公司面临行业政策收紧或不利监管，景气度下行。",
    ],
]

# 向后兼容单句模板列表（取每组首句）
POSITIVE_TEMPLATES = [g[0] for g in POSITIVE_TEMPLATE_GROUPS]
NEGATIVE_TEMPLATES = [g[0] for g in NEGATIVE_TEMPLATE_GROUPS]


def _get_model():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME, device=EMBED_DEVICE)
    return model

#去掉 related_code 为空的行
def read_news():
    files = sorted(PROCESSED_DATA_DIR.glob("*.csv"))
    dfs = []
    for f in files:
        dfs.append(
            pd.read_csv(
                f,
                usecols=["content", "time", "related_code"],
                dtype=str,
                keep_default_na=False,
            )
        )
    df = pd.concat(dfs, ignore_index=True)

    df["related_code"] = df["related_code"].str.strip()
    df = df[df["related_code"] != ""].reset_index(drop=True)

    df["date"] = pd.to_datetime(df["time"]).dt.normalize()
    df = df[(df["date"] >= START_DATE) & (df["date"] <= END_DATE)].reset_index(drop=True)

    print(f"读取新闻完成：共 {len(df)} 条有效新闻（{START_DATE.date()} ~ {END_DATE.date()}）")
    return df


def _load_or_compute_news_embeddings(texts):
    cache_path = CACHE_DIR / "news_embeddings.npy"
    if cache_path.exists():
        print(f"加载缓存的新闻向量: {cache_path}")
        return np.load(cache_path)

    print("开始向量化新闻 content ...")
    model = _get_model()
    emb = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, emb)
    print(f"新闻向量已缓存到 {cache_path}，shape={emb.shape}")
    return emb


def _load_or_compute_dict_embeddings():
    cache_path = CACHE_DIR / "dict_proto_embeddings.npy"
    if cache_path.exists():
        print(f"加载缓存的原型字典向量: {cache_path}")
        return np.load(cache_path)

    model = _get_model()

    def _encode_groups(groups):
        protos = []
        for grp in groups:
            vecs = model.encode(
                grp,
                batch_size=16,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype(np.float32)
            mean_v = vecs.mean(axis=0)
            norm = np.linalg.norm(mean_v)
            protos.append(mean_v / (norm + 1e-8))
        return np.vstack(protos).astype(np.float32)

    pos = _encode_groups(POSITIVE_TEMPLATE_GROUPS)
    neg = _encode_groups(NEGATIVE_TEMPLATE_GROUPS)
    dict_emb = np.vstack([pos, neg])

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, dict_emb)
    print(f"原型字典向量已缓存到 {cache_path}，shape={dict_emb.shape}")
    return dict_emb


# 每条新闻的情绪得分：选最接近的多句原型组，向该组归一化方向轴 normalize(pos_proto - neg_proto) 投影
def compute_total_interpretation(news_emb, dict_emb):
    n_pos = len(POSITIVE_TEMPLATE_GROUPS)
    pos_proto = dict_emb[:n_pos]
    neg_proto = dict_emb[n_pos:]

    pos_sim = np.clip(news_emb @ pos_proto.T, -1.0, 1.0)
    neg_sim = np.clip(news_emb @ neg_proto.T, -1.0, 1.0)
    best_pair = np.argmax(np.maximum(pos_sim, neg_sim), axis=1)

    diff_vec = pos_proto - neg_proto
    diff_norm = np.linalg.norm(diff_vec, axis=1, keepdims=True) + 1e-8
    dir_axis = diff_vec / diff_norm

    proj = news_emb @ dir_axis.T
    rows = np.arange(news_emb.shape[0])
    total = proj[rows, best_pair]
    return total


def load_stock_universe():
    stock = pd.read_csv(RAW_DATA_DIR / "股票代码.csv", dtype={"Stkcd": str})
    codes = sorted(stock["Stkcd"].str.zfill(6).unique().tolist())
    return codes

#把每条新闻的总解释度聚合到 (股票, 自然日)，再做 EMA 递归
def build_factor_panel(news_df, total_interp):
    work = news_df[["related_code", "date"]].copy()
    work["hype"] = total_interp

    #被哄抬度 = 当天该股票相关新闻总解释度之和
    agg = work.groupby(["related_code", "date"], as_index=False)["hype"].sum()
    agg.columns = ["Stkcd", "date", "hype"]

    codes = load_stock_universe()
    dates = pd.date_range(START_DATE, END_DATE, freq="D")

    pivot = agg.pivot_table(index="Stkcd", columns="date", values="hype", aggfunc="sum")
    pivot = pivot.reindex(index=codes, columns=dates).fillna(0.0) # 无新闻的 (股票, 日期) 组合在 pivot_table 中为 NaN，需显式补 0，
    hype_matrix = pivot.values.astype(np.float64)  

    #2022-01-01 初始为 0
    factor = np.zeros_like(hype_matrix)
    for t in range(1, factor.shape[1]):
        factor[:, t] = EMA_DECAY * factor[:, t - 1] + EMA_GAIN * hype_matrix[:, t]

    return codes, dates, factor


def save_factor_files(codes, dates, factor):
    FACTOR_DIR.mkdir(parents=True, exist_ok=True)
    n_days = len(dates)
    for i in range(n_days):
        out = pd.DataFrame({"Stkcd": codes, "factor_value": factor[:, i]})
        out.to_csv(FACTOR_DIR / f"{dates[i]:%Y-%m-%d}.csv", index=False)
    print(f"因子已保存：{n_days} 个文件 -> {FACTOR_DIR}")


def main():
    news_df = read_news()

    texts = news_df["content"].tolist()
    news_emb = _load_or_compute_news_embeddings(texts)
    dict_emb = _load_or_compute_dict_embeddings()

    total_interp = compute_total_interpretation(news_emb, dict_emb)
    codes, dates, factor = build_factor_panel(news_df, total_interp)
    save_factor_files(codes, dates, factor)


if __name__ == "__main__":
    main()
