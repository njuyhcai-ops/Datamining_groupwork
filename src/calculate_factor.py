"""
因子构造流程：
1. 读取 data/processed_data 下的日频新闻，拼接成一个 DataFrame，并去掉 related_code 为空的行；
2. 用 BGE 中文句向量模型（BAAI/bge-small-zh-v1.5）把每条新闻的 content 向量化；
3. 读取 synthetic_data/ 下的 128 对拟真利好/利空基准新闻（按 id、topic、scenario 严格配对），
   同样编码为 256 条单位向量（前 128 为利好，后 128 为利空）；
   （也可通过 --benchmark proto25 切回旧版 25 组短句原型模板做对照。）
4. 每条新闻向量与全部（利好/利空）基准对求余弦相似度，只取最接近的那一对；
5. 每条新闻的情绪得分 = 新闻向量在该对归一化方向轴 normalize(pos_proto - neg_proto) 上的投影；
6. 股票每个交易日 D 的"被哄抬度" = 该股票在 D 日开盘前已公开、归属 D 日的相关新闻总解释度之和（无新闻则为 0）；
7. 因子值按交易日序列递归：factor_t = 0.31 * factor_{t-1} + 0.9 * 被哄抬度_t；
8. 新闻归属日 D 的因子使用 D 日 09:25 之前公开的信息，可以在 D 日开盘价买入
   （09:25 为开盘集合竞价结束；可再用 EXECUTION_LAG_TRADING_DAYS 延后执行）。

新闻的时间归属（point-in-time）：发布时间严格早于交易日 D 的 09:25:00 才归 D 日；
D 日 09:25:00 及之后（包括盘中、盘后晚间）、周末与节假日发布的新闻归下一个交易日。
因此前一晚的新闻会进入下一交易日因子，并按下一交易日开盘价执行，而不是用盘后信息
赚取发布当天的收益。EMA 只在交易日上递推，且只在交易日保存因子。

输出：data/factor 下按 {年}-{月}-{日}.csv 保存全市场股票每个交易日的可交易因子值。
回测需使用 data/cache/prices_all_a_qfq_open.csv 的前复权开盘价（D 日开盘 -> D+k 日开盘）。
"""

import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "rawdata"
PROCESSED_DATA_DIR = DATA_DIR / "processed_data"
FACTOR_DIR = DATA_DIR / "factor"
CACHE_DIR = DATA_DIR / "cache"
SYNTHETIC_DATA_DIR = PROJECT_ROOT / "synthetic_data"
SYNTHETIC_POS_CSV = SYNTHETIC_DATA_DIR / "positive_news.csv"
SYNTHETIC_NEG_CSV = SYNTHETIC_DATA_DIR / "negative_news.csv"
DEFAULT_BENCHMARK = "synthetic"  # "synthetic" (128对拟真基准) 或 "proto25" (旧版25组短句)
DEFAULT_SCORING = "mean_diff"    # "mean_diff"（最优，平均距离差）、"argmax_pair"（先匹配单对）、"max_match"（最近正负极值差）

START_DATE = pd.Timestamp("2022-01-01")
END_DATE = pd.Timestamp("2026-08-08")

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cpu")

# EMA 递归权重：factor_t = EMA_DECAY * factor_{t-1} + EMA_GAIN * 被哄抬度_t
EMA_DECAY = 0.31
EMA_GAIN = 0.9

# 新闻时间截断（北京时间，数据中的 time 为无时区的北京时间）：
# A 股开盘集合竞价 09:15-09:25，09:25 后无法再按当日开盘价成交。
# 因此只有严格早于交易日 D 09:25:00 发布的新闻才进入 D 日信号；09:25:00 及之后、
# 周末、节假日发布的新闻归属下一个交易日。
CUTOFF_TIME = pd.Timedelta(hours=9, minutes=25)

# 信号归属日 D -> 用哪个交易日的开盘价建仓（只支持向后延迟）。
# 0 = 基准口径：D 日因子只含 D 日 09:25 前已公开的新闻，按 D 日开盘价买入。
# 1 = 更保守：D 日因子按 D+1 日开盘价买入，收益从 D+1 日开盘起算。
EXECUTION_LAG_TRADING_DAYS = 0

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


def _encode_texts(texts, batch_size=32, show_progress_bar=False):
    """用 BAAI/bge-small-zh-v1.5 编码文本为 L2 归一化 float32 向量。

    优先使用 sentence_transformers；若环境未安装，则回退到等价的
    transformers AutoModel（CLS pooling + L2 normalize，max_length=512）。
    """
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(MODEL_NAME, device=EMBED_DEVICE)
        return model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
    except ModuleNotFoundError:
        from huggingface_hub import snapshot_download
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer

        try:
            model_path = snapshot_download(MODEL_NAME, local_files_only=True)
            tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, do_lower_case=True)
            model = AutoModel.from_pretrained(model_path, local_files_only=True)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, do_lower_case=True)
            model = AutoModel.from_pretrained(MODEL_NAME)

        device = torch.device(EMBED_DEVICE)
        model.to(device)
        model.eval()

        chunks = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                # sentence_bert_config.json specifies do_lower_case=True for bge-small-zh-v1.5
                batch = [t.lower() for t in texts[start : start + batch_size]]
                encoded = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                encoded = {k: v.to(device) for k, v in encoded.items()}
                outputs = model(**encoded)
                cls_emb = outputs.last_hidden_state[:, 0]
                cls_emb = F.normalize(cls_emb, p=2, dim=1)
                chunks.append(cls_emb.cpu().numpy().astype(np.float32))
        return np.vstack(chunks).astype(np.float32)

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
        emb = np.load(cache_path)
        # 缓存只按行序对应 read_news() 的输出；行数不一致说明新闻集合变了，
        # 继续使用会把向量配错新闻。
        if emb.ndim != 2 or emb.shape[0] != len(texts):
            raise ValueError(
                f"新闻向量缓存 shape={emb.shape} 与当前新闻数 {len(texts)} 不一致；"
                f"请删除 {cache_path} 后重跑以重新编码"
            )
        return emb

    print("开始向量化新闻 content ...")
    emb = _encode_texts(texts, batch_size=64, show_progress_bar=True)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, emb)
    print(f"新闻向量已缓存到 {cache_path}，shape={emb.shape}")
    return emb


def load_synthetic_benchmarks():
    """读取 synthetic_data/ 下的利好/利空拟真基准新闻并校验严格配对。"""
    if not SYNTHETIC_POS_CSV.exists() or not SYNTHETIC_NEG_CSV.exists():
        raise FileNotFoundError(
            f"缺少新基准文本文件：{SYNTHETIC_POS_CSV} 或 {SYNTHETIC_NEG_CSV}"
        )
    pos_df = pd.read_csv(SYNTHETIC_POS_CSV, dtype=str, keep_default_na=False)
    neg_df = pd.read_csv(SYNTHETIC_NEG_CSV, dtype=str, keep_default_na=False)
    required = {"id", "topic", "scenario", "title", "content"}
    if not required.issubset(pos_df.columns) or not required.issubset(neg_df.columns):
        raise ValueError(f"基准文本缺少必要列，需要：{sorted(required)}")
    if len(pos_df) != len(neg_df) or len(pos_df) == 0:
        raise ValueError(f"正负基准样本数量不匹配：pos={len(pos_df)}, neg={len(neg_df)}")
    if not (
        (pos_df["id"] == neg_df["id"]).all()
        and (pos_df["topic"] == neg_df["topic"]).all()
        and (pos_df["scenario"] == neg_df["scenario"]).all()
    ):
        raise ValueError("positive_news.csv 与 negative_news.csv 未按 (id, topic, scenario) 严格对齐")
    if (pos_df["content"].str.strip() == "").any() or (neg_df["content"].str.strip() == "").any():
        raise ValueError("基准文本中存在空 content")
    return pos_df, neg_df


def _load_or_compute_dict_embeddings(benchmark=DEFAULT_BENCHMARK, force=False):
    if benchmark == "synthetic":
        cache_path = CACHE_DIR / "dict_synthetic_embeddings.npy"
        if cache_path.exists() and not force:
            print(f"加载缓存的新拟真基准向量: {cache_path}")
            return np.load(cache_path)

        pos_df, neg_df = load_synthetic_benchmarks()
        print(f"编码 synthetic_data 基准文本：{len(pos_df)} 对（共 {len(pos_df) * 2} 篇 content）...")
        pos = _encode_texts(pos_df["content"].tolist(), batch_size=32)
        neg = _encode_texts(neg_df["content"].tolist(), batch_size=32)
        dict_emb = np.vstack([pos, neg]).astype(np.float32)

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, dict_emb)
        print(f"新拟真基准向量已缓存到 {cache_path}，shape={dict_emb.shape}")
        return dict_emb

    if benchmark == "proto25":
        cache_path = CACHE_DIR / "dict_proto_embeddings.npy"
        if cache_path.exists() and not force:
            print(f"加载缓存的旧原型字典向量: {cache_path}")
            return np.load(cache_path)

        def _encode_groups(groups):
            protos = []
            for grp in groups:
                vecs = _encode_texts(grp, batch_size=16)
                mean_v = vecs.mean(axis=0)
                norm = np.linalg.norm(mean_v)
                protos.append(mean_v / (norm + 1e-8))
            return np.vstack(protos).astype(np.float32)

        pos = _encode_groups(POSITIVE_TEMPLATE_GROUPS)
        neg = _encode_groups(NEGATIVE_TEMPLATE_GROUPS)
        dict_emb = np.vstack([pos, neg]).astype(np.float32)

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, dict_emb)
        print(f"旧原型字典向量已缓存到 {cache_path}，shape={dict_emb.shape}")
        return dict_emb

    raise ValueError(f"不支持的 benchmark 类型：{benchmark}，可选 synthetic / proto25")


# 每条新闻的情绪得分：选最接近的利好/利空配对基准，向该对归一化方向轴 normalize(pos_proto - neg_proto) 投影
def compute_total_interpretation(news_emb, dict_emb, scoring=DEFAULT_SCORING):
    if dict_emb.ndim != 2 or dict_emb.shape[0] % 2 != 0:
        raise ValueError(f"dict_emb 形状异常（行数需为偶数且二维）：{dict_emb.shape}")
    n_pos = dict_emb.shape[0] // 2
    pos_proto = dict_emb[:n_pos]
    neg_proto = dict_emb[n_pos:]

    if scoring == "mean_diff":
        # 平均余弦距离差：mean_i cos(x, p_i) - mean_j cos(x, n_j) == x @ (mean(P) - mean(N))
        axis = (pos_proto.mean(axis=0) - neg_proto.mean(axis=0)).astype(np.float32)
        return (news_emb @ axis).astype(np.float32)

    if scoring == "max_match":
        pos_sim = np.clip(news_emb @ pos_proto.T, -1.0, 1.0)
        neg_sim = np.clip(news_emb @ neg_proto.T, -1.0, 1.0)
        return (pos_sim.max(axis=1) - neg_sim.max(axis=1)).astype(np.float32)

    if scoring == "argmax_pair":
        pos_sim = np.clip(news_emb @ pos_proto.T, -1.0, 1.0)
        neg_sim = np.clip(news_emb @ neg_proto.T, -1.0, 1.0)
        best_pair = np.argmax(np.maximum(pos_sim, neg_sim), axis=1)

        diff_vec = pos_proto - neg_proto
        diff_norm = np.linalg.norm(diff_vec, axis=1, keepdims=True) + 1e-8
        dir_axis = diff_vec / diff_norm

        proj = news_emb @ dir_axis.T
        rows = np.arange(news_emb.shape[0])
        return proj[rows, best_pair].astype(np.float32)

    raise ValueError(f"不支持的 scoring 类型：{scoring}，可选 mean_diff / argmax_pair / max_match")


def load_stock_universe():
    stock = pd.read_csv(RAW_DATA_DIR / "股票代码.csv", dtype={"Stkcd": str})
    codes = sorted(stock["Stkcd"].str.zfill(6).unique().tolist())
    return codes

def load_trading_days():
    """读取交易日历（data/cache/trading_days.csv，提取自前复权行情缓存的交易日索引）。"""
    path = CACHE_DIR / "trading_days.csv"
    if not path.exists():
        raise FileNotFoundError(f"缺少交易日历：{path}")
    raw = pd.read_csv(path, dtype=str)["trade_date"]
    days = pd.DatetimeIndex(pd.to_datetime(raw, format="%Y-%m-%d", errors="raise"))
    days = days.normalize().drop_duplicates().sort_values()
    if days.empty:
        raise ValueError(f"交易日历为空：{path}")
    return days


def assign_signal_dates(publish_time, trading_days, cutoff_time=CUTOFF_TIME):
    """把新闻发布时间映射到它能被使用的最早信号交易日。

    取第一个满足 "该交易日的 cutoff_time > 发布时间" 的交易日（严格早于截止时刻），即：
    - 交易日 09:25:00 之前发布 -> 当日；
    - 交易日 09:25:00 及之后发布 -> 下一个交易日；
    - 周末 / 节假日发布 -> 下一个交易日。
    若发布时间晚于最后一个交易日 cutoff，返回 NaT。
    """
    ts = pd.to_datetime(pd.Series(publish_time))
    if ts.isna().any():
        raise ValueError("发布时间中存在无法解析的 NaT")
    ticks = pd.DatetimeIndex(trading_days)
    cutoff_dt = ticks + pd.Timedelta(cutoff_time)
    # side="right": 找到第一个 cutoff > 发布时间的交易日；恰好落在 cutoff 时刻的新闻
    # 无法用于该日开盘成交，顺延至下一交易日（保守处理）。
    pos = cutoff_dt.searchsorted(ts.to_numpy(), side="right")
    signal = pd.Series(pd.NaT, index=ts.index, dtype="datetime64[ns]")
    valid = pos < len(cutoff_dt)
    signal.loc[valid] = ticks[pos[valid]].to_numpy()
    return signal


#把每条新闻的总解释度聚合到 (股票, 信号交易日)，再在交易日序列上做 EMA 递归
def build_factor_panel(news_df, total_interp, trading_days=None,
                       execution_lag=EXECUTION_LAG_TRADING_DAYS):
    if trading_days is None:
        trading_days = load_trading_days()
    trading_days = pd.DatetimeIndex(trading_days).normalize().drop_duplicates().sort_values()
    dates = trading_days[(trading_days >= START_DATE) & (trading_days <= END_DATE)]
    if len(dates) == 0:
        raise ValueError("交易日历在 START_DATE ~ END_DATE 内没有交易日")
    if len(total_interp) != len(news_df):
        raise ValueError(f"情绪得分数量 {len(total_interp)} 与新闻数量 {len(news_df)} 不一致")
    execution_lag = int(execution_lag)
    if execution_lag < 0 or execution_lag >= len(dates):
        raise ValueError(f"execution_lag 必须在 [0, {len(dates) - 1}] 内，收到 {execution_lag}")

    signal_date = assign_signal_dates(news_df["time"], trading_days)
    work = pd.DataFrame(
        {
            "Stkcd": news_df["related_code"].to_numpy(),
            "signal_date": signal_date.to_numpy(),
            "hype": np.asarray(total_interp, dtype=np.float64),
        }
    )
    in_window = (
        work["signal_date"].notna()
        & (work["signal_date"] >= dates[0])
        & (work["signal_date"] <= dates[-1])
    )
    n_dropped = int((~in_window).sum())
    if n_dropped:
        print(f"丢弃 {n_dropped} 条信号归属日超出因子窗口的新闻")
    work = work.loc[in_window]

    # 被哄抬度 = 该股票在该交易日 09:25 前已发布新闻的总解释度之和
    agg = work.groupby(["Stkcd", "signal_date"], as_index=False)["hype"].sum()

    codes = load_stock_universe()
    pivot = agg.pivot_table(index="Stkcd", columns="signal_date", values="hype", aggfunc="sum")
    pivot = pivot.reindex(index=codes, columns=dates).fillna(0.0)  # 缺失的 (股票, 交易日) 补 0
    hype_matrix = pivot.values.astype(np.float64)

    # 只在交易日序列上递推；首日之前因子为 0，故首日 factor = EMA_GAIN * 首日信号
    ema = np.zeros_like(hype_matrix)
    ema[:, 0] = EMA_GAIN * hype_matrix[:, 0]
    for t in range(1, ema.shape[1]):
        ema[:, t] = EMA_DECAY * ema[:, t - 1] + EMA_GAIN * hype_matrix[:, t]

    # 默认再往后取 execution_lag 个交易日，保证每个因子日期都是可以用当日开盘价建仓的日期。
    # lag=1 时，2022-01-05 的因子 = 截至 2022-01-04 09:25 的 EMA；日期序列因此少最后 lag 天。
    if execution_lag:
        return codes, dates[execution_lag:], ema[:, :-execution_lag].copy()
    return codes, dates, ema


def save_factor_files(codes, dates, factor):
    FACTOR_DIR.mkdir(parents=True, exist_ok=True)
    n_days = len(dates)
    date_stems = [f"{d:%Y-%m-%d}" for d in dates]
    for i in range(n_days):
        out = pd.DataFrame({"Stkcd": codes, "factor_value": factor[:, i]})
        out.to_csv(FACTOR_DIR / f"{date_stems[i]}.csv", index=False)

    # 旧版本按自然日生成，含周末/节假日（以及本次窗口外的日期）；清理为仅保留交易日文件
    keep = set(date_stems)
    stale = [
        f for f in FACTOR_DIR.glob("*.csv")
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", f.stem) and f.stem not in keep
    ]
    for f in stale:
        f.unlink()
    print(f"因子已保存：{n_days} 个交易日文件 -> {FACTOR_DIR}")
    if stale:
        print(f"已清理 {len(stale)} 个非交易日/窗口外的旧因子文件")


def main(benchmark=DEFAULT_BENCHMARK, scoring=DEFAULT_SCORING, force_dict=False):
    trading_days = load_trading_days()
    news_df = read_news()

    texts = news_df["content"].tolist()
    news_emb = _load_or_compute_news_embeddings(texts)
    dict_emb = _load_or_compute_dict_embeddings(benchmark=benchmark, force=force_dict)

    total_interp = compute_total_interpretation(news_emb, dict_emb, scoring=scoring)
    codes, dates, factor = build_factor_panel(
        news_df, total_interp, trading_days=trading_days
    )
    save_factor_files(codes, dates, factor)
    cutoff_minutes = int(CUTOFF_TIME.total_seconds() // 60)
    print(
        f"基准文本：{benchmark}（{dict_emb.shape[0] // 2} 对），打分方式：{scoring}；"
        f"因子日期：{dates[0]:%Y-%m-%d} ~ {dates[-1]:%Y-%m-%d}，共 {len(dates)} 个交易日；"
        f"新闻截止 {cutoff_minutes // 60:02d}:{cutoff_minutes % 60:02d}（严格早于），"
        f"执行滞后 {EXECUTION_LAG_TRADING_DAYS} 个交易日开盘"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="计算日频新闻情绪因子")
    parser.add_argument(
        "--benchmark",
        choices=("synthetic", "proto25"),
        default=DEFAULT_BENCHMARK,
        help="基准文本：synthetic（synthetic_data 128 对拟真新闻，默认）或 proto25（旧版 25 组短句）",
    )
    parser.add_argument(
        "--scoring",
        choices=("mean_diff", "argmax_pair", "max_match"),
        default=DEFAULT_SCORING,
        help="打分方式：mean_diff（平均余弦距离差，默认）、argmax_pair（先匹配单对）或 max_match（最近正负极值差）",
    )
    parser.add_argument(
        "--force-dict",
        action="store_true",
        help="忽略本地基准向量缓存并重新编码",
    )
    args = parser.parse_args()
    main(benchmark=args.benchmark, scoring=args.scoring, force_dict=args.force_dict)
