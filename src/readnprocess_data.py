import re
import unicodedata
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "rawdata"
PROCESSED_DATA_DIR = DATA_DIR / "processed_data"

#清洗股票名称
def _clean_name(name):
    name = unicodedata.normalize("NFKC", str(name))
    name = re.sub(r"\s+", "", name) 
    name = name.strip("【】[]（）() ") 
    name = re.sub(r"^(S\*ST|\*ST|SST|ST|PT|S)(?=[\u4e00-\u9fff])", "", name) 
    name = re.sub(r"^退市", "", name)
    name = re.sub(r"(退市|退)$", "", name)
    name = re.sub(r"(A股|B股|A|B)$", "", name)           
    return name

#读取股票代码文件
def get_stock_code(stock_code_file=None):
    stock_code_file = stock_code_file or (RAW_DATA_DIR / "股票代码.csv")
    df = pd.read_csv(stock_code_file, dtype={"Stkcd": str})
    df["Stkcd"] = df["Stkcd"].str.zfill(6)
    df["Stknme_clean"] = df["Stknme"].apply(_clean_name)
    return df

#拼接数据
def readnconcact_data(start_year, end_year, file_path=None):
    file_path = Path(file_path) if file_path else RAW_DATA_DIR
    df_list = []
    for year in range(start_year, end_year + 1):
        path = file_path / f"{year}财联社历史新闻.csv"
        if not path.exists():
            print(f"跳过不存在的文件: {path}")
            continue
        print(f"Reading data for year: {year}")
        df_list.append(pd.read_csv(path))

    if not df_list:
        return pd.DataFrame()

    df = pd.concat(df_list, ignore_index=True)
    print(f"Finished reading and concatenating data. Total records: {len(df)}")
    return df

#把每条新闻映射到具体股票代码
def map_news_to_stock(df, stock_code_file=None):
    stock_df = get_stock_code(stock_code_file)

    # 清洗后的名称可能重复，保留首个
    stock_df = stock_df.drop_duplicates(subset="Stknme_clean", keep="first")
    name2code = dict(zip(stock_df["Stknme_clean"], stock_df["Stkcd"]))

    df = df.copy()

    title_cand = (
        df["title"]
        .fillna("")
        .astype(str)
        .str.split(r"：|:", n=1, regex=True)
        .str[0]
        .apply(_clean_name)
    )

    bracket = df["content"].fillna("").str.extract(r"【(.*?)】", expand=False)
    content_cand = (
        bracket.fillna("")
        .str.split(r"：|:", n=1, regex=True)
        .str[0]
        .apply(_clean_name)
    )

    related = title_cand.map(name2code)
    related = related.fillna(content_cand.map(name2code))

    unmatched = related.isna()
    if unmatched.any():
        names_sorted = sorted(name2code.keys(), key=len, reverse=True)
        pattern = "(" + "|".join(re.escape(n) for n in names_sorted) + ")"
        text = (
            df["title"].fillna("").astype(str)
            + " "
            + df["content"].fillna("").astype(str)
        )
        found = text[unmatched].str.extract(pattern, expand=False)
        related = related.where(~unmatched, found.map(name2code))

    df["related_code"] = related.fillna("").astype(str)
    hit = int((df["related_code"] != "").sum())
    print(f"新闻映射完成：共 {len(df)} 条，命中 {hit} 条，覆盖率 {hit / len(df):.2%}")
    return df

#把日频数据保存为‘{年}-{月}-{日}.csv’
def split_and_save_daily(df, output_dir=None):
    output_dir = Path(output_dir) if output_dir else PROCESSED_DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    df = df.copy()
    df["date"] = pd.to_datetime(df["time"]).dt.date

    file_count = 0
    for date, group in df.groupby("date", sort=True):
        fname = date.strftime("%Y-%m-%d") + ".csv"
        group.drop(columns=["date"]).to_csv(output_dir / fname, index=False)
        file_count += 1

    print(f"已按日拆分并保存 {file_count} 个文件到 {output_dir}")
    return file_count


if __name__ == "__main__":
    df = readnconcact_data(start_year=2026, end_year=2026)
    df = map_news_to_stock(df)
    split_and_save_daily(df)
