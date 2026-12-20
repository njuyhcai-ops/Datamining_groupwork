import levistock as lk
import pandas as pd
import numpy as np
import time
from datetime import datetime, date

def get_anouncements(start_year,end_year):
    for year in range(start_year, end_year + 1):
        start_date = f"{year}-01-01"
        end_date = f"{year}-12-31"

        # 生成日期序列
        date_list = pd.date_range(start=start_date, end=end_date, freq="D")

        # 用于存储每日新闻,记录获取失败的日期
        df_list = []
        failed_dates = []

        # 逐日获取新闻
        for date in date_list:
            date_str = date.strftime("%Y-%m-%d") #lk接口传入的参数必须是字符串
            try:
                data = lk.news_telegraph_cls(date=date_str,category="company")
                df = pd.DataFrame(data)
                df_list.append(df)
                print(f"{date_str} 的新闻获取成功，共 {len(df)} 条新闻")

            except Exception as e:
                failed_dates.append(date_str)
                print(f"{date_str} 获取失败：{e}")

        # 输出获取失败的日期
        print(f"获取失败的日期：{failed_dates}")

        #拼接新闻
        if len(df_list) > 0:
            df_all = pd.concat(df_list, ignore_index=True)
            df_all.to_csv(f"data/rawdata/{year}财联社历史新闻.csv",index=False)

if __name__ == "__main__":
    get_anouncements(start_year=2022, end_year=2026)
    print("新闻获取完成")