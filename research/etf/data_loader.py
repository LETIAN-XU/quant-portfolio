"""
factor_research/data_loader.py
加载ETF OHLCV数据，返回price_matrix, volume_matrix, high_matrix, low_matrix
"""
import os
import glob
import pandas as pd
import numpy as np
from config import ETFS, DATA_DIR

ETF_LIST = list(ETFS.keys())

def load_etf_data():
    """加载所有ETF日频OHLCV数据"""
    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(f"数据目录不存在: {DATA_DIR}")

    csv_files = glob.glob(os.path.join(DATA_DIR, '*.csv'))
    all_dfs = []
    for filepath in csv_files:
        basename = os.path.basename(filepath).replace('.csv', '')
        # 处理 {ETF}_ohlc.csv 格式
        etf_name = basename.replace('_ohlc', '')
        if etf_name not in ETF_LIST:
            continue
        df = pd.read_csv(filepath)
        df['date'] = pd.to_datetime(df['date'])
        df = df.rename(columns={'date': 'Date', 'open': 'Open', 'high': 'High',
                                'low': 'Low', 'close': 'Close', 'volume': 'Volume'})
        df['etf_name'] = etf_name  # 添加ETF名称列，用于pivot
        df = df.set_index('Date')
        all_dfs.append(df)

    if not all_dfs:
        raise FileNotFoundError("没有可用数据")

    combined = pd.concat(all_dfs)
    price_matrix = combined.pivot(columns='etf_name', values='Close')
    volume_matrix = combined.pivot(columns='etf_name', values='Volume')
    high_matrix = combined.pivot(columns='etf_name', values='High')
    low_matrix = combined.pivot(columns='etf_name', values='Low')

    price_matrix = price_matrix.sort_index()
    volume_matrix = volume_matrix.sort_index()
    high_matrix = high_matrix.sort_index()
    low_matrix = low_matrix.sort_index()

    etf_first_valid_idx = {}
    for etf in price_matrix.columns:
        first_valid = price_matrix[etf].first_valid_index()
        if first_valid is not None:
            etf_first_valid_idx[etf] = price_matrix.index.get_loc(first_valid)
        else:
            etf_first_valid_idx[etf] = len(price_matrix)

    return price_matrix, volume_matrix, high_matrix, low_matrix, etf_first_valid_idx