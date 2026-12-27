"""
factor_research/config.py
统一配置：ETF列表、费率、策略参数
参考因子策略v1/config_position.py 和 动量策略v3.2/config.py
"""
import os

# ========== 路径配置 ==========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
# 网格搜索结果
GRID_SEARCH_DIR = os.path.join(RESULTS_DIR, 'gridsearch')
# 投票筛选结果
VOTE_RESULTS_DIR = os.path.join(RESULTS_DIR, 'vote')
# 全量回测结果
BACKTEST_RESULTS_DIR = os.path.join(RESULTS_DIR, 'backtest')

# ========== ETF配置（来自因子策略v1） ==========
ETF_CONFIG = {
    'SP500': {'name': '博时标普500ETF', 'start_date': '20191205'},
    'HS300': {'name': '华泰柏瑞沪深300ETF', 'start_date': '20191205'},
    'HSTECH': {'name': '华泰柏瑞恒生科技ETF', 'start_date': '20210601'},
    'SOYBEAN': {'name': '华夏豆粕ETF', 'start_date': '20191205'},
    'GOLD': {'name': '华安黄金ETF', 'start_date': '20191205'},
    'BOND30Y': {'name': '鹏扬30年国债ETF', 'start_date': '20191205'},
}

ETFS = {
    'SP500': {'code': '513500.SH', 'start': '2019-12-05', 'risk': 'medium'},
    'HS300': {'code': '510300.SH', 'start': '2019-12-05', 'risk': 'medium'},
    'HSTECH': {'code': '513130.SH', 'start': '2021-06-01', 'risk': 'high'},
    'SOYBEAN': {'code': '159985.SZ', 'start': '2019-12-05', 'risk': 'high'},
    'GOLD': {'code': '518880.SH', 'start': '2019-12-05', 'risk': 'low'},
    'BOND30Y': {'code': '511090.SH', 'start': '2019-12-05', 'risk': 'low'},
}

# ========== 交易成本配置（来自因子策略v1/config_position.py） ==========
FEE_RATE = 0.0003      # 单边手续费 0.03%
SLIPPAGE = 0.001       # 滑点 0.1%

# 各ETF日费率（管理费+托管费，年化后分摊到每日）（来自因子策略v1）
DAILY_FEE_RATE = {
    'BOND30Y': 0.0002 / 365,   # 国债：管理费0.02%
    'GOLD': 0.0008 / 365,      # 黄金：管理费0.06% + 托管费0.02%
    'HS300': 0.0002 / 365,     # 沪深300：管理费0.15% + 托管费0.05%
    'SP500': 0.0008 / 365,     # 标普500：管理费0.60% + 托管费0.20%
    'SOYBEAN': 0.0006 / 365,   # 豆粕：管理费0.50% + 托管费0.10%
    'HSTECH': 0.0005 / 365,    # 恒生科技：管理费0.20% + 托管费0.05%
}

# ========== 策略参数 ==========
RISK_FREE_RATE = 0.02
STOP_LOSS = 0.08       # 统一8%止损（不参与网格搜索）
TAKE_PROFIT = 0.20     # 统一20%止盈（不参与网格搜索）
REBALANCE_DAYS = 20    # 统一20天强制调仓（不参与网格搜索）
FLEX_MA_PERIOD = 20    # 机动仓均线周期（不参与网格搜索）
WARMUP_PERIOD = 60     # 预热期（来自因子策略v1）
TRADING_DAYS_PER_YEAR = 252

# ========== Walk-Forward配置（来自因子策略v1） ==========
WF_TRAIN_YEARS = 2
WF_TEST_YEARS = 1
WF_STEP_YEARS = 1

# ========== 因子参数网格（完整版，来自因子策略v1/backtest_walkforward.py） ==========
PARAM_GRIDS = {
    'momentum': {
        'momentum_period': [30, 60],
        'ma_period': [30, 60],
        'take_profit': [0.10, 0.15, 0.20, 0.25],
        'rebalance_days': [5, 10, 20, 30],
    },
    'sma_diff': {
        'short_ma': [10, 15, 20, 30],
        'long_ma': [30, 40, 60],
        'long_threshold': [0.002, 0.005, 0.008, 0.01],
        'short_threshold': [-0.01, -0.008, -0.005, -0.002],
        'take_profit': [0.10, 0.15, 0.20, 0.25],
        'rebalance_days': [5, 10, 20, 30],
    },
    'bb_breakout': {
        'bb_period': [15, 20, 30],
        'bb_std': [1.5, 2, 2.5],
        'ma_period': [15, 30, 60],
        'take_profit': [0.10, 0.15, 0.20, 0.25],
        'rebalance_days': [5, 10, 20, 30],
    },
    'rsi': {
        'rsi_period': [12, 18, 24],
        'ma_period': [15, 20, 30],
        'buy_threshold': [0.35, 0.40, 0.45],
        'sell_threshold': [0.55, 0.60, 0.65, 0.70],
        'take_profit': [0.10, 0.15, 0.20, 0.25],
        'rebalance_days': [5, 10, 20, 30],
    },
    'volatility': {
        'volatility_period': [10, 20, 30],
        'ma_period': [15, 20, 30],
        'hv_z_buy': [-1.5, -1.0, -0.5],
        'hv_z_sell': [1.0, 1.5, 2.0],
        'take_profit': [0.10, 0.15, 0.20, 0.25],
        'rebalance_days': [5, 10, 20, 30],
    },
    'illiq': {
        'illiq_period': [10, 20, 30],
        'buy_percentile': [15, 20, 25],
        'sell_percentile': [75, 80, 85],
        'take_profit': [0.10, 0.15, 0.20, 0.25],
        'rebalance_days': [5, 10, 20, 30],
    },
    'vol': {
        'vol_period': [10, 20, 30],
        'buy_threshold': [-2, -1.5, -1, -0.5],
        'sell_threshold': [0.5, 1, 1.5, 2],
        'take_profit': [0.10, 0.15, 0.20, 0.25],
        'rebalance_days': [5, 10, 20, 30],
    },
}

# ========== 7个因子列表 ==========
FACTORS = ['momentum', 'sma_diff', 'bb_breakout', 'rsi', 'volatility', 'illiq', 'vol']