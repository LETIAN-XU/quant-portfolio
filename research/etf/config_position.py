#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
因子仓位配置模块

参考因子策略v1/config_position.py 和 动量策略v3.2/config.py

核心仓+机动仓架构：
- 核心仓：连续仓位（满仓/半仓），根据信号强度自动切换，不止损不止盈
- 机动仓：二值仓位（0/1），带止损/止盈/强制调仓
"""
import pandas as pd

# ============================================================
# ETF风险等级分层
# ============================================================
ETF_RISK_LEVEL = {
    'BOND30Y': 'low',      # 国债，最稳定
    'GOLD': 'low',         # 黄金，避险资产
    'HS300': 'medium',     # 沪深300，大盘蓝筹
    'SP500': 'medium',     # 标普500，大盘蓝筹
    'SOYBEAN': 'high',     # 豆粕，大宗商品，波动大
    'HSTECH': 'high',      # 恒生科技，成长风格，波动最大
}

# ============================================================
# 各因子仓位配置（核心仓+机动仓架构）
# ============================================================
POSITION_CONFIGS = {

    # -------------------- 动量因子 --------------------
    'momentum': {
        'name': '动量策略',
        'type': 'trend_following',
        'core_total': 0.60,       # 核心仓60%
        'flexible_total': 0.40,   # 机动仓40%
        'core': {
            'BOND30Y': 0.25,    # 国债25%
            'GOLD': 0.15,       # 黄金15%
            'HS300': 0.10,      # 沪深300 10%
            'SP500': 0.10,     # 标普500 10%
        },
        'flexible': {
            'HSTECH': 0.20,    # 恒生科技20%
            'SOYBEAN': 0.20,    # 豆粕20%
        },
        'hst_warmup_days': 60,
    },

    # -------------------- RSI均值回归 --------------------
    'rsi': {
        'name': 'RSI均值回归策略',
        'type': 'mean_reversion',
        'core_total': 0.65,       # 核心仓65%
        'flexible_total': 0.35,   # 机动仓35%
        'core': {
            'BOND30Y': 0.248,   # 国债24.8%
            'GOLD': 0.205,      # 黄金20.5%
            'HS300': 0.118,     # 沪深300 11.8%
            'SP500': 0.079,    # 标普500 7.9%
        },
        'flexible': {
            'SOYBEAN': 0.1995,   # 豆粕19.95%
            'HSTECH': 0.1505,    # 恒生科技15.05%
        },
    },

    # -------------------- 布林带突破 --------------------
    'bb_breakout': {
        'name': '布林带突破策略',
        'type': 'trend_following',
        'core_total': 0.60,       # 核心仓60%
        'flexible_total': 0.40,   # 机动仓40%
        'core': {
            'BOND30Y': 0.220,   # 国债22.0% (原0.37×0.594)
            'GOLD': 0.178,      # 黄金17.8% (原0.30×0.594)
            'HS300': 0.119,     # 沪深300 11.9% (原0.20×0.594)
            'SP500': 0.083,    # 标普500 8.3% (原0.14×0.594)
        },
        'flexible': {
            'SOYBEAN': 0.220,   # 豆粕22.0% (原0.55×0.40)
            'HSTECH': 0.180,    # 恒生科技18.0% (原0.45×0.40)
        },
    },

    # -------------------- 均线差值 --------------------
    'sma_diff': {
        'name': '均线差值策略',
        'type': 'trend_following',
        'core_total': 0.55,       # 核心仓55%
        'flexible_total': 0.45,   # 机动仓45%
        'core': {
            'SP500': 0.182,   # 美股18.2% (原0.33×0.55)
            'HS300': 0.148,   # A股14.8% (原0.27×0.55)
            'GOLD': 0.121,    # 黄金12.1% (原0.22×0.55)
            'BOND30Y': 0.099, # 国债9.9% (原0.18×0.55)
        },
        'flexible': {
            'HSTECH': 0.252,  # 科技25.2% (原0.56×0.45)
            'SOYBEAN': 0.198, # 商品19.8% (原0.44×0.45)
        },
    },

    # -------------------- 量能因子 --------------------
    'vol': {
        'name': '量能策略',
        'type': 'momentum',
        'core_total': 0.60,       # 核心仓60%
        'flexible_total': 0.40,   # 机动仓40%
        'core': {
            'SP500': 0.180,      # 美股18.0% (原0.30×0.60)
            'HS300': 0.162,      # A股16.2% (原0.27×0.60)
            'GOLD': 0.138,       # 黄金13.8% (原0.23×0.60)
            'BOND30Y': 0.120,    # 国债12.0% (原0.20×0.60)
        },
        'flexible': {
            'HSTECH': 0.220,     # 科技22.0% (原0.55×0.40)
            'SOYBEAN': 0.180,    # 商品18.0% (原0.45×0.40)
        },
    },

    # -------------------- 非流动性 --------------------
    'illiq': {
        'name': '非流动性策略',
        'type': 'mean_reversion',
        'core_total': 0.70,       # 核心仓70%
        'flexible_total': 0.30,   # 机动仓30%
        'core': {
            'BOND30Y': 0.280,    # 国债28.0% (原0.40×0.70)
            'GOLD': 0.217,       # 黄金21.7% (原0.31×0.70)
            'SP500': 0.119,      # 大蓝筹11.9% (原0.17×0.70)
            'HS300': 0.077,      # A股7.7% (原0.11×0.70)
        },
        'flexible': {
            'HSTECH': 0.180,     # 科技18.0% (原0.60×0.30)
            'SOYBEAN': 0.120,    # 商品12.0% (原0.40×0.30)
        },
    },

    # -------------------- 波动率双模式 --------------------
    'volatility': {
        'name': '波动率双模式策略',
        'type': 'dual_mode',
        'core_total': 0.60,       # 核心仓60%
        'flexible_total': 0.40,   # 机动仓40%
        'core': {
            'BOND30Y': 0.198,    # 国债19.8% (原0.33×0.60)
            'GOLD': 0.180,       # 黄金18.0% (原0.30×0.60)
            'SP500': 0.120,      # 美股12.0% (原0.20×0.60)
            'HS300': 0.102,      # A股10.2% (原0.17×0.60)
        },
        'flexible': {
            'HSTECH': 0.220,     # 科技22.0% (原0.55×0.40)
            'SOYBEAN': 0.180,    # 商品18.0% (原0.45×0.40)
        },
    },
}


# ============================================================
# 验证配置
# ============================================================
def validate_position_configs():
    """验证所有因子的仓位配置"""
    for factor, config in POSITION_CONFIGS.items():
        core_sum = sum(config['core'].values())
        flexible_sum = sum(config['flexible'].values())
        assert abs(core_sum - config['core_total']) < 0.001, \
            f"{factor}核心仓总和非法: {core_sum} != {config['core_total']}"
        assert abs(flexible_sum - config['flexible_total']) < 0.001, \
            f"{factor}机动仓总和非法: {flexible_sum} != {config['flexible_total']}"
    print("仓位配置验证通过！")


def apply_position_config(positions, factor_name):
    """
    将原始信号仓位转换为config_position配置的差异化仓位
    原始positions: 核心仓(0/0.5/1) + 机动仓(0/1) = 实际仓位权重
    """
    pos_config = POSITION_CONFIGS.get(factor_name)
    if pos_config is None:
        return positions

    core_total = pos_config['core_total']
    flexible_total = pos_config['flexible_total']
    core_alloc = pos_config['core']
    flexible_alloc = pos_config['flexible']

    weighted_positions = pd.DataFrame(0.0, index=positions.index, columns=positions.columns)

    for etf in positions.columns:
        core_weight = core_alloc.get(etf, 0)
        flexible_weight = flexible_alloc.get(etf, 0)
        # 直接使用权重，核心仓和机动仓权重已经是完整比例（相加=1），不再×0.6或×0.4
        total_weight = core_weight + flexible_weight
        weighted_positions[etf] = positions[etf] * total_weight

    return weighted_positions


if __name__ == '__main__':
    validate_position_configs()
    print("\n各因子仓位配置汇总：")
    print("=" * 70)
    for factor, config in POSITION_CONFIGS.items():
        print(f"\n【{factor}】{config['name']}")
        print(f"  类型: {config['type']}")
        print(f"  核心仓({config['core_total']:.0%}): {config['core']}")
        print(f"  机动仓({config['flexible_total']:.0%}): {config['flexible']}")