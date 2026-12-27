"""factors包"""
from .momentum import calculate_momentum_signals
from .sma_diff import calculate_sma_diff_signals
from .bb_breakout import calculate_bb_breakout_signals
from .rsi import calculate_rsi_signals
from .volatility import calculate_volatility_signals

from .vol import calculate_vol_signals

SIGNAL_FUNCTIONS = {
    'momentum': calculate_momentum_signals,
    'sma_diff': calculate_sma_diff_signals,
    'bb_breakout': calculate_bb_breakout_signals,
    'rsi': calculate_rsi_signals,
    'volatility': calculate_volatility_signals,

    'vol': calculate_vol_signals,
}