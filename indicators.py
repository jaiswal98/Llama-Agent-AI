"""Technical indicators. Each returns the latest value, or None when there are
too few prices to calculate it. Prices are ordered oldest first."""


def sma(prices: list[float], period: int) -> float | None:
    """Simple moving average."""
    if len(prices) < period:
        return None
    return sum(prices[-period:]) / period


def ema(prices: list[float], period: int) -> float | None:
    """Exponential moving average, seeded with the first simple average."""
    if len(prices) < period:
        return None
    value = sum(prices[:period]) / period
    weight = 2 / (period + 1)
    for price in prices[period:]:
        value += (price - value) * weight
    return value


def rsi(prices: list[float], period: int = 14) -> float | None:
    """Relative Strength Index with Wilder's smoothing."""
    if len(prices) <= period:
        return None
    changes = [b - a for a, b in zip(prices, prices[1:])]
    gain = sum(max(c, 0) for c in changes[:period]) / period
    loss = sum(max(-c, 0) for c in changes[:period]) / period
    for change in changes[period:]:
        gain = (gain * (period - 1) + max(change, 0)) / period
        loss = (loss * (period - 1) + max(-change, 0)) / period
    if gain + loss == 0:
        return 50.0  # The price never moved.
    return 100 * gain / (gain + loss)
