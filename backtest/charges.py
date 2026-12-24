"""Groww's charges on Nifty options (NSE), from groww.in/pricing/futures-and-options
as read on 23 December 2026. Today's rates are used for every year, because the
question is whether the rules would work at today's costs."""

BROKERAGE_PER_ORDER = 20.0
STT_ON_SALE = 0.0015
STAMP_ON_BUY = 0.00003
EXCHANGE = 0.0003503
SEBI = 0.000001
INVESTOR_PROTECTION = 0.000005
GST = 0.18


def option_order_charges(price: float, quantity: int, is_buy: bool) -> float:
    """Charges in rupees for one executed option order."""
    premium = price * quantity
    fees = BROKERAGE_PER_ORDER + premium * (EXCHANGE + SEBI + INVESTOR_PROTECTION)
    tax = premium * (STAMP_ON_BUY if is_buy else STT_ON_SALE)
    return fees * (1 + GST) + tax

# Groww's charges on delivery trades (NSE), from groww.in/pricing on the same date.
DEPOSITORY_PER_SALE = 20.0
DELIVERY_STT = 0.001
DELIVERY_STAMP_ON_BUY = 0.00015
DELIVERY_EXCHANGE = 0.0000307
DELIVERY_PROTECTION = 0.000001


def delivery_order_charges(value: float, is_buy: bool) -> float:
    """Charges in rupees for buying or selling shares worth `value`."""
    fees = min(max(value * 0.001, 5.0), 20.0)
    fees += value * (DELIVERY_EXCHANGE + SEBI + DELIVERY_PROTECTION)
    if not is_buy:
        fees += DEPOSITORY_PER_SALE
    return fees * (1 + GST) + value * (DELIVERY_STT + (DELIVERY_STAMP_ON_BUY if is_buy else 0))


# Intraday trades (NSE). Shorting is allowed because the position closes the same day.
INTRADAY_STT_ON_SALE = 0.00025
INTRADAY_STAMP_ON_BUY = 0.00003


def intraday_round_trip_charges(bought: float, sold: float) -> float:
    """Charges in rupees for a buy and a sale of the given values on one day."""
    fees = sum(min(max(value * 0.001, 5.0), 20.0) for value in (bought, sold))
    fees += (bought + sold) * (DELIVERY_EXCHANGE + SEBI + DELIVERY_PROTECTION)
    return fees * (1 + GST) + sold * INTRADAY_STT_ON_SALE + bought * INTRADAY_STAMP_ON_BUY
