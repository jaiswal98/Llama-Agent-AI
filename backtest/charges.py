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
