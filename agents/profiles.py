"""Per-company knowledge an agent may use: what it can offer and the hard limits it must never exceed."""
LIMITS = {
    "Swiggy":     {"max_cashback_inr": 100, "max_discount_pct": 10, "offer_types": ["order discount", "delivery bundle"]},
    "Zomato":     {"max_cashback_inr": 100, "max_discount_pct": 10, "offer_types": ["dining offer", "delivery bundle"]},
    "PhonePe":    {"max_cashback_inr": 100, "max_discount_pct": 5,  "offer_types": ["UPI cashback", "wallet reward"]},
    "HDFC Bank":  {"max_cashback_inr": 500, "max_discount_pct": 10, "offer_types": ["card offer", "no-cost EMI", "vehicle loan"]},
    "Flipkart":   {"max_cashback_inr": 200, "max_discount_pct": 15, "offer_types": ["sale placement", "fulfilment bundle"]},
    "Bajaj Auto": {"max_cashback_inr": 2000, "max_discount_pct": 5, "offer_types": ["test-drive", "financing scheme"]},
    "MakeMyTrip": {"max_cashback_inr": 300, "max_discount_pct": 10, "offer_types": ["travel bundle", "hotel voucher"]},
    "Ola":        {"max_cashback_inr": 150, "max_discount_pct": 20, "offer_types": ["ride voucher"]},
    "BookMyShow": {"max_cashback_inr": 150, "max_discount_pct": 15, "offer_types": ["ticket combo", "F&B bundle"]},
    "Jio":        {"max_cashback_inr": 100, "max_discount_pct": 10, "offer_types": ["data pack", "OTT bundle"]},
}
DEFAULT_LIMITS = {"max_cashback_inr": 50, "max_discount_pct": 5, "offer_types": ["co-marketing"]}


def limits_for(company: str) -> dict:
    return LIMITS.get(company, DEFAULT_LIMITS)
