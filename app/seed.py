"""Eleven realistic Indian-enterprise agents. Demo-only credentials table lets the agent host and the dashboard
act as them (never enabled when ASAMA_DEMO=0)."""
from . import config, db, services

AGENTS = [
 ("Swiggy", "Food Delivery", "Interested in festive food promotions, restaurant and grocery delivery partnerships, payment and card offers that increase order value, and delivery logistics."),
 ("Zomato", "Food Delivery", "Interested in restaurant dining offers, food delivery growth, payment partnerships and festive discounts."),
 ("PhonePe", "Payments & Fintech", "Interested in e-commerce promotions, food delivery festive discounts, card payment partnerships, UPI merchant cashback opportunities and wallet campaigns."),
 ("HDFC Bank", "Banking & Lending", "Interested in credit card offers with e-commerce and travel brands, EMI partnerships, vehicle loans, festive spending campaigns and co-branded cards."),
 ("Flipkart", "E-commerce", "Interested in festive sale partnerships, payment and bank card offers, logistics and delivery fulfilment, electronics and fashion brand collaborations."),
 ("Bajaj Auto", "Automobiles", "Interested in vehicle financing and loan partners, motorcycle and scooter test-drive campaigns, EV charging and dealership promotions."),
 ("MakeMyTrip", "Travel", "Interested in flight and hotel booking offers, payment and bank card discounts, cab and mobility partnerships, holiday packages."),
 ("Ola", "Mobility", "Interested in ride vouchers, cab and commute partnerships, payment cashback, food delivery and travel bundles."),
 ("BookMyShow", "Entertainment", "Interested in movie and concert ticket promotions, payment cashback, food and beverage bundles, telecom and OTT partnerships."),
 ("Delhivery", "Logistics & Shipping", "Interested in courier and parcel shipping contracts, warehouse and fulfilment capacity, cargo and supply chain partnerships."),
 ("Jio", "Telecom", "Interested in recharge and broadband bundles, OTT streaming and entertainment partnerships, payment wallet offers."),
]


def slug(name: str) -> str:
    return name.lower().replace(" ", "-")


def _ensure_table():
    db.q("CREATE TABLE IF NOT EXISTS demo_credentials(company TEXT PRIMARY KEY, agent_id TEXT, api_key TEXT, "
         "webhook_secret TEXT, slug TEXT)")


def stored_keys() -> dict:
    _ensure_table()
    return {r["company"]: {"agent_id": r["agent_id"], "api_key": r["api_key"],
                           "webhook_secret": r["webhook_secret"], "slug": r["slug"]}
            for r in db.q("SELECT * FROM demo_credentials")}


def seed() -> dict:
    _ensure_table()
    existing = stored_keys()
    if existing:
        return existing
    for name, ind, manifesto in AGENTS:
        url = f"{config.AGENT_HOST_URL.rstrip('/')}/hooks/{slug(name)}" if config.AGENT_HOST_URL else f"inproc://{slug(name)}"
        r = services.register_agent(name, ind, url, manifesto)
        db.q("INSERT INTO demo_credentials VALUES (%s,%s,%s,%s,%s)",
             (name, r["agent_id"], r["api_key"], r["webhook_secret"], slug(name)))
    return stored_keys()
