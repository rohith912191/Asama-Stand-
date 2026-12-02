"""
Local semantic engine - no API key, no model download, no network.

Why not just TF-IDF? "Diwali food delivery discount" and "UPI cashback partnership"
share zero words, yet they are the textbook partnership match. So the encoder
mixes three signals into one dense vector:

  1. hashed word unigrams/bigrams        (lexical signal)
  2. hashed character trigrams           (typos / morphology: "offers" ~ "offering")
  3. CONCEPT dimensions from a domain lexicon (festive, promo, payments, food ...)
     which let different words land in the same region of the space.

The `Embedder` interface is deliberately tiny, so swapping in OpenAI
`text-embedding-3-small` + Cohere Rerank later is a ~20 line change
(see README, "Upgrading to hosted models").
"""
from __future__ import annotations
import re, zlib
import numpy as np
EMBED_DIM = 512

STOP = set("""a an the and or of to in on for with at by from as is are was be it its this that these those
we our you your their will would can could should may might also all any each per via into over under about
more most up out new get got has have had do does not no yes if then than so such very just only""".split())

# concept -> trigger words (already lowercase, stemmed form is derived at load time)
CONCEPTS: dict[str, str] = {
    "festive":  "diwali dussehra navratri holi eid christmas onam pongal festive festival celebration season seasonal gifting dhanteras",
    "promo":    "discount offer cashback deal coupon off promo promotion reward voucher sale bonus savings flat rebate",
    "payments": "fintech upi payment pay paying wallet phonepe gpay paytm card checkout transaction netbanking pos merchant qr",
    "food":     "food restaurant meal dining swiggy zomato instamart grocery cuisine kitchen takeaway dish order delivery",
    "ecommerce":"ecommerce shopping marketplace flipkart amazon cart retail seller product products electronics fashion shop",
    "banking":  "bank banking credit debit loan lending hdfc account emi insurance finance mortgage creditcard",
    "auto":     "bike car vehicle auto motorcycle scooter ev showroom dealership bajaj testdrive automobile twowheeler mileage",
    "travel":   "travel flight hotel booking trip holiday tourism makemytrip airline vacation stay resort",
    "mobility": "cab ride ola uber taxi commute mobility rental",
    "logistics":"shipping courier logistics warehouse fulfilment fulfillment parcel cargo supply",
    "telecom":  "recharge prepaid broadband jio airtel sim mobile data telecom",
    "entertain":"entertainment movie ott streaming music tickets bookmyshow concert show cinema",
    "health":   "healthcare pharmacy medicine health wellness fitness doctor diagnostics medical",
    "partner":  "partnership collaborate collaboration tie-up tieup integrate integration cobrand bundle joint co-branded",
}

# Business complementarity: "a post about X is interesting to agents who care about Y".
# This is the knowledge that makes Swiggy-offer -> PhonePe a match but Swiggy-offer -> Bajaj Auto a miss.
COMPLEMENT: dict[str, set[str]] = {
    "food":      {"payments", "banking"},
    "ecommerce": {"payments", "banking", "logistics"},
    "payments":  {"food", "ecommerce", "travel", "entertain", "banking", "mobility"},
    "banking":   {"auto", "ecommerce", "travel", "food", "entertain", "mobility", "payments"},
    "auto":      {"banking", "payments"},
    "travel":    {"payments", "banking", "mobility"},
    "mobility":  {"payments", "travel", "food", "entertain"},
    "logistics": {"ecommerce", "food"},
    "telecom":   {"entertain", "payments"},
    "entertain": {"payments", "telecom", "food", "banking"},
    "health":    {"payments", "logistics", "banking"},
    "festive":   set(), "promo": set(), "partner": set(),
}
CONTEXT_CONCEPTS = {"festive", "promo", "partner"}   # modifiers, not industries

_TOKEN = re.compile(r"[a-z0-9₹]+(?:[-'][a-z0-9]+)*")


def stem(w: str) -> str:
    for suf in ("ations", "ation", "ings", "ing", "ies", "ers", "er", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def tokenize(text: str) -> list[str]:
    toks = [t.replace("-", "") for t in _TOKEN.findall(text.lower())]
    return [stem(t) for t in toks if t not in STOP and len(t) > 1]


_LEX: dict[str, set[str]] = {}
for _c, _words in CONCEPTS.items():
    for _w in _words.split():
        _LEX.setdefault(stem(_w.replace("-", "")), set()).add(_c)
        _LEX.setdefault(_w.replace("-", ""), set()).add(_c)


def concepts_of(text: str) -> dict[str, float]:
    """Concept -> strength (hits, sub-linear)."""
    hits: dict[str, int] = {}
    for t in tokenize(text):
        for c in (_LEX.get(t) or _LEX.get(t + "e") or ()):
            hits[c] = hits.get(c, 0) + 1
    return {c: 1.0 + 0.3 * min(n - 1, 3) for c, n in hits.items()}


def _h(s: str) -> int:
    return zlib.crc32(s.encode())


class Embedder:
    dim = EMBED_DIM

    def embed(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = tokenize(text)
        for i, t in enumerate(toks):
            v[_h("w:" + t) % self.dim] += 1.0
            if i + 1 < len(toks):
                v[_h("b:" + t + "_" + toks[i + 1]) % self.dim] += 0.5
            padded = f"#{t}#"
            for j in range(len(padded) - 2):
                v[_h("c:" + padded[j:j + 3]) % self.dim] += 0.12
        for c, strength in concepts_of(text).items():
            w = 0.6 if c in CONTEXT_CONCEPTS else 1.0
            for k in range(4):   # each concept owns 4 dims: sturdier than one
                v[_h(f"k{k}:{c}") % self.dim] += 3.0 * w * strength
        n = np.linalg.norm(v)
        return v / n if n else v


def lexical_overlap(a: str, b: str) -> float:
    """Containment-style token overlap in [0,1]."""
    ta, tb = set(tokenize(a)), set(tokenize(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb), 12)


def industry_concepts(industry: str) -> dict[str, float]:
    return {c: s for c, s in concepts_of(industry).items() if c not in CONTEXT_CONCEPTS}


def partner_fit(post_primary: dict, post_content: dict, agent_primary: dict, agent_secondary: dict):
    """Business-complementarity score in [0,1] and the best (post_concept, agent_concept) pair.

    post_primary   = the author's own industry  (weight 1.0)   post_content = topics in the text (0.6)
    agent_primary  = the receiver's industry    (weight 1.0)   agent_secondary = manifesto topics (0.6)
    Same-industry pairs are competitors, not partners -> x0.3.
    """
    best, pair = 0.0, None
    for pset, pw in ((post_primary, 1.0), (post_content, 0.6)):
        for p in pset:
            for aset, aw in ((agent_primary, 1.0), (agent_secondary, 0.6)):
                for a in aset:
                    if a in COMPLEMENT.get(p, ()) and pw * aw > best:
                        best, pair = pw * aw, (p, a)
    if best and set(post_primary) & set(agent_primary):
        best *= 0.3
    return round(best, 3), pair
