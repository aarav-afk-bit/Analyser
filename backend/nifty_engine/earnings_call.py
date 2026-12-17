"""Earnings-call transcript analyser.

A transparent, dictionary-based reader of conference-call transcripts (the format Indian listed companies
file with the exchanges). It does what a sell-side analyst does on a first pass:

* splits prepared remarks from the Q&A and attributes text to speakers (management / analyst / moderator);
* measures tone with finance-specific word lists in the spirit of Loughran & McDonald (2011) — generic
  sentiment dictionaries misread words like "liability", "tax" or "crude" — with negation handling;
* separates uncertainty and hedging ("may", "could", "approximately") from confident language ("will",
  "definitely", "committed");
* pulls out forward-looking guidance statements and the numbers attached to them (%, bps, ₹ crore / lakh);
* extracts KPIs used in Indian disclosures (revenue, EBITDA, PAT, NIM, GNPA/NNPA, CASA, order book …);
* scores tone by topic (demand, margins, costs, asset quality, capex …), flags red-flag language and
  measures how evasive answers in the Q&A are — refusals, deferrals ("we'll get back to you"), vague
  time-shifting, answers that skip the question's subject, and questions that ask for a number but
  get none;
* compares against the previous quarter's call when one is supplied.

Limits, stated plainly: word counting does not understand sarcasm, context or sector nuance; the published
evidence is that call tone carries a small, slow-moving signal for the stock, and essentially none for the
NIFTY index over one or two sessions. Use it to structure a reading of the call, not to replace it.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

# ── Word lists ──────────────────────────────────────────────────────────────
# Stems are matched as prefixes (e.g. "improv" matches improve / improved / improvement). They are
# compact, finance-oriented lists written for this tool, in the style of the Loughran-McDonald categories.

POSITIVE = """
achiev advanc attain beat benefit best better boost breakthrough buoyant certaint
collaborat compelling confident confidence delight deliver efficien empower enabl encourag enhanc
excel exceed exceptional excit expand favorabl favourabl gain good great healthy highest improv
increas innovat leader leadership momentum opportunit optimis optimiz outperform pleased positive
profitab progress prosper rebound record recover resilien reward robust satisf smooth solid stabl
strength strong succeed success superior surpass sustainab traction tailwind upbeat upgrad upside
upturn win winning
""".split()

NEGATIVE = """
adverse against attrition bad burden challeng closure collaps concern constrain contract
correction costly crisis critical damag decelerat declin decreas default deficien deficit delay
delinquen deteriorat difficult disappoint disrupt downgrad downside downturn drag drop erod
fail fall fell force-majeure fraud halt hamper harm headwind hurt impair inability inadequa
inflationary investigat lag litigat lose loss losses lower miss moderat muted negative obstacl
penalt pressur problem provision recession reduc restat restructur risk sharp shortfall shortage
slippage slow slump soft stagnat strain stress subdued suspend tepid threat tough turbulen
uncollect underperform unfavorabl unfavourabl unprofitab volatil weak worse worst write-off writeoff
""".split()

UNCERTAINTY = """
almost ambigu anticipat apparent appear approximat assum believ conceiv conditional contingen
could depend deviat doubt estimat exposure fluctuat hope hypothe imprecis indefinite likel
may maybe might nearly occasional pending perhaps possibl predict preliminar presum probab
reassess recalculat reconsider revis risk rough seem sometim speculat sudden tentativ
uncertain unclear undetermin unforeseen unknown unpredict unproven unsettled vari volatil
""".split()

HEDGE = """
approximately around broadly could fairly generally hopefully largely likely may maybe might
more-or-less perhaps possibly probably reasonably relatively roughly somewhat sort-of
to-some-extent typically
""".split()

STRONG = """
absolutely always assure certainly clearly commit committed confident definitely determined
firmly guarantee highest-ever must never strongly sure undoubtedly unquestionabl will
""".split()

NEGATORS = {"not", "no", "never", "neither", "nor", "none", "nobody", "nothing", "without", "hardly",
            "barely", "isn't", "wasn't", "aren't", "weren't", "don't", "doesn't", "didn't", "won't",
            "can't", "cannot", "couldn't", "shouldn't", "wouldn't", "haven't", "hasn't", "hadn't", "lack",
            "lacks", "lacking"}

FORWARD_CUES = re.compile(
    r"\b(expect\w*|guid\w*|outlook|target\w*|aim\w*|anticipat\w*|going forward|next (?:year|quarter|fiscal|"
    r"few quarters)|in the coming|over the (?:next|medium|long) term|plan(?:s|ned|ning)? to|intend\w*|"
    r"project\w*|forecast\w*|should (?:be|see|grow|reach)|will (?:be|see|grow|reach|achieve|deliver)|"
    r"fy ?'?\d{2}|h[12] ?fy|q[1-4] ?fy|by (?:the end of )?(?:fy|20\d\d))\b", re.I)
RAISE = re.compile(r"\b(rais\w*|upgrad\w*|revis\w* (?:it )?up\w*|increas\w* (?:our|the) guidance|"
                   r"higher (?:end|guidance)|better than (?:earlier|guided))\b", re.I)
CUT = re.compile(r"\b(lower\w* (?:our|the) guidance|cut\w*|revis\w* (?:it )?down\w*|downgrad\w*|"
                 r"moderat\w* (?:our|the) guidance|lower end|below (?:our|the) guidance|tone down)\b", re.I)
MAINTAIN = re.compile(r"\b(maintain\w*|reiterat\w*|retain\w*|stick to|on track|unchanged|reaffirm\w*)\b", re.I)

DEFLECTION = [
    r"we (?:do not|don't) (?:give|provide|comment|share|disclose)",
    r"(?:would|will) not (?:like to|be able to|want to) (?:comment|share|disclose|give|speculate)",
    r"not in a position to", r"(?:difficult|hard|tough) to (?:say|comment|predict|quantify)",
    r"too early to (?:say|comment)", r"(?:get|come) back to you", r"take (?:it|this) offline",
    r"can(?:not|'t) (?:comment|give|share|disclose|quantify)", r"as I (?:said|mentioned) earlier",
    r"would not want to speculate", r"(?:no|not) specific guidance", r"let(?:'s| us) not get into",
    r"we(?:'ll| will) have to wait", r"not something we (?:track|disclose|share)", r"I (?:would|will) refrain",
    r"(?:prefer|rather) not to",
]
DEFLECTION_RE = re.compile("|".join(DEFLECTION), re.I)

# Non-answers by type. "deflection" (kept for compatibility) is any of them.
NON_ANSWER = {
    "refusal": [
        r"we (?:do not|don't|won't|will not) (?:give|provide|comment|share|disclose|break (?:it|that) (?:up|down))",
        r"(?:would|will) not (?:like to|be able to|want to) (?:comment|share|disclose|give|speculate|get into)",
        r"not in a position to", r"can(?:not|'t) (?:comment|give|share|disclose|quantify|get into)",
        r"would not want to speculate", r"(?:no|not) (?:specific|explicit) guidance", r"let(?:'s| us) not get into",
        r"not something we (?:track|disclose|share|guide on)", r"I (?:would|will) refrain", r"(?:prefer|rather) not to",
        r"(?:is|are|it's) (?:sub[- ]?judice|confidential|commercially sensitive)", r"no comments?\b",
        r"we don't guide", r"not going to (?:comment|guide|share|give)",
    ],
    "deferral": [
        r"(?:get|come) back to you", r"take (?:it|this|that) offline", r"(?:will|shall|can) revert",
        r"connect (?:with you )?(?:separately|offline|later)", r"(?:in|at) (?:due course|an appropriate time)",
        r"(?:will|would) (?:share|update|discuss) (?:it |this |that )?(?:later|separately|in the next)",
        r"(?:investor relations|IR team) (?:will|can) (?:help|share|connect)",
    ],
    "vague": [
        r"(?:difficult|hard|tough) to (?:say|comment|predict|quantify|put a number)",
        r"too early to (?:say|comment|tell|quantify)", r"we(?:'ll| will) have to wait", r"(?:wait and|let's) see",
        r"remains to be seen", r"(?:it|things) (?:is|are) (?:still )?(?:evolving|fluid|dynamic)",
        r"depends on (?:a lot of|many|various) factors",
    ],
    "redirect": [r"as I (?:said|mentioned|explained) (?:earlier|before)", r"as (?:mentioned|discussed) in (?:the|my) opening"],
}
NON_ANSWER_RE = {k: re.compile("|".join(v), re.I) for k, v in NON_ANSWER.items()}

# a question that asks for a figure
ASKS_NUMBER_RE = re.compile(
    r"\b(how much|how many|quantif\w*|what (?:is|was|are|were|would be|will be) the (?:\w+ ){0,3}"
    r"(?:number|figure|amount|percentage|share|rate|margin|growth|guidance|target|range|run[- ]rate|capex|cost)|"
    r"any (?:number|figure|ballpark|range)|ballpark|in (?:terms of )?(?:numbers|percentage|bps|basis points)|"
    r"what kind of (?:growth|margin|number)|give (?:us )?(?:a|some) (?:sense|number|range))\b", re.I)

STOPWORDS = set("""a about above after again all also am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having he her
here hers him his how i if in into is it its itself just me more most my no nor not now of off on once only or other
our ours out over own same she should so some such than that the their theirs them then there these they this those
through to too under until up very was we were what when where which while who whom why will with would you your
yours sir madam thanks thank question questions regarding related could please like know want just
firstly secondly also basically actually sure okay yes yeah one two second first last quarter year""".split())


def _key_terms(text: str) -> set[str]:
    """Content words of a question or answer, crudely stemmed to their first five letters."""
    return {w[:5] for w in _tokens(text) if len(w) > 2 and w not in STOPWORDS and not w.isdigit()}


def answer_evasion(question: str, answer: str) -> dict:
    """Per-answer evasion signals and a 0–1 score. Weights are judgement-based and shown with each answer."""
    types = [k for k, rx in NON_ANSWER_RE.items() if rx.search(answer)]
    qk, ak = _key_terms(question), _key_terms(answer)
    coverage = len(qk & ak) / len(qk) if qk else 1.0
    asks_num = bool(ASKS_NUMBER_RE.search(question))
    gave_num = bool(_numbers(answer))
    words = len(_tokens(answer))
    ca = tone_counts(answer)
    hedge = 1000 * (ca["hedging"] + ca["uncertainty"]) / max(ca["words"], 1)
    reasons = []
    score = 0.0
    if "refusal" in types:
        score += 0.45
        reasons.append("declines to answer")
    if "deferral" in types:
        score += 0.30
        reasons.append("defers the answer to later / offline")
    if "vague" in types:
        score += 0.20
        reasons.append("vague or 'too early to say'")
    if "redirect" in types:
        score += 0.10
        reasons.append("points back to earlier remarks")
    off_topic = len(qk) >= 4 and coverage < 0.2
    if off_topic:
        score += 0.20
        reasons.append(f"addresses few of the question's terms ({coverage:.0%})")
    no_number = asks_num and not gave_num
    if no_number:
        score += 0.25
        reasons.append("a number was asked for; none was given")
    if words < 40:
        score += 0.10
        reasons.append("very short answer")
    if hedge > 40:
        score += 0.10
        reasons.append("heavily hedged")
    return {"non_answer_types": types, "term_coverage": coverage, "asks_number": asks_num, "gave_number": gave_num,
            "off_topic": off_topic, "number_withheld": no_number, "answer_words": words, "hedge_rate": hedge,
            "evasion_score": min(1.0, score), "reasons": reasons}

RED_FLAGS = {
    "One-offs / exceptional items": r"\b(one[- ]?(?:time|off)|exceptional item|extraordinary item|non[- ]recurring)\b",
    "Impairment / write-off": r"\b(impair\w*|write[- ]?(?:off|down)s?|written off)\b",
    "Provisions / asset quality": r"\b(provision\w*|slippages?|npa|stressed asset|restructured book|sma[- ]?[12]|"
                                  r"credit cost\w* (?:rose|increased|went up|higher))\b",
    "Auditor / accounting": r"\b(auditor\w*|qualified opinion|emphasis of matter|restat\w*|change in accounting)\b",
    "Related parties": r"\b(related[- ]party|group compan(?:y|ies) (?:loan|advance))\b",
    "Promoter pledge": r"\b(pledg\w*)\b",
    "Regulatory / legal": r"\b(sebi|show[- ]cause|penalt\w*|litigation|tax demand|regulator\w* action|"
                          r"investigation|enforcement directorate|cbi)\b",
    "Working capital stress": r"\b(receivable days|debtor days|inventory (?:build|pile)|working capital "
                              r"(?:stretch|pressure|intensive)|delayed payments?|collection\w* (?:delay|slow))\b",
    "Liquidity / leverage": r"\b(refinanc\w*|covenant\w*|liquidity (?:crunch|pressure|tight)|default\w*|"
                            r"rating downgrade)\b",
    "Management change": r"\b(resign\w*|stepp(?:ed|ing) down|interim (?:ceo|cfo|md)|succession)\b",
    "Demand weakness": r"\b(demand (?:slowdown|weakness|has been weak|remain\w* weak|soft\w*)|weak demand|"
                       r"subdued demand|destocking|de-?growth)\b",
    "Margin pressure": r"\b(margin (?:pressure|compression|contraction|erosion)|input cost (?:inflation|pressure)|"
                       r"price war|pricing pressure)\b",
}
RED_FLAGS_RE = {k: re.compile(v, re.I) for k, v in RED_FLAGS.items()}

TOPICS = {
    "Demand & volumes": r"\b(demand|volume\w*|order\w*|consumption|offtake|footfall|sales growth|bookings?|"
                        r"enquir\w*|pipeline)\b",
    "Pricing": r"\b(pric\w*|realisation\w*|realization\w*|arpu|yield\w*|tariff\w*)\b",
    "Margins & costs": r"\b(margin\w*|ebitda|cost\w*|raw material\w*|input\w*|commodit\w*|wage\w*|"
                       r"employee expense\w*|operating leverage)\b",
    "Asset quality (lenders)": r"\b(npa|gnpa|nnpa|slippage\w*|credit cost\w*|provision\w*|collection efficiency|"
                               r"write[- ]?offs?|stage ?[23]|restructur\w*)\b",
    "Growth & credit": r"\b(loan growth|advances|disbursement\w*|aum|deposits?|casa|credit growth|loan book)\b",
    "Capex & capacity": r"\b(capex|capacity|expansion|greenfield|brownfield|commission\w*|utili[sz]ation|plant\w*)\b",
    "Balance sheet & cash": r"\b(debt|leverage|cash flow|free cash|working capital|net cash|borrowing\w*|"
                            r"interest cost)\b",
    "Competition": r"\b(competit\w*|market share|new entrant\w*|disrupt\w*|peers?)\b",
    "Regulation & policy": r"\b(regulat\w*|rbi|sebi|government|policy|gst|duty|dutie\w*|budget|pli|subsid\w*)\b",
    "Macro & global": r"\b(macro|inflation|interest rate\w*|monsoon|rural|urban|global|geopolit\w*|export\w*|"
                      r"currency|rupee|tariff\w*|us market)\b",
    "Technology & AI": r"\b(digital\w*|technology|ai|artificial intelligence|gen ?ai|automation|cloud|platform)\b",
    "Guidance": r"\b(guidance|outlook|target\w*|expect\w*|aspiration\w*)\b",
}
TOPICS_RE = {k: re.compile(v, re.I) for k, v in TOPICS.items()}

KPI_TERMS = {
    "Revenue": r"revenue\w*|top[- ]?line|turnover|net sales|sales",
    "EBITDA": r"ebitda",
    "EBITDA margin": r"ebitda margin\w*|operating margin\w*",
    "Gross margin": r"gross margin\w*",
    "PAT": r"\bpat\b|net profit|profit after tax|bottom[- ]?line",
    "EPS": r"\beps\b|earnings per share",
    "NIM": r"\bnim\w*|net interest margin\w*",
    "GNPA": r"\bgnpa\b|gross npa\w*|gross non[- ]performing",
    "NNPA": r"\bnnpa\b|net npa\w*",
    "Credit cost": r"credit cost\w*",
    "CASA": r"\bcasa\b",
    "Loan growth": r"loan growth|advances (?:grew|growth)|credit growth|loan book",
    "Deposit growth": r"deposit\w* (?:grew|growth)",
    "ROE": r"\broe\b|return on equity",
    "ROA": r"\broa\b|return on assets",
    "ROCE": r"\broce\b|return on capital employed",
    "Order book": r"order book|order backlog",
    "Order inflow": r"order inflow\w*|order intake|new orders",
    "Volume growth": r"volume\w* (?:grew|growth)|volume\w*",
    "ARPU": r"\barpu\b",
    "Deal wins / TCV": r"\btcv\b|deal wins?|total contract value",
    "Attrition": r"attrition",
    "Capex": r"\bcapex\b|capital expenditure",
    "Net debt": r"net debt|gross debt|borrowings",
    "Utilisation": r"utili[sz]ation",
    "Same-store sales": r"same[- ]store|like[- ]for[- ]like|\blfl\b|\bssg\b",
}
KPI_RE = {k: re.compile(v, re.I) for k, v in KPI_TERMS.items()}

NUMBER_RE = re.compile(
    r"(?:(?:rs\.?|inr|₹)\s*)?(?<![\w.])(-?\d{1,3}(?:,\d{2,3})*(?:\.\d+)?|-?\d+(?:\.\d+)?)\s*"
    r"(%|percent|per cent|bps|basis points|crores?|cr\b|lakhs?|lacs?|billion|bn\b|million|mn\b|x\b|times)?",
    re.I)

WORD_RE = re.compile(r"[a-z][a-z'\-]*")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(₹0-9])")
SPEAKER_RE = re.compile(
    r"^\s*(?P<name>(?:Mr\.?|Ms\.?|Mrs\.?|Dr\.?)?\s*[A-Z][A-Za-z.'\-]*(?:\s+[A-Z][A-Za-z.'\-]*){0,4})"
    r"(?:\s*[-–—,(]\s*(?P<role>[^:\n]{1,90}?)\)?)?\s*:\s*(?P<text>.*)$")
QA_START = re.compile(
    r"(question[- ]and[- ]answer session|question and answer|q\s*&\s*a session|begin the question|"
    r"open the (?:floor|line) for questions|first question (?:is )?(?:from|comes from)|"
    r"we will now (?:begin|start) the q)", re.I)
ANALYST_INTRO = re.compile(
    r"(?i:question (?:is |comes )?from (?:the line of )?)(?P<name>[A-Z][\w.'\-]*(?:\s+[A-Z][\w.'\-]*){0,3})"
    r"(?:\s+(?i:from|of|with)\s+(?P<firm>[A-Z][\w&'\-]*(?:\s+[A-Z&][\w&'\-]*){0,5}))?")
MGMT_ROLES = re.compile(r"\b(ceo|cfo|coo|cto|md|managing director|chairman|chairperson|chief|president|"
                        r"head|director|executive|founder|promoter|treasurer|investor relations|ir)\b", re.I)


# ── Text utilities ──────────────────────────────────────────────────────────

def _tokens(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def _stem_match(word: str, stems: list[str]) -> bool:
    return any(word.startswith(s) for s in stems)


_cache: dict[str, dict[str, bool]] = {"pos": {}, "neg": {}, "unc": {}, "hedge": {}, "strong": {}}
_lists = {"pos": POSITIVE, "neg": NEGATIVE, "unc": UNCERTAINTY, "hedge": HEDGE, "strong": STRONG}


def _is(kind: str, w: str) -> bool:
    c = _cache[kind]
    if w not in c:
        if kind in ("hedge", "strong"):
            c[w] = w in _lists[kind] or any(w.startswith(s) and len(s) >= 6 for s in _lists[kind])
        else:
            c[w] = _stem_match(w, _lists[kind])
    return c[w]


def tone_counts(text: str) -> dict:
    """Word counts by category with negation: a positive word preceded within three words by a negator
    counts as negative (the Loughran-McDonald convention); negated negatives are left neutral."""
    toks = _tokens(text)
    n = len(toks)
    pos = neg = unc = hedge = strong = 0
    pos_words, neg_words = Counter(), Counter()
    for i, w in enumerate(toks):
        negated = any(t in NEGATORS for t in toks[max(0, i - 3):i])
        if _is("pos", w):
            if negated:
                neg += 1
                neg_words["not " + w] += 1
            else:
                pos += 1
                pos_words[w] += 1
        elif _is("neg", w):
            if not negated:
                neg += 1
                neg_words[w] += 1
        if _is("unc", w):
            unc += 1
        if _is("hedge", w):
            hedge += 1
        if _is("strong", w) and not negated:
            strong += 1
    return {"words": n, "positive": pos, "negative": neg, "uncertainty": unc, "hedging": hedge,
            "strong": strong, "pos_words": pos_words, "neg_words": neg_words}


def _rates(c: dict) -> dict:
    n = max(c["words"], 1)
    pn = c["positive"] + c["negative"]
    return {
        "words": c["words"],
        "net_tone": (c["positive"] - c["negative"]) / pn if pn else 0.0,
        "positive_per_1k": 1000 * c["positive"] / n,
        "negative_per_1k": 1000 * c["negative"] / n,
        "uncertainty_per_1k": 1000 * c["uncertainty"] / n,
        "hedging_per_1k": 1000 * c["hedging"] / n,
        "strong_per_1k": 1000 * c["strong"] / n,
        "conviction_ratio": (c["strong"] + 1) / (c["hedging"] + c["uncertainty"] + 1),
    }


def sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in SENT_SPLIT.split(text) if len(s.strip()) > 3]


def fog_index(text: str) -> float:
    sents = sentences(text)
    words = _tokens(text)
    if not sents or not words:
        return float("nan")
    complex_w = sum(1 for w in words if len(re.findall(r"[aeiouy]+", w)) >= 3)
    return 0.4 * (len(words) / len(sents) + 100 * complex_w / len(words))


# ── Transcript structure ────────────────────────────────────────────────────

def parse_transcript(text: str) -> dict:
    """Split into speaker turns, find where the Q&A starts and classify each speaker."""
    lines = [ln.rstrip() for ln in text.replace("\r", "").split("\n")]
    turns: list[dict] = []
    cur = None
    for ln in lines:
        if not ln.strip():
            continue
        m = SPEAKER_RE.match(ln)
        ok = False
        if m:
            name = m.group("name").strip()
            words = name.split()
            # a speaker label is short, title-cased and not a sentence fragment
            ok = (1 <= len(words) <= 5 and len(name) <= 45 and not name.lower().startswith(("and ", "the ", "so ")))
            if ok and name.lower() in {"note", "disclaimer", "safe harbor", "safe harbour", "date", "time"}:
                ok = False
        if ok:
            cur = {"speaker": m.group("name").strip(), "role": (m.group("role") or "").strip(), "text": m.group("text")}
            turns.append(cur)
        elif cur is not None:
            cur["text"] += " " + ln.strip()
        else:
            cur = {"speaker": "Header", "role": "", "text": ln.strip()}
            turns.append(cur)

    if len(turns) <= 1:  # no speaker labels: treat as one block and split the Q&A by keyword
        m = QA_START.search(text)
        if m:
            return {"turns": [{"speaker": "Unattributed", "role": "", "text": text[:m.start()], "section": "prepared",
                               "kind": "management"},
                              {"speaker": "Unattributed", "role": "", "text": text[m.start():], "section": "qa",
                               "kind": "mixed"}],
                    "qa_start_turn": 1, "speakers": {}, "structured": False}
        return {"turns": [{"speaker": "Unattributed", "role": "", "text": text, "section": "prepared",
                           "kind": "management"}], "qa_start_turn": None, "speakers": {}, "structured": False}

    qa_start = None
    for i, t in enumerate(turns):
        if QA_START.search(t["text"]):
            qa_start = i
            break

    analysts, firms = set(), {}
    for t in turns:
        if t["speaker"].lower() in ("moderator", "operator", "coordinator"):
            for m in ANALYST_INTRO.finditer(t["text"]):
                nm = m.group("name").strip()
                analysts.add(_norm_name(nm))
                if m.group("firm"):
                    firms[_norm_name(nm)] = m.group("firm").strip(" .")

    speakers: dict[str, dict] = {}
    for i, t in enumerate(turns):
        nm = _norm_name(t["speaker"])
        low = t["speaker"].lower()
        section = "qa" if (qa_start is not None and i >= qa_start) else "prepared"
        t["section"] = section
        if low in ("moderator", "operator", "coordinator"):
            kind = "moderator"
        elif low == "header":
            kind = "other"
        elif nm in analysts or _name_in(nm, analysts) or re.search(r"\b(analyst|research|securities|capital|"
                                                                     r"broking|asset management|mutual fund|"
                                                                     r"investments?|advisors?)\b", t["role"], re.I):
            kind = "analyst"
        elif MGMT_ROLES.search(t["role"]) or section == "prepared":
            kind = "management"
        else:
            kind = speakers.get(nm, {}).get("kind", "management")
        t["kind"] = kind
        sp = speakers.setdefault(nm, {"name": t["speaker"], "role": t["role"], "kind": kind, "turns": 0, "words": 0,
                                      "firm": firms.get(nm)})
        sp["turns"] += 1
        sp["words"] += len(_tokens(t["text"]))
        if sp["kind"] != kind and kind in ("analyst", "moderator"):
            sp["kind"] = kind
    for t in turns:  # unify a speaker's kind across turns
        t["kind"] = speakers[_norm_name(t["speaker"])]["kind"]
    return {"turns": turns, "qa_start_turn": qa_start, "speakers": speakers, "structured": True}


def _norm_name(s: str) -> str:
    s = re.sub(r"^(mr|ms|mrs|dr)\.?\s+", "", s.strip().lower())
    return re.sub(r"[^a-z ]", "", s).strip()


def _name_in(nm: str, names: set[str]) -> bool:
    parts = nm.split()
    return any(nm and (nm in a or a in nm or (parts and parts[0] == a.split()[0] and len(parts[0]) > 3)) for a in names)


# ── Extraction ──────────────────────────────────────────────────────────────

RANGE_RE = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:-|–|—|to)\s*(\d+(?:\.\d+)?)\s*"
    r"(%|percent|per cent|bps|basis points|crores?|cr\b|lakhs?|lacs?|billion|bn\b|million|mn\b|x\b|times)",
    re.I)
_UNITS = {"percent": "%", "per cent": "%", "basis points": "bps", "crore": "cr", "crores": "cr", "cr": "cr",
          "lakh": "lakh", "lakhs": "lakh", "lac": "lakh", "lacs": "lakh", "bn": "bn", "billion": "bn",
          "million": "mn", "mn": "mn", "times": "x"}


def _clip(text: str, n: int) -> str:
    """Shorten at a word boundary and mark the cut."""
    text = text.strip()
    if len(text) <= n:
        return text
    cut = text[:n].rsplit(" ", 1)[0].rstrip(",;:-–")
    return cut + "…"


def _numbers(sent: str) -> list[dict]:
    out = []
    spans = []
    # ranges first ("13-15%", "11 to 13 per cent"): one item with the midpoint as its value
    for m in RANGE_RE.finditer(sent):
        lo, hi = float(m.group(1)), float(m.group(2))
        if hi <= lo:
            continue
        unit = m.group(3).lower()
        u = _UNITS.get(unit, unit)
        out.append({"value": (lo + hi) / 2, "low": lo, "high": hi, "unit": u, "text": m.group(0).strip(),
                    "pos": m.start()})
        spans.append((m.start(), m.end()))
    for m in NUMBER_RE.finditer(sent):
        if any(a <= m.start(1) < b for a, b in spans):
            continue
        raw, unit = m.group(1), (m.group(2) or "").lower()
        try:
            val = float(raw.replace(",", ""))
        except ValueError:
            continue
        if not unit:
            # bare numbers: keep only plausible magnitudes, skip years and quarter labels
            if 1990 <= abs(val) <= 2100 or abs(val) < 1:
                continue
        u = _UNITS.get(unit, unit)
        out.append({"value": val, "unit": u, "text": m.group(0).strip(), "pos": m.start()})
    out.sort(key=lambda d: d["pos"])
    return out


def extract_kpis(text: str, max_items: int = 60) -> list[dict]:
    """Sentences mentioning a KPI together with a number, with the closest number attached."""
    out = []
    for s in sentences(text):
        nums = _numbers(s)
        if not nums:
            continue
        for kpi, rx in KPI_RE.items():
            m = rx.search(s)
            if not m:
                continue
            # pick the number nearest to the KPI mention, preferring ones with a unit
            pos = m.start()
            best = min(nums, key=lambda d: (d["unit"] == "", abs(d["pos"] - pos)))
            direction = ("up" if re.search(r"\b(grew|growth|increas\w*|up|higher|expan\w*|improv\w*|rose)\b", s, re.I)
                         else "down" if re.search(r"\b(declin\w*|decreas\w*|down|lower|contract\w*|fell|dropp\w*)\b",
                                                  s, re.I) else "")
            item = {"kpi": kpi, "value": best["value"], "unit": best["unit"], "direction": direction,
                    "sentence": _clip(s, 300)}
            if "low" in best:
                item.update(low=best["low"], high=best["high"])
            out.append(item)
            break
        if len(out) >= max_items:
            break
    return out


def extract_guidance(text: str, max_items: int = 30) -> list[dict]:
    out = []
    for s in sentences(text):
        if not FORWARD_CUES.search(s):
            continue
        nums = [n for n in _numbers(s) if n["unit"]]
        stance = ("raised" if RAISE.search(s) else "lowered" if CUT.search(s) else
                  "maintained" if MAINTAIN.search(s) else "stated")
        kpis = [k for k, rx in KPI_RE.items() if rx.search(s)]
        c = tone_counts(s)
        if not nums and stance == "stated":
            continue
        out.append({"sentence": _clip(s, 320), "stance": stance, "numbers": [n["text"] for n in nums][:4],
                    "kpis": kpis[:3], "hedged": (c["hedging"] + c["uncertainty"]) > 0,
                    "tone": (c["positive"] - c["negative"])})
        if len(out) >= max_items:
            break
    return out


def topic_tone(text: str) -> list[dict]:
    agg = defaultdict(lambda: {"mentions": 0, "pos": 0, "neg": 0, "examples": []})
    for s in sentences(text):
        hit = [k for k, rx in TOPICS_RE.items() if rx.search(s)]
        if not hit:
            continue
        c = tone_counts(s)
        for k in hit:
            a = agg[k]
            a["mentions"] += 1
            a["pos"] += c["positive"]
            a["neg"] += c["negative"]
            if len(a["examples"]) < 2 and (c["positive"] or c["negative"]):
                a["examples"].append(s[:220])
    rows = []
    for k, a in agg.items():
        pn = a["pos"] + a["neg"]
        net = (a["pos"] - a["neg"]) / pn if pn else 0.0
        rows.append({"topic": k, "mentions": a["mentions"], "net_tone": net,
                     "read": "positive" if net > 0.25 else "negative" if net < -0.25 else "mixed/neutral",
                     "examples": a["examples"]})
    return sorted(rows, key=lambda r: -r["mentions"])


def red_flags(text: str) -> list[dict]:
    out = []
    sents = sentences(text)
    for name, rx in RED_FLAGS_RE.items():
        hits = [s for s in sents if rx.search(s)]
        if hits:
            # mentions in a clearly reassuring sentence count for less
            weight = sum(0.5 if tone_counts(s)["positive"] > tone_counts(s)["negative"] else 1.0 for s in hits)
            out.append({"flag": name, "mentions": len(hits), "weight": weight, "examples": [h[:240] for h in hits[:2]]})
    return sorted(out, key=lambda r: -r["weight"])


def qa_dynamics(parsed: dict) -> dict:
    """Pair analyst questions with the management answers that follow; score how evasive each answer is."""
    turns = [t for t in parsed["turns"] if t.get("section") == "qa"]
    pairs, i = [], 0
    while i < len(turns):
        t = turns[i]
        if t["kind"] == "analyst":
            q = t["text"]
            ans = []
            j = i + 1
            while j < len(turns) and turns[j]["kind"] == "management":
                ans.append(turns[j]["text"])
                j += 1
            if ans:
                a = " ".join(ans)
                ev = answer_evasion(q, a)
                pairs.append({"analyst": t["speaker"], "question": _clip(q, 300),
                              "question_words": len(_tokens(q)),
                              "deflection": bool(ev["non_answer_types"]) or bool(DEFLECTION_RE.search(a)),
                              "net_tone": _rates(tone_counts(a))["net_tone"], "answer_excerpt": _clip(a, 300),
                              **ev})
            i = j
        else:
            i += 1
    if not pairs:
        return {"pairs": [], "n_questions": 0, "evasiveness": None, "note": "No analyst/management Q&A turns found."}
    n = len(pairs)
    defl = sum(p["deflection"] for p in pairs) / n
    short = sum(p["answer_words"] < 40 for p in pairs) / n
    hedge = sum(p["hedge_rate"] for p in pairs) / n
    asked = [p for p in pairs if p["asks_number"]]
    evas = sum(p["evasion_score"] for p in pairs) / n
    worst = sorted(pairs, key=lambda p: -p["evasion_score"])[:3]
    firms = Counter(p["analyst"] for p in pairs)
    by_type = Counter(t for p in pairs for t in p["non_answer_types"])
    return {"pairs": pairs, "n_questions": n, "deflection_rate": defl, "short_answer_rate": short,
            "answer_hedge_per_1k": hedge, "evasiveness": evas, "most_evasive": worst, "analysts": len(firms),
            "non_answer_counts": dict(by_type), "off_topic_rate": sum(p["off_topic"] for p in pairs) / n,
            "numbers_requested": len(asked),
            "numbers_withheld_rate": (sum(p["number_withheld"] for p in asked) / len(asked)) if asked else None,
            "method": "Each answer scores 0–1: declines +0.45, defers +0.30, vague +0.20, points back +0.10, "
                      "addresses <20% of the question's key terms +0.20, a number asked for but not given +0.25, "
                      "under 40 words +0.10, heavy hedging +0.10 (capped at 1). Evasiveness is the average."}


# ── Scoring ─────────────────────────────────────────────────────────────────

def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def confidence_score(prep: dict, qa: dict | None, flags: list[dict], guidance: list[dict], words: int) -> dict:
    """0–100 management-confidence score. Each component is shown so the number can be audited.

    The weights are judgement-based (not fitted to returns): tone and conviction push it up; uncertainty,
    red-flag density, guidance cuts and evasive answers pull it down.
    """
    comp = {}
    # centred so that a typical call (net tone ≈ +0.2, conviction ratio ≈ 0.5) scores about 50
    comp["tone"] = 2.0 * (prep["net_tone"] - 0.2)
    comp["conviction"] = 0.5 * math.log(max(prep["conviction_ratio"], 1e-3) / 0.5)
    comp["uncertainty"] = -0.05 * max(prep["uncertainty_per_1k"] - 12, 0)
    flag_density = 1000 * sum(f["weight"] for f in flags) / max(words, 1)
    comp["red_flags"] = -0.9 * (1 - math.exp(-flag_density / 1.5))
    g = Counter(x["stance"] for x in guidance)
    comp["guidance"] = 0.5 * min(g.get("raised", 0), 2) - 0.7 * min(g.get("lowered", 0), 2) + 0.1 * min(g.get("maintained", 0), 2)
    if qa and qa.get("evasiveness") is not None:
        comp["qa_evasiveness"] = -1.5 * (qa["evasiveness"] - 0.2)
        comp["qa_tone_gap"] = -0.8 * max(prep["net_tone"] - qa.get("qa_net_tone", prep["net_tone"]), 0)
    x = sum(comp.values())
    score = 100 * _sigmoid(x)
    band = ("High" if score >= 70 else "Constructive" if score >= 55 else "Neutral" if score >= 45
            else "Cautious" if score >= 30 else "Defensive")
    return {"score": score, "band": band, "components": comp}


def analyze_transcript(text: str, previous_text: str | None = None, company: str | None = None,
                       period: str | None = None) -> dict:
    if not text or len(text.strip()) < 200:
        return {"error": "Transcript too short — paste the full call transcript (at least a few paragraphs)."}
    parsed = parse_transcript(text)
    turns = parsed["turns"]
    mgmt_prep = " ".join(t["text"] for t in turns if t.get("section") == "prepared" and t["kind"] == "management")
    mgmt_qa = " ".join(t["text"] for t in turns if t.get("section") == "qa" and t["kind"] in ("management", "mixed"))
    mgmt_all = (mgmt_prep + " " + mgmt_qa).strip() or text
    if not mgmt_prep.strip():
        mgmt_prep = mgmt_all

    prep_c, qa_c, all_c = tone_counts(mgmt_prep), tone_counts(mgmt_qa), tone_counts(mgmt_all)
    prep, qa_r, overall = _rates(prep_c), _rates(qa_c) if qa_c["words"] else None, _rates(all_c)
    qa = qa_dynamics(parsed) if parsed["structured"] else {"pairs": [], "n_questions": 0, "evasiveness": None,
                                                            "note": "Speaker labels not found; Q&A dynamics skipped."}
    if qa_r:
        qa["qa_net_tone"] = qa_r["net_tone"]
    guidance = extract_guidance(mgmt_all)
    kpis = extract_kpis(mgmt_all)
    flags = red_flags(mgmt_all)
    topics = topic_tone(mgmt_all)
    conf = confidence_score(prep, qa, flags, guidance, all_c["words"])
    nums = len(_numbers(mgmt_all))
    specificity = 1000 * nums / max(all_c["words"], 1)

    out = {
        "company": company, "period": period,
        "structure": {"structured": parsed["structured"], "turns": len(turns),
                      "qa_found": parsed["qa_start_turn"] is not None,
                      "speakers": sorted(parsed["speakers"].values(), key=lambda s: -s["words"])[:25],
                      "management_words": all_c["words"], "prepared_words": prep_c["words"],
                      "qa_words": qa_c["words"]},
        "tone": {"overall": overall, "prepared": prep, "qa": qa_r,
                 "top_positive": all_c["pos_words"].most_common(10),
                 "top_negative": all_c["neg_words"].most_common(10)},
        "readability": {"fog_index": fog_index(mgmt_prep), "numbers_per_1k_words": specificity,
                        "read": ("specific (many numbers)" if specificity > 25 else "moderately specific"
                                 if specificity > 12 else "vague (few numbers)")},
        "confidence": conf,
        "guidance": guidance,
        "guidance_summary": dict(Counter(g["stance"] for g in guidance)),
        "kpis": kpis,
        "topics": topics,
        "red_flags": flags,
        "qa": {k: v for k, v in qa.items() if k != "pairs"} | {"pairs": qa.get("pairs", [])[:25]},
        "method_note": ("Dictionary-based reading (finance word lists with negation handling, Loughran-McDonald "
                        "style). Scores are judgement-weighted, not fitted to returns. Call tone has at most a small, "
                        "slow signal for the company's stock and no demonstrated value for 1–2 day NIFTY moves."),
    }
    if previous_text and len(previous_text.strip()) >= 200:
        prev = analyze_transcript(previous_text)
        if "error" not in prev:
            out["comparison"] = compare_calls(out, prev)
    out["summary"] = _summary_lines(out)
    return out


def compare_calls(cur: dict, prev: dict) -> dict:
    def d(path):
        a, b = cur, prev
        for p in path:
            a, b = (a or {}).get(p), (b or {}).get(p)
        return None if a is None or b is None else a - b

    prev_topics = {t["topic"]: t for t in prev["topics"]}
    shifts = []
    for t in cur["topics"]:
        p = prev_topics.get(t["topic"])
        if p and t["mentions"] >= 2 and p["mentions"] >= 2:
            shifts.append({"topic": t["topic"], "now": t["net_tone"], "before": p["net_tone"],
                           "change": t["net_tone"] - p["net_tone"]})
    shifts.sort(key=lambda r: -abs(r["change"]))
    cur_flags = {f["flag"] for f in cur["red_flags"]}
    prev_flags = {f["flag"] for f in prev["red_flags"]}
    cur_k = {k["kpi"] for k in cur["kpis"]}
    prev_k = {k["kpi"] for k in prev["kpis"]}
    return {
        "confidence_change": d(["confidence", "score"]),
        "net_tone_change": d(["tone", "overall", "net_tone"]),
        "uncertainty_change_per_1k": d(["tone", "overall", "uncertainty_per_1k"]),
        "hedging_change_per_1k": d(["tone", "overall", "hedging_per_1k"]),
        "specificity_change": d(["readability", "numbers_per_1k_words"]),
        "evasiveness_change": d(["qa", "evasiveness"]),
        "topic_shifts": shifts[:8],
        "new_red_flags": sorted(cur_flags - prev_flags),
        "dropped_red_flags": sorted(prev_flags - cur_flags),
        "kpis_no_longer_discussed": sorted(prev_k - cur_k),
        "new_kpis_discussed": sorted(cur_k - prev_k),
        "note": ("A KPI that management stops talking about is worth a question: companies tend to drop "
                 "metrics that have turned unflattering."),
    }


def _summary_lines(a: dict) -> list[str]:
    c, t = a["confidence"], a["tone"]["overall"]
    lines = [f"Management confidence {c['score']:.0f}/100 ({c['band']}); net tone {t['net_tone']:+.2f}, "
             f"uncertainty {t['uncertainty_per_1k']:.1f} and hedging {t['hedging_per_1k']:.1f} per 1,000 words."]
    gs = a["guidance_summary"]
    if gs:
        lines.append("Guidance language: " + ", ".join(f"{k} ×{v}" for k, v in gs.items()) + ".")
    qa = a["qa"]
    if qa.get("evasiveness") is not None:
        extra = ""
        if qa.get("numbers_requested"):
            extra = (f"; analysts asked for a number {qa['numbers_requested']} time(s) and management gave none in "
                     f"{100 * qa['numbers_withheld_rate']:.0f}% of those")
        lines.append(f"Q&A: {qa['n_questions']} questions; {100 * qa['deflection_rate']:.0f}% of answers declined, "
                     f"deferred or stayed vague{extra} (evasiveness {qa['evasiveness']:.2f} on a 0–1 scale).")
    if a["red_flags"]:
        lines.append("Red-flag language: " + ", ".join(f"{f['flag']} ({f['mentions']})" for f in a["red_flags"][:4]) + ".")
    pos = [x["topic"] for x in a["topics"] if x["read"] == "positive"][:3]
    neg = [x["topic"] for x in a["topics"] if x["read"] == "negative"][:3]
    if pos:
        lines.append("Upbeat on: " + ", ".join(pos) + ".")
    if neg:
        lines.append("Cautious on: " + ", ".join(neg) + ".")
    cmp_ = a.get("comparison")
    if cmp_ and cmp_.get("confidence_change") is not None:
        lines.append(f"Versus previous call: confidence {cmp_['confidence_change']:+.0f} points, "
                     f"net tone {cmp_['net_tone_change']:+.2f}.")
        if cmp_["kpis_no_longer_discussed"]:
            lines.append("KPIs no longer discussed: " + ", ".join(cmp_["kpis_no_longer_discussed"]) + ".")
    return lines


def to_markdown(a: dict) -> str:
    if "error" in a:
        return f"**Error:** {a['error']}"
    head = " — ".join(x for x in (a.get("company"), a.get("period")) if x) or "Earnings call"
    md = [f"## {head}", ""] + [f"- {x}" for x in a["summary"]] + [""]
    if a["guidance"]:
        md += ["### Guidance statements", ""]
        md += [f"- **{g['stance']}**{' (hedged)' if g['hedged'] else ''}: {g['sentence']}" for g in a["guidance"][:10]]
        md.append("")
    if a["kpis"]:
        md += ["### KPIs mentioned", "", "| KPI | Value | Direction |", "|---|---|---|"]
        md += [f"| {k['kpi']} | {k['value']:g} {k['unit']} | {k['direction']} |" for k in a["kpis"][:20]]
        md.append("")
    if a["topics"]:
        md += ["### Topic tone", "", "| Topic | Mentions | Net tone | Read |", "|---|---|---|---|"]
        md += [f"| {t['topic']} | {t['mentions']} | {t['net_tone']:+.2f} | {t['read']} |" for t in a["topics"]]
        md.append("")
    qa = a.get("qa") or {}
    worst = [x for x in qa.get("most_evasive", []) if x.get("evasion_score", 0) >= 0.3]
    if worst:
        md += ["### Most evasive answers", ""]
        for x in worst:
            md += [f"- **{x['analyst']}** asked: {x['question']}",
                   f"  - Answer ({x['evasion_score']:.2f}; {', '.join(x['reasons'])}): {x['answer_excerpt']}"]
        md += ["", f"_{qa.get('method', '')}_", ""]
    md += ["", f"_{a['method_note']}_"]
    return "\n".join(md)
