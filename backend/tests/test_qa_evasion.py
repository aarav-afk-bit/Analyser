"""Answer-level evasion signals in the earnings-call Q&A."""
from nifty_engine.earnings_call import analyze_transcript, answer_evasion

GOOD_Q = "Could you quantify the EBITDA margin guidance for the second half and the capex plan for next year?"
GOOD_A = ("Sure. We expect EBITDA margin of 18 to 19% in the second half as input costs ease, and capex next year "
          "will be about Rs 1,200 crore, mostly for the new plant in Gujarat, funded from internal accruals. "
          "Margin guidance assumes stable steel prices and no change in the pricing environment.")


def test_direct_numeric_answer_scores_low():
    ev = answer_evasion(GOOD_Q, GOOD_A)
    assert ev["asks_number"] and ev["gave_number"] and not ev["number_withheld"]
    assert ev["evasion_score"] < 0.15 and not ev["non_answer_types"]


def test_deferral_and_withheld_number():
    ev = answer_evasion("What is the order inflow growth you expect for FY28?",
                        "We will get back to you on that offline. The team will connect separately.")
    assert "deferral" in ev["non_answer_types"] and ev["number_withheld"]
    assert ev["evasion_score"] >= 0.6


def test_off_topic_answer_is_flagged():
    q = "How are working capital days in the export business trending given delayed receivables from Europe?"
    a = ("We are very proud of our brand investments this year. Our new advertising campaign with a leading film "
         "star has been received extremely well by consumers in the domestic market, and distribution reach "
         "expanded to more rural outlets across north India, which we believe sets us up nicely.")
    ev = answer_evasion(q, a)
    assert ev["off_topic"] and "addresses few" in " ".join(ev["reasons"])


def test_vague_answer():
    ev = answer_evasion("When do you expect the new capacity to reach full utilisation?",
                        "It is too early to say; it depends on many factors and things are still evolving.")
    assert "vague" in ev["non_answer_types"]


def _call(answer_1: str, answer_2: str) -> str:
    intro = ("Moderator: Ladies and gentlemen, welcome to the Q3 FY27 earnings conference call of Sample Ltd. I now "
             "hand over to Mr. Anil Rao, Managing Director.\n"
             "Anil Rao: Thank you. Revenue grew 14% and EBITDA margin improved to 17.5% on better realisations and "
             "cost control. Demand remained strong across segments and we remain confident about the year ahead.\n"
             "Moderator: We will now begin the question-and-answer session. The first question is from the line of "
             "Kiran Das from Gamma Securities. Please go ahead.\n")
    return (intro + f"Kiran Das: {GOOD_Q}\nAnil Rao: {answer_1}\n"
            "Moderator: The next question is from the line of Meera Pillai from Delta Capital. Please go ahead.\n"
            "Meera Pillai: What is the order inflow growth you expect for FY28, and how much of it is exports?\n"
            f"Anil Rao: {answer_2}\nModerator: That was the last question.\n")


def test_call_level_evasiveness_orders_calls_sensibly():
    direct = analyze_transcript(_call(GOOD_A, "We expect order inflow growth of around 15% in FY28, with exports "
                                              "about 30% of the total, similar to this year."))
    evasive = analyze_transcript(_call("We do not give specific margin guidance. It is too early to say.",
                                       "We will get back to you on that offline."))
    assert direct["qa"]["n_questions"] == evasive["qa"]["n_questions"] == 2
    assert direct["qa"]["evasiveness"] < 0.2 < 0.6 < evasive["qa"]["evasiveness"]
    assert evasive["qa"]["numbers_withheld_rate"] == 1.0 and direct["qa"]["numbers_withheld_rate"] == 0.0
    assert direct["confidence"]["score"] > evasive["confidence"]["score"]
