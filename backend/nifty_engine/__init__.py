"""NIFTY 50 analysis engine: forecasting, options desk, fundamentals, earnings calls and management watch.

Entry points
    run_nifty_analysis   full analyst note for the next two sessions (see analyst.py)
    analyze_transcript   earnings-call transcript analyser (earnings_call.py)
    score_company        Management Watch scoring (management.py)
"""

from .analyst import run_nifty_analysis
from .earnings_call import analyze_transcript
from .management import score_company, template as management_template, watchlist as management_watchlist

__all__ = ["run_nifty_analysis", "analyze_transcript", "score_company", "management_template",
           "management_watchlist"]
