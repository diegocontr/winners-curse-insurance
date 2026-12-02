"""Price competition between pure premium models.

`Arena` reads the predictions of several models from a results catalog and makes them compete for the policies of
one partition: pairwise matches (`play`, `play_all`), simultaneous markets (`play_market`) and the quality of each
model (`quality`). `MatchResults` and `MarketResults` hold the outcomes.
"""

from pricearena.arena import Arena
from pricearena.results import MarketResults, MatchResults

__all__ = ["Arena", "MarketResults", "MatchResults"]
