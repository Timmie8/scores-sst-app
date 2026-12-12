SST ELITE STOCKSCORES
Standalone SST StockScores web application, based on the existing SST V3 concept.
Features
Server-side Yahoo Finance data through `yfinance` (no mandatory API key)
Interactive candlestick chart using TradingView Lightweight Charts
Technical, swing/momentum and optional fundamental scores (0-100)
Broad US equity scanner (S&P 500 constituents when the list is reachable, plus an embedded fallback universe)
Watchlist, scan table, heatmap and CSV export
Server-side caching and error handling
Run locally
Python 3.10+ recommended.
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000
Deploy to Render
Upload this folder to a new GitHub repository.
In Render choose New + > Blueprint and connect the repository.
Render reads `render.yaml` and deploys the Flask app.
Open the generated `https://...onrender.com` address.
Data limitations
Yahoo Finance/yfinance is an unofficial access method, not a guaranteed real-time market-data API. Availability, delays, throttling and terms can change. A scan of 80-120 symbols may take time; the backend caches successful results for five minutes. The default universe uses the S&P 500 constituent list when Wikipedia is reachable, plus an embedded fallback list. This is not every US-listed security. Use custom ticker input to scan other symbols.
Bulk scanning intentionally uses technical price/volume data only to avoid hundreds of slow fundamentals lookups. The individual stock view attempts to retrieve optional company fundamentals. Missing fundamental fields are marked N/A and are not treated as zero.
Scores are transparent heuristic indicators, not machine-learning predictions or probabilities of profit. Validate with backtesting and pa
