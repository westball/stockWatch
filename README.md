# stockWatch

Streamlit dashboard for monitoring semiconductor-cycle signals (MU + AMAT), including:

- Stock performance (1D, 5D, 1M, 5M, 1Y)
- DRAM pricing proxies and headlines
- AI datacenter buildout indicators
- Semiconductor capex cycle indicators
- Composite scoring engine (momentum, capex acceleration, sentiment)
- Realtime auto-refresh and trigger alerts

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Optional API keys

Set any/all of the following environment variables. The app gracefully falls back to synthetic demo data when keys are missing.

- `ALPHAVANTAGE_API_KEY` (stocks + news)
- `FRED_API_KEY` (macro/capex proxies)
- `FINNHUB_API_KEY` (extra news fallback)

## Notes

This tool is for research and monitoring only, not investment advice.
