# Data

`raw/latest/` holds the saved source snapshots and `raw/latest/manifest.json` their URLs, retrieval times and
SHA-256 hashes. The notebook checks every hash before using a file, so it never downloads anything.

- `oecd_country_cpi_1999.csv`, `oecd_country_cpi_2018.csv`: OECD national all-items CPI, unadjusted
  (US/China: COICOP 1999 flow; Japan/Canada: COICOP 2018 flow).
- `brent_direct.csv`: monthly Brent crude, nominal USD/barrel (EIA via FRED, MCOILBRENTEU).
- `igrea.csv`: Dallas Fed index of global real economic activity (IGREA, via FRED).
- `daily_brent.csv`: daily Brent, kept with the snapshots; not used by the notebook.

`processed/multicountry_monthly.csv` is written by the notebook (Section 2): US, China, Japan and Canada,
January 2000–October 2026, 322 months per country (1,288 rows).

| Column | Meaning |
|---|---|
| date | Outcome month (not the release date) |
| oil_usd | Monthly Brent, USD/barrel, shared by all countries |
| global_activity | IGREA index, shared by all countries |
| T | Treatment: 100 × (oil_(t−1) / oil_(t−2) − 1) / 10 |
| C | Confound: global_activity_(t−2) / 100 |
| cpi | National all-items CPI index, unadjusted |
| monthly | Outcome Y: 100 × (cpi_t / cpi_(t−1) − 1), not annualized |
| month | Calendar month 1–12 (the model uses month − 1 as an index) |
| iso3, country | Country code and name |

US CPI for October 2025 was not published (federal shutdown), so US monthly inflation for October and
November 2025 is missing. It is not imputed; the model treats both values as unknown parameters.

To fetch newer releases deliberately, run `python scripts/download_latest.py`, then review the notebook's fixed
October 2026 endpoint before rebuilding. Sources are revised snapshots, not real-time vintages.
