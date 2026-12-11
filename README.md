# Merit order

Drivers and forecasts of German-Luxembourg (DE-LU) day-ahead power prices, at 15-minute resolution.

The project covers three things:

- **Drivers:** how load, wind and solar, fuel and carbon prices, and cross-border trade shape the price.
- **Forecasts:** naive, linear and machine-learning models, compared in a walk-forward backtest.
- **Decision value:** each forecast schedules a battery, which is then settled at realised prices and compared with perfect foresight.

Forecasts only use information available before the auction closes at 12:00 local time on the day before delivery.

## Status

Work in progress. The time grid and the ENTSO-E download with its local cache are in place. The driver analysis, models and backtest are not built yet, so there are no results.

## Setup

Requires Python 3.14+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
make test
```

Downloading data needs a free [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/) API token:

```bash
export ENTSOE_API_KEY=<your token>
```

## Layout

| Path | Content |
|---|---|
| `src/merit_order/timegrid.py` | Delivery days, quarter-hours and gate closure, including clock changes |
| `src/merit_order/data/` | ENTSO-E download and monthly parquet cache |
| `tests/` | Tests |
| `docs/decisions.md` | Design decisions and their reasons |
