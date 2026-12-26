r"""Contains extension classes."""

"""Copyright (C) 2023 Edward West. All rights reserved.

This code is licensed under Apache 2.0 with Commons Clause license
(see LICENSE for details).
"""

import math
import os
import re
import warnings
from datetime import date, datetime, timedelta
from typing import Optional

import pandas as pd
import requests

from pybroker.common import DataCol, to_datetime
from pybroker.data import DataSource


_CANONICAL_COLUMNS = (
    DataCol.DATE.value,
    DataCol.SYMBOL.value,
    DataCol.OPEN.value,
    DataCol.HIGH.value,
    DataCol.LOW.value,
    DataCol.CLOSE.value,
    DataCol.VOLUME.value,
)

_AKSHARE_COLUMN_MAP = {
    "日期": DataCol.DATE.value,
    "开盘": DataCol.OPEN.value,
    "收盘": DataCol.CLOSE.value,
    "最高": DataCol.HIGH.value,
    "最低": DataCol.LOW.value,
    "成交量": DataCol.VOLUME.value,
    "date": DataCol.DATE.value,
    "open": DataCol.OPEN.value,
    "close": DataCol.CLOSE.value,
    "high": DataCol.HIGH.value,
    "low": DataCol.LOW.value,
}


def _to_tx_symbol(symbol: str) -> str:
    bare, _, exchange = symbol.partition(".")
    if exchange == "SH" or bare.startswith("6"):
        return f"sh{bare}"
    return f"sz{bare}"


def _fetch_akshare_symbol(
    symbol: str,
    simple_symbol: str,
    start_date_str: str,
    end_date_str: str,
    period: str,
    adjust: str,
) -> pd.DataFrame:
    try:
        import akshare
    except ImportError as exc:
        raise ImportError(
            "AKShare requires akshare. Install with: "
            "python -m pip install 'akshare>=1.17.50'"
        ) from exc

    # akshare 1.20.46 renamed stock_zh_a_hist to stock_zh_a_hist_em (same
    # signature and columns) and dropped the old name, while the supported
    # floor (1.17.50) only has the old one.
    em_hist = getattr(akshare, "stock_zh_a_hist_em", None)
    if em_hist is None:
        em_hist = akshare.stock_zh_a_hist
    try:
        return em_hist(
            symbol=simple_symbol,
            start_date=start_date_str,
            end_date=end_date_str,
            period=period,
            adjust=adjust,
        )
    except (ConnectionError, KeyError, requests.RequestException):
        if period != "daily":
            raise
        return akshare.stock_zh_a_hist_tx(
            symbol=_to_tx_symbol(symbol),
            start_date=start_date_str,
            end_date=end_date_str,
            adjust=adjust,
        )


class AKShare(DataSource):
    r"""Retrieves data from `AKShare <https://akshare.akfamily.xyz/>`_."""

    _tf_to_period = {
        "": "daily",
        "1day": "daily",
        "1week": "weekly",
    }

    def _fetch_data(
        self,
        symbols: frozenset[str],
        start_date: datetime,
        end_date: datetime,
        timeframe: Optional[str],
        adjust: Optional[str],
    ) -> pd.DataFrame:
        """:meta private:"""
        start_date_str = to_datetime(start_date).strftime("%Y%m%d")
        end_date_str = to_datetime(end_date).strftime("%Y%m%d")
        symbols_list = list(symbols)
        symbols_simple = [item.split(".")[0] for item in symbols_list]
        formatted_tf = self._format_timeframe(timeframe)
        if formatted_tf not in AKShare._tf_to_period:
            # Raised rather than silently returning zero bars, matching
            # YQuery: an hourly backtest against a daily-only source is a
            # misconfiguration, not an empty market.
            raise ValueError(
                f"Unsupported timeframe: '{formatted_tf}'.\n"
                f"Supported timeframes: {list(AKShare._tf_to_period.keys())}."
            )
        period = AKShare._tf_to_period[formatted_tf]
        frames = []
        for i in range(len(symbols_list)):
            temp_df = _fetch_akshare_symbol(
                symbol=symbols_list[i],
                simple_symbol=symbols_simple[i],
                start_date_str=start_date_str,
                end_date_str=end_date_str,
                period=period,
                adjust=adjust if adjust is not None else "",
            )
            if temp_df.columns.empty:
                continue
            # Renamed per frame, not on the concatenated union: the EM
            # endpoint returns Chinese column names while the TX fallback
            # returns English ones, and renaming the union maps 日期 and
            # ``date`` onto one label -- duplicate columns that raise
            # "cannot assemble with duplicate keys" whenever the two schemas
            # mix across symbols in a single query. Renaming each frame also
            # keeps a legitimately empty response in the canonical schema
            # instead of leaking un-renamed columns to the caller.
            rename_map = _AKSHARE_COLUMN_MAP
            if DataCol.VOLUME.value not in temp_df.columns:
                # stock_zh_a_hist_tx pre-1.18.74 reported volume under
                # "amount". Since then it returns its own "volume" column and
                # "amount" is a distinct RMB turnover figure, so only remap
                # the legacy alias when a real volume column isn't already
                # present.
                rename_map = dict(_AKSHARE_COLUMN_MAP)
                rename_map["amount"] = DataCol.VOLUME.value
            temp_df = temp_df.rename(columns=rename_map)
            temp_df[DataCol.SYMBOL.value] = symbols_list[i]
            frames.append(temp_df)
        if not frames:
            return pd.DataFrame(columns=_CANONICAL_COLUMNS)
        result = pd.concat(frames, ignore_index=True)
        result[DataCol.DATE.value] = pd.to_datetime(result[DataCol.DATE.value])
        return result[list(_CANONICAL_COLUMNS)]


class SoSoValue(DataSource):
    """Fetches finalized daily US stock and ETF bars from
    `SoSoValue Develop <https://sosovalue.com/developer>`_.

    Set the ``SOSO_API_KEY`` environment variable before querying. Supply
    tickers such as ``AAPL`` or ``SPY.US`` and inclusive US session dates.
    Prices are unadjusted by default. Use ``adjust="split"`` to back-adjust
    for share changes while retaining cash dividend gaps.
    """

    def _fetch_data(
        self,
        symbols: frozenset[str],
        start_date: datetime,
        end_date: datetime,
        timeframe: Optional[str],
        adjust: Optional[str],
    ) -> pd.DataFrame:
        """:meta private:"""
        if timeframe not in ("", "1day"):
            raise ValueError("SoSoValue supports daily bars only.")
        if adjust not in (None, "split"):
            raise ValueError("SoSoValue adjust must be None or 'split'.")
        key = os.environ.get("SOSO_API_KEY", "").strip()
        if not key or not key.isascii() or not key.isprintable():
            raise ValueError("Set SOSO_API_KEY to query SoSoValue.")
        rows = []
        for symbol in sorted(symbols):
            ticker = symbol.upper().removesuffix(".US")
            if not re.fullmatch(r"[A-Z][A-Z0-9]*(?:[.-][A-Z])?", ticker):
                raise ValueError("Expected a US ticker like AAPL or AAPL.US.")
            ref = f"{ticker}.US"
            start, end = start_date.date(), end_date.date()
            seen = set()
            while start <= end:
                page = self._page(ref, start, end, adjust, key)
                try:
                    bars = page["data"]["candles"]
                    if not isinstance(bars, list):
                        raise ValueError
                    for bar in bars:
                        if bar.get("provisional"):
                            continue
                        # bar_start_at is a UTC anchor, not the session label.
                        day = date.fromisoformat(bar["trade_date"])
                        if not start <= day <= end or day in seen:
                            raise ValueError
                        seen.add(day)
                        fields = [bar[k] for k in _CANONICAL_COLUMNS[2:]]
                        if any(isinstance(v, bool) for v in fields):
                            raise ValueError
                        values = list(map(float, fields))
                        open_, high, low, close, volume = values
                        if (
                            not all(map(math.isfinite, values))
                            or not 0 < low <= open_ <= high
                            or not low <= close <= high
                            or volume < 0
                        ):
                            raise ValueError
                        rows.append((day, symbol, *values))
                    # Ascending daily cursors are inclusive 'from' dates.
                    pagination = page.get("pagination") or {}
                    cursor = pagination.get("next_cursor")
                    if not cursor:
                        if pagination.get("has_more"):
                            raise ValueError
                        break
                    next_start = date.fromisoformat(cursor)
                    if next_start <= start:
                        raise ValueError
                    start = next_start
                except (
                    AttributeError,
                    KeyError,
                    TypeError,
                    ValueError,
                    OverflowError,
                ):
                    raise ValueError(
                        f"Invalid SoSoValue candles or cursor for {ref}."
                    ) from None
        df = pd.DataFrame(rows, columns=_CANONICAL_COLUMNS)
        df[DataCol.DATE.value] = pd.to_datetime(df[DataCol.DATE.value])
        return df

    @staticmethod
    def _page(
        ref: str, start: date, end: date, adjust: Optional[str], key: str
    ) -> dict:
        params = {
            "interval": "1d",
            "from": start.isoformat(),
            "to": end.isoformat(),
            "order": "asc",
            "limit": "2000",
        }
        if adjust == "split":
            params.update(adjust="back", adjust_scope="split")
        try:
            response = requests.get(
                f"https://openapi.sosovalue.com/openapi/v3/instruments/{ref}/candles",
                params=params,
                headers={"x-soso-api-key": key},
                timeout=15,
                allow_redirects=False,
            )
            if response.status_code != 200:
                raise RuntimeError(
                    f"SoSoValue HTTP {response.status_code} for {ref}."
                )
            page = response.json()
        except (requests.RequestException, ValueError):
            raise RuntimeError(
                f"Failed to fetch SoSoValue bars for {ref}."
            ) from None
        if not isinstance(page, dict) or str(page.get("code")) != "0":
            raise RuntimeError(f"SoSoValue API error for {ref}.")
        if page.get("warnings"):
            warnings.warn(
                f"SoSoValue reported warnings for {ref}. Check coverage and adjustments.",
                stacklevel=3,
            )
        return page


class YQuery(DataSource):
    r"""Retrieves data from Yahoo Finance using
    `Yahooquery <https://github.com/dpguthrie/yahooquery>`_\ ."""

    _tf_to_period = {
        "": "1d",
        "1hour": "1h",
        "1day": "1d",
        "5day": "5d",
        "1week": "1wk",
    }

    def __init__(self, proxies: Optional[dict] = None):
        super().__init__()
        self.proxies = proxies

    def _fetch_data(
        self,
        symbols: frozenset[str],
        start_date: datetime,
        end_date: datetime,
        timeframe: Optional[str],
        adjust: Optional[bool],
    ) -> pd.DataFrame:
        """:meta private:"""
        try:
            from yahooquery import Ticker
        except ImportError as exc:
            raise ImportError(
                "YQuery requires yahooquery in the same Python environment as "
                "your notebook kernel. Install with: "
                "python -m pip install 'yahooquery>=2.3.7'"
            ) from exc

        show_yf_progress_bar = (
            not self._logger._disabled
            and not self._logger._progress_bar_disabled
        )
        ticker = Ticker(
            symbols,
            asynchronous=True,
            progress=show_yf_progress_bar,
            proxies=self.proxies,
        )
        timeframe = self._format_timeframe(timeframe)
        if timeframe not in self._tf_to_period:
            raise ValueError(
                f"Unsupported timeframe: '{timeframe}'.\n"
                f"Supported timeframes: {list(self._tf_to_period.keys())}."
            )
        df = ticker.history(
            start=start_date,
            # yahooquery treats end as exclusive.
            end=end_date + timedelta(days=1),
            interval=self._tf_to_period[timeframe],
            adj_ohlc=adjust,
        )
        if not isinstance(df, pd.DataFrame):
            # yahooquery returns a dict of per-symbol error strings when
            # every request fails; reaching for .columns on it raised a bare
            # AttributeError naming nothing.
            raise ValueError(f"yahooquery returned no data: {df!r}")
        if df.columns.empty or df.empty:
            # Returned in the canonical schema: an empty frame that keeps
            # symbol and date as MultiIndex levels fails the required-column
            # check downstream.
            return pd.DataFrame(columns=_CANONICAL_COLUMNS)
        df = df.reset_index()
        dates = df[DataCol.DATE.value]
        try:
            df[DataCol.DATE.value] = pd.to_datetime(dates)
        except ValueError:
            # Intraday bars come back in each exchange's own timezone, so
            # symbols from different exchanges leave mixed offsets in one
            # column that only convert as UTC.
            df[DataCol.DATE.value] = pd.to_datetime(dates, utc=True)
        df = df[
            [
                DataCol.SYMBOL.value,
                DataCol.DATE.value,
                DataCol.OPEN.value,
                DataCol.HIGH.value,
                DataCol.LOW.value,
                DataCol.CLOSE.value,
                DataCol.VOLUME.value,
            ]
        ]
        return df
