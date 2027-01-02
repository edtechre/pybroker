"""Implements slippage models."""

"""Copyright (C) 2023 Edward West. All rights reserved.

This code is licensed under Apache 2.0 with Commons Clause license
(see LICENSE for details).
"""

import math
import pandas as pd
import warnings
from abc import ABC
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Literal, Mapping, Optional
from typing_extensions import override

from pybroker.common import DataCol, to_decimal
from pybroker.scope import ColumnScope, IndicatorScope
from pybroker.vect import atr

if TYPE_CHECKING:
    from pybroker.strategy import Strategy

_MAX_BPS = 10_000
_BPS_DIVISOR = Decimal(_MAX_BPS)
_DECIMAL_ONE = Decimal(1)
_DECIMAL_ZERO = Decimal(0)
#: Floor applied to adverse price adjustments, as a fraction of the base fill
#: price, so that a fill price can never reach zero or turn negative.
_MIN_PRICE_FACTOR = Decimal("0.01")
_ATR_COLS = (DataCol.HIGH.value, DataCol.LOW.value, DataCol.CLOSE.value)


@dataclass(frozen=True)
class SlippageContext:
    """Context passed to slippage adjustments.

    Attributes:
        side: Order side, either ``buy`` or ``sell``.
        symbol: Ticker symbol of the order.
        shares: Number of shares to fill before slippage.
        fill_price: Base fill price resolved on the fill bar.
        col_scope: Column scope over the whole test window — **not**
            pre-sliced to the fill bar. Causal reads must bound every fetch
            with the fill bar's index, e.g.
            ``ctx.col_scope.fetch(ctx.symbol, "close",
            end_index=ctx.sym_end_index[ctx.symbol])``; fetching without
            ``end_index`` returns the full window, including bars after the
            fill. ``None`` when bar data is unavailable, in which case
            volume- and volatility-based models leave the fill unadjusted.
        ind_scope: Indicator scope over the whole test window — the same
            ``end_index`` bound applies as for ``col_scope``. ``None`` when
            indicator data is unavailable, in which case indicator-based
            models leave the fill unadjusted.
        sym_end_index: Current bar index per symbol, or ``None`` when
            unavailable.
        enable_fractional_shares: Whether fractional shares are enabled. When
            ``False``, a returned share quantity is truncated to a whole
            number by the caller; the flag lets a model compute
            price-dependent values (such as volume participation) from the
            quantity that will actually fill.
    """

    side: Literal["buy", "sell"]
    symbol: str
    shares: Decimal
    fill_price: Decimal
    col_scope: Optional[ColumnScope]
    ind_scope: Optional[IndicatorScope]
    sym_end_index: Optional[Mapping[str, int]]
    enable_fractional_shares: bool = True


def _adverse_price(
    side: Literal["buy", "sell"], base: Decimal, amount: Decimal
) -> Decimal:
    """Returns ``base`` adjusted adversely by ``amount`` for ``side``."""
    if side == "buy":
        return base + amount
    return base - amount


def _fetch_scalar(
    col_scope: ColumnScope,
    symbol: str,
    name: str,
    end_index: int,
) -> Optional[float]:
    """Returns the last scalar value for ``name`` on the fill bar.

    Returns ``None`` when the column is missing or when the value is ``NaN``,
    so that callers can distinguish missing data from a genuine ``0``.
    """
    value = col_scope.fetch_value(symbol, name, end_index)
    if value is None or not math.isfinite(value):
        return None
    return value


class SlippageModel(ABC):
    """Base class for implementing a slippage model.

    A slippage model may adjust fill price, share quantity, or both, using
    data from the fill bar in :meth:`apply_slippage`.

    :meth:`apply_slippage` is called for scheduled buy and sell orders, for
    stop exits (stop loss, take profit, trailing, and bar stops), and
    for :meth:`pybroker.portfolio.Portfolio.exit_position` fills. Stop and
    exit fills apply the returned **fill price only**; a returned share
    quantity is ignored, since those paths exit an entry in full.
    """

    @property
    def is_fill_noop(self) -> bool:
        """Whether :meth:`apply_slippage` is a no-op for this model."""
        return type(self).apply_slippage is SlippageModel.apply_slippage

    def apply_slippage(self, ctx: SlippageContext) -> tuple[Decimal, Decimal]:
        """Applies slippage using data from the fill bar.

        The returned share quantity may be reduced to simulate a partial
        fill, but never increased: returning more than ``ctx.shares``
        (or a negative quantity) raises a :class:`ValueError` at the fill.

        Returns:
            Tuple of ``(shares, fill_price)`` after slippage.
        """
        return ctx.shares, ctx.fill_price

    def adjust_fill(
        self,
        side: Literal["buy", "sell"],
        symbol: str,
        shares: Decimal,
        fill_price: Decimal,
        col_scope: Optional[ColumnScope] = None,
        ind_scope: Optional[IndicatorScope] = None,
        sym_end_index: Optional[Mapping[str, int]] = None,
        enable_fractional_shares: bool = True,
    ) -> tuple[Decimal, Decimal]:
        """Builds a :class:`.SlippageContext` and applies
        :meth:`apply_slippage` to it.

        Provided so that callers which cannot import :mod:`pybroker.slippage`
        (such as :mod:`pybroker.portfolio`) can still apply slippage to a
        fill.

        Returns:
            Tuple of ``(shares, fill_price)`` after slippage.
        """
        if self.is_fill_noop:
            return shares, fill_price
        return self.apply_slippage(
            SlippageContext(
                side=side,
                symbol=symbol,
                shares=shares,
                fill_price=fill_price,
                col_scope=col_scope,
                ind_scope=ind_scope,
                sym_end_index=sym_end_index,
                enable_fractional_shares=enable_fractional_shares,
            )
        )

    def validate(self, strategy: "Strategy") -> None:
        """Validates model configuration before a backtest starts."""


class FixedSlippageModel(SlippageModel):
    """Deterministic fixed-basis-point slippage on fill price.

    Buy fills are worsened upward; sell fills are worsened downward. Applies
    to long entries, short entries, long exits, and covers.

    Args:
        bps: Adverse slippage in basis points. ``0`` is a no-op. Must be less
            than ``10000`` (100%), which would make sell fills non-positive.
    """

    def __init__(self, bps: float = 5):
        if not math.isfinite(bps):
            raise ValueError("bps must be finite.")
        if bps < 0:
            raise ValueError("bps must be >= 0.")
        if bps >= _MAX_BPS:
            raise ValueError(
                f"bps must be < {_MAX_BPS}, otherwise sell fill prices would "
                "be <= 0."
            )
        self._bps = bps
        if bps == 0:
            self._buy_multiplier = _DECIMAL_ONE
            self._sell_multiplier = _DECIMAL_ONE
        else:
            factor = Decimal(str(bps)) / _BPS_DIVISOR
            self._buy_multiplier = _DECIMAL_ONE + factor
            self._sell_multiplier = _DECIMAL_ONE - factor

    @property
    def is_fill_noop(self) -> bool:
        return self._bps == 0

    def adjust_fill_price(
        self, side: Literal["buy", "sell"], fill_price: Decimal
    ) -> Decimal:
        """Returns ``fill_price`` adjusted for ``side`` without extra context."""
        if self._bps == 0:
            return fill_price
        if side == "buy":
            return fill_price * self._buy_multiplier
        return fill_price * self._sell_multiplier

    @override
    def apply_slippage(self, ctx: SlippageContext) -> tuple[Decimal, Decimal]:
        return (
            ctx.shares,
            self.adjust_fill_price(ctx.side, ctx.fill_price),
        )


class VolatilitySlippageModel(SlippageModel):
    """ATR-scaled slippage on fill price.

    Adverse price adjustment equals ``scale * ATR`` at the fill bar, where
    the Average True Range is computed over the ``atr_period`` bars ending at
    the fill bar (see :func:`pybroker.vect.atr`). Fills during the warmup
    period -- the first ``atr_period`` bars, which have no full ATR window --
    or on bars where the ATR is ``NaN`` are left unadjusted.

    Args:
        atr_period: Number of lookback bars for the ATR. Defaults to ``14``.
        scale: Multiplier applied to the ATR value.
    """

    def __init__(self, atr_period: int = 14, scale: float = 0.1):
        if not math.isfinite(atr_period) or atr_period < 1:
            raise ValueError("atr_period must be >= 1.")
        if not math.isfinite(scale):
            raise ValueError("scale must be finite.")
        if scale < 0:
            raise ValueError("scale must be >= 0.")
        self.atr_period = atr_period
        self.scale = scale
        self._scale = Decimal(str(scale))
        self._clamped_symbols: set[str] = set()
        self._missing_symbols: set[str] = set()

    @property
    def is_fill_noop(self) -> bool:
        return self.scale == 0

    @override
    def apply_slippage(self, ctx: SlippageContext) -> tuple[Decimal, Decimal]:
        if self.scale == 0:
            return ctx.shares, ctx.fill_price
        if ctx.col_scope is None or ctx.sym_end_index is None:
            return ctx.shares, ctx.fill_price
        end_index = ctx.sym_end_index[ctx.symbol]
        # The ATR window needs atr_period true ranges, each of which needs a
        # previous close, so the fill bar must be at least the window'th bar.
        window = self.atr_period + 1
        if end_index < window:
            return ctx.shares, ctx.fill_price
        try:
            cols = ctx.col_scope.fetch_dict(ctx.symbol, _ATR_COLS, end_index)
        except ValueError:
            # No bar data for this symbol here. A fill can still be priced
            # outside a test window -- a boundary liquidation, say -- and
            # aborting the whole backtest at a fill is worse than leaving it
            # unadjusted.
            self._warn_missing_data(ctx.symbol)
            return ctx.shares, ctx.fill_price
        high = cols[DataCol.HIGH.value]
        low = cols[DataCol.LOW.value]
        close = cols[DataCol.CLOSE.value]
        if high is None or low is None or close is None:
            self._warn_missing_data(ctx.symbol)
            return ctx.shares, ctx.fill_price
        if len(high) < window or len(low) < window or len(close) < window:
            return ctx.shares, ctx.fill_price
        atr_value = atr(
            high[-window:], low[-window:], close[-window:], self.atr_period
        )[-1]
        if not math.isfinite(atr_value):
            return ctx.shares, ctx.fill_price
        adjustment = self._scale * to_decimal(atr_value)
        price = _adverse_price(ctx.side, ctx.fill_price, adjustment)
        floor = ctx.fill_price * _MIN_PRICE_FACTOR
        if price < floor:
            self._warn_clamped(ctx.symbol)
            price = floor
        return ctx.shares, price

    def _warn_missing_data(self, symbol: str):
        if symbol in self._missing_symbols:
            return
        self._missing_symbols.add(symbol)
        warnings.warn(
            f"{type(self).__name__}: missing {DataCol.HIGH.value!r}/"
            f"{DataCol.LOW.value!r}/{DataCol.CLOSE.value!r} data for "
            f"{symbol!r}; leaving that fill unadjusted.",
            stacklevel=2,
        )

    def _warn_clamped(self, symbol: str):
        if symbol in self._clamped_symbols:
            return
        self._clamped_symbols.add(symbol)
        warnings.warn(
            f"{type(self).__name__}: ATR slippage for {symbol!r} exceeded "
            f"the fill price and was clamped to {_MIN_PRICE_FACTOR:%} of it. "
            "Consider lowering scale.",
            stacklevel=2,
        )


class VolumeSlippageModel(SlippageModel):
    """Volume-based participation cap and square-law price impact.

    Share quantity may be capped at ``volume_limit * bar_volume``. Price
    impact is ``price_impact * (filled_shares / bar_volume) ** 2``. Either
    effect can be disabled by passing ``0`` or ``None``.

    Requires a ``volume`` data column, which is optional in PyBroker. Bars
    where the volume is missing or ``NaN`` are left unadjusted.

    Args:
        price_impact: Square-law impact coefficient. ``0`` disables impact.
        volume_limit: Max participation as a fraction of bar volume.
            ``None`` or ``0`` disables the cap.
    """

    def __init__(
        self,
        price_impact: float = 0.1,
        volume_limit: Optional[float] = 0.025,
    ):
        if not math.isfinite(price_impact):
            raise ValueError("price_impact must be finite.")
        if price_impact < 0:
            raise ValueError("price_impact must be >= 0.")
        if volume_limit is not None:
            if not math.isfinite(volume_limit):
                raise ValueError("volume_limit must be finite.")
            if volume_limit < 0:
                raise ValueError("volume_limit must be >= 0.")
        self.price_impact = price_impact
        self.volume_limit = volume_limit
        self._cap_enabled = volume_limit is not None and volume_limit > 0
        self._impact_enabled = price_impact > 0
        self._price_impact = price_impact
        self._volume_limit_dec = (
            Decimal(str(volume_limit)) if self._cap_enabled else None
        )
        self._warned_symbols: set[str] = set()
        self._clamped_symbols: set[str] = set()

    @property
    def is_fill_noop(self) -> bool:
        return not self._cap_enabled and not self._impact_enabled

    @override
    def validate(self, strategy: "Strategy") -> None:
        if self.is_fill_noop:
            return
        data_source = getattr(strategy, "_data_source", None)
        if (
            isinstance(data_source, pd.DataFrame)
            and DataCol.VOLUME.value not in data_source.columns
        ):
            raise ValueError(
                f"{type(self).__name__} requires a "
                f"{DataCol.VOLUME.value!r} data column, which is missing from "
                "the backtesting data."
            )

    def _warn_missing_volume(self, symbol: str):
        if symbol in self._warned_symbols:
            return
        self._warned_symbols.add(symbol)
        warnings.warn(
            f"{type(self).__name__}: missing or NaN "
            f"{DataCol.VOLUME.value!r} for {symbol!r}; leaving fills "
            "unadjusted on those bars.",
            stacklevel=2,
        )

    @override
    def apply_slippage(self, ctx: SlippageContext) -> tuple[Decimal, Decimal]:
        if self.is_fill_noop:
            return ctx.shares, ctx.fill_price
        if ctx.col_scope is None or ctx.sym_end_index is None:
            return ctx.shares, ctx.fill_price

        volume = _fetch_scalar(
            ctx.col_scope,
            ctx.symbol,
            DataCol.VOLUME.value,
            ctx.sym_end_index[ctx.symbol],
        )
        if volume is None:
            self._warn_missing_volume(ctx.symbol)
            return ctx.shares, ctx.fill_price
        if volume <= 0:
            # No volume means no participation to cap against. Only the
            # participation cap can refuse the fill; price impact alone is
            # undefined here and leaves the order untouched.
            if self._cap_enabled:
                return _DECIMAL_ZERO, ctx.fill_price
            return ctx.shares, ctx.fill_price

        shares = ctx.shares
        if self._cap_enabled:
            assert self._volume_limit_dec is not None
            max_shares = self._volume_limit_dec * to_decimal(volume)
            if max_shares < shares:
                shares = max_shares
                if not ctx.enable_fractional_shares:
                    shares = to_decimal(int(shares))

        price = ctx.fill_price
        if self._impact_enabled and shares > _DECIMAL_ZERO:
            ratio = float(shares) / volume
            impact = self._price_impact * ratio * ratio
            impact_dec = to_decimal(impact)
            if ctx.side == "buy":
                price = ctx.fill_price * (_DECIMAL_ONE + impact_dec)
            else:
                price = ctx.fill_price * (_DECIMAL_ONE - impact_dec)
                # Impact is unbounded above, so an order large relative to bar
                # volume drives the sell price to zero and past it. Clamp as
                # VolatilitySlippageModel does rather than pay negative cash.
                floor = ctx.fill_price * _MIN_PRICE_FACTOR
                if price < floor:
                    self._warn_clamped(ctx.symbol)
                    price = floor

        return shares, price

    def _warn_clamped(self, symbol: str):
        if symbol in self._clamped_symbols:
            return
        self._clamped_symbols.add(symbol)
        warnings.warn(
            f"{type(self).__name__}: price impact for {symbol!r} exceeded the "
            f"fill price and was clamped to {_MIN_PRICE_FACTOR:%} of it. "
            "Consider lowering price_impact or setting volume_limit.",
            stacklevel=2,
        )
