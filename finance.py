"""Financial budget estimation and enforcement (TS-07).

Monetary (or resource) budgets are reserved atomically before each model
invocation and reconciled against actual provider-reported usage afterwards, so
concurrent requests cannot overspend a shared budget. Pricing is versioned per
provider/model and configured through environment variables.

Prices are expressed in an abstract currency unit per million tokens. A locally
hosted model can be priced in the same abstract unit to model compute cost
(TS-07 requirement 11); a price of zero disables financial enforcement for that
dimension. All state is kept in memory, matching the repository's no-database
philosophy (as in TS-06).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_MTOK = 1_000_000.0


class BudgetExceeded(RuntimeError):
    """Raised when a reservation cannot fit within the remaining budget.

    Deliberately not a subclass of :class:`ai_client.AIError` so that a budget
    rejection is never mistaken for an API failure (and is not swallowed by the
    context-sufficiency check's ``AIError`` fallback).
    """


@dataclass(frozen=True)
class Pricing:
    """Versioned price configuration for a single provider/model.

    ``cached_input_per_mtok`` falls back to ``input_per_mtok`` when unset, so
    cached tokens are never under-charged.
    """

    model: str = ""
    provider: str = "default"
    version: str = "1"
    input_per_mtok: float = 0.0
    output_per_mtok: float = 0.0
    cached_input_per_mtok: float = 0.0

    @property
    def cached_input_price(self) -> float:
        if self.cached_input_per_mtok > 0:
            return self.cached_input_per_mtok
        return self.input_per_mtok

    def cost(
        self,
        *,
        input_tokens: int,
        output_tokens: int = 0,
        cached_input_tokens: int = 0,
    ) -> float:
        """Estimate the cost of a generation from (possibly upper-bound) token counts.

        Cached input tokens are a subset of the input tokens and are billed at
        the (usually lower) cached rate.
        """
        cached = max(0, min(cached_input_tokens, input_tokens))
        billed_input = max(0, input_tokens - cached)
        return (
            billed_input * self.input_per_mtok
            + cached * self.cached_input_price
            + output_tokens * self.output_per_mtok
        ) / _MTOK


@dataclass(frozen=True)
class BudgetStatus:
    """Snapshot of one scope's budget, for the owner-only status command."""

    limit: float
    spent: float
    reserved: float
    available: float
    unlimited: bool = False


@dataclass
class _KeyLedger:
    reserved: float = 0.0
    spent: float = 0.0


class ScopeBudget:
    """A fixed allowance applied per key (one per user/chat, or global key ``0``).

    A limit <= 0 means unlimited (enforcement disabled for that scope).
    """

    def __init__(self, limit: float) -> None:
        self.limit = limit
        self._keys: dict[int, _KeyLedger] = {}

    @property
    def enabled(self) -> bool:
        return self.limit > 0

    def _ledger(self, key: int) -> _KeyLedger:
        return self._keys.setdefault(key, _KeyLedger())

    def available(self, key: int) -> float:
        if not self.enabled:
            return float("inf")
        ledger = self._ledger(key)
        return self.limit - ledger.spent - ledger.reserved

    def can_reserve(self, key: int, cost: float) -> bool:
        if not self.enabled:
            return True
        return self.available(key) >= cost

    def reserve(self, key: int, cost: float) -> None:
        if self.enabled and cost > 0:
            self._ledger(key).reserved += cost

    def reconcile(self, key: int, reserved_cost: float, actual_cost: float) -> None:
        if not self.enabled:
            return
        ledger = self._ledger(key)
        ledger.reserved = max(0.0, ledger.reserved - reserved_cost)
        ledger.spent += actual_cost

    def release(self, key: int, reserved_cost: float) -> None:
        if not self.enabled:
            return
        ledger = self._ledger(key)
        ledger.reserved = max(0.0, ledger.reserved - reserved_cost)

    def reset(self) -> None:
        self._keys.clear()

    def status(self, key: int) -> BudgetStatus:
        ledger = self._keys.get(key)
        spent = ledger.spent if ledger else 0.0
        reserved = ledger.reserved if ledger else 0.0
        return BudgetStatus(
            limit=self.limit,
            spent=spent,
            reserved=reserved,
            available=self.available(key),
            unlimited=not self.enabled,
        )


class FinancialBudget:
    """Atomic budget ledger across user, chat, and global scopes.

    Reservation is synchronous and check-then-commit (no ``await`` between the
    check and the commit), so it is atomic in the event loop — the same pattern
    as :mod:`rate_limit`.
    """

    def __init__(
        self,
        pricing: Pricing,
        *,
        user_limit: float = 0.0,
        chat_limit: float = 0.0,
        global_limit: float = 0.0,
    ) -> None:
        self.pricing = pricing
        self._user = ScopeBudget(user_limit)
        self._chat = ScopeBudget(chat_limit)
        self._global = ScopeBudget(global_limit)

    def reserve(self, user_id: int | None, chat_id: int | None, cost: float) -> bool:
        """Reserve *cost* across every applicable scope, or return ``False``.

        All scopes are checked before any is mutated, so a request that fails
        one scope leaves the others untouched.
        """
        if cost <= 0:
            return True
        if user_id is not None and not self._user.can_reserve(user_id, cost):
            return False
        if chat_id is not None and not self._chat.can_reserve(chat_id, cost):
            return False
        if not self._global.can_reserve(0, cost):
            return False

        if user_id is not None:
            self._user.reserve(user_id, cost)
        if chat_id is not None:
            self._chat.reserve(chat_id, cost)
        self._global.reserve(0, cost)
        return True

    def reconcile(
        self,
        user_id: int | None,
        chat_id: int | None,
        reserved_cost: float,
        actual_cost: float,
    ) -> None:
        """Release the reservation and record the actual cost."""
        if user_id is not None:
            self._user.reconcile(user_id, reserved_cost, actual_cost)
        if chat_id is not None:
            self._chat.reconcile(chat_id, reserved_cost, actual_cost)
        self._global.reconcile(0, reserved_cost, actual_cost)

    def release(
        self, user_id: int | None, chat_id: int | None, reserved_cost: float
    ) -> None:
        """Release an unused reservation (e.g. after an error)."""
        if user_id is not None:
            self._user.release(user_id, reserved_cost)
        if chat_id is not None:
            self._chat.release(chat_id, reserved_cost)
        self._global.release(0, reserved_cost)

    def reset(self) -> None:
        """Clear all spent/reserved state (owner override)."""
        self._user.reset()
        self._chat.reset()
        self._global.reset()

    def global_status(self) -> BudgetStatus:
        return self._global.status(0)

    def user_status(self, user_id: int) -> BudgetStatus:
        return self._user.status(user_id)

    def chat_status(self, chat_id: int) -> BudgetStatus:
        return self._chat.status(chat_id)
