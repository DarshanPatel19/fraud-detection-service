"""Synthetic card traffic with point-in-time features.

The data is invented. It exists to exercise the pipeline on a realistic shape:
rare fraud, bursts, travel, new phones and large but legitimate purchases.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.features import DAY, OfflineHistory

START = 1_750_000_000
COUNTRIES = ("US", "CA", "GB", "MX", "FR", "DE", "JP", "BR")


@dataclass(frozen=True)
class Event:
    timestamp: int
    user_id: str
    amount_minor: int
    merchant_id: str
    device_id: str
    ip_country: str
    fraud: str  # empty for legitimate traffic


def simulate(users: int = 3000, days: int = 90, episodes_per_user: float = 0.12, seed: int = 42) -> list[Event]:
    rng = np.random.default_rng(seed)
    events: list[Event] = []
    end = START + days * DAY

    for index in range(users):
        user = f"u_{index}"
        typical = float(rng.lognormal(8.0, 0.5))  # cents, median about $30
        spread = float(rng.uniform(0.3, 0.8))
        favourites = [f"m_{m}" for m in rng.integers(0, 400, size=int(rng.integers(4, 15)))]
        device, phones, home = f"d_{index}_0", 1, "US"
        away_until, away = 0, home

        clock = START + float(rng.uniform(0, 3 * DAY))
        gap = DAY / float(rng.uniform(0.2, 2.5))
        while clock < end:
            if rng.random() < 0.002:  # replaces their phone
                device, phones = f"d_{index}_{phones}", phones + 1
            if rng.random() < 0.004:  # goes abroad for a week
                away_until, away = int(clock) + 7 * DAY, str(rng.choice(COUNTRIES[1:]))
            country = away if clock < away_until else home
            for _ in range(int(rng.integers(3, 8)) if rng.random() < 0.02 else 1):  # shopping trip
                new_shop = rng.random() < (0.5 if country != home else 0.08)
                merchant = f"m_{rng.integers(400, 5000)}" if new_shop else str(rng.choice(favourites))
                scale = float(rng.uniform(4, 12)) if rng.random() < 0.01 else 1.0
                amount = max(100, int(typical * scale * rng.lognormal(0, spread)))
                events.append(Event(int(clock), user, amount, merchant, device, country, ""))
                clock += float(rng.uniform(60, 900))
            clock += float(rng.exponential(gap))

        for _ in range(int(rng.poisson(episodes_per_user))):
            at = int(rng.uniform(START + 5 * DAY, end))
            kind = str(rng.choice(["card_testing", "takeover", "stealth"], p=[0.3, 0.4, 0.3]))
            thief = f"x_{rng.integers(0, 10**9)}"
            abroad = str(rng.choice(COUNTRIES[1:]))
            if kind == "card_testing":
                size, amounts, place = int(rng.integers(6, 16)), (100, 900), abroad if rng.random() < 0.5 else home
            elif kind == "takeover":
                size, amounts, place = int(rng.integers(1, 5)), (3 * typical, 12 * typical), (
                    abroad if rng.random() < 0.6 else home
                )
            else:  # a careful thief: normal-looking amounts at home, sometimes from the victim's own device
                size, amounts, place = int(rng.integers(1, 3)), (typical, 3 * typical), home
                thief = device if rng.random() < 0.4 else thief
            for _ in range(size):
                amount = max(100, int(rng.uniform(*amounts)))
                events.append(Event(at, user, amount, f"m_{rng.integers(400, 5000)}", thief, place, kind))
                at += int(rng.uniform(20, 240))

    return sorted(events, key=lambda event: (event.timestamp, event.user_id))


def add_features(events: list[Event]) -> list[dict[str, Any]]:
    """Replay events in time order so each row only knows the past."""
    history: defaultdict[str, OfflineHistory] = defaultdict(OfflineHistory)
    return [
        history[event.user_id].observe(
            amount=event.amount_minor,
            merchant=event.merchant_id,
            device=event.device_id,
            country=event.ip_country,
            timestamp=event.timestamp,
        )
        for event in events
    ]
