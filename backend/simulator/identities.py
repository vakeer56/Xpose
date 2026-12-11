"""Synthetic account and engagement generation.

* Organic pool: shared by authentic posts AND standalone fakes, so account
  features alone don't reveal the label. It deliberately includes some new,
  low-follower accounts.
* Campaign accounts: fresh, new, low-follower accounts used only for campaign copies.
  Their ranges overlap the organic pool's new-account tail.

All handles are invented from word lists; no real people.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

_ADJ = (
    "quiet", "bright", "lucky", "swift", "amber", "cosmic", "urban", "silent", "golden",
    "rapid", "misty", "noble", "lunar", "pixel", "rustic", "neon", "crisp", "humble",
    "wild", "calm", "daily", "true", "fresh", "solar",
)
_NOUN = (
    "river", "falcon", "maple", "harbor", "comet", "lantern", "meadow", "otter", "summit",
    "canyon", "willow", "beacon", "pebble", "orbit", "cedar", "tide", "sparrow", "ember",
    "voyager", "atlas", "garden", "signal", "wave", "news",
)

NEW_ACCOUNT_DAYS = 30


@dataclass(frozen=True)
class Account:
    handle: str
    followers: int
    account_age_days: int


class AccountFactory:
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self._used: set[str] = set()

    def handle(self) -> str:
        r = self.rng
        for _ in range(1000):
            style = r.random()
            if style < 0.4:
                h = f"{r.choice(_ADJ)}_{r.choice(_NOUN)}{r.randint(1, 999)}"
            elif style < 0.75:
                h = f"{r.choice(_ADJ)}{r.choice(_NOUN).capitalize()}"
            else:
                h = f"{r.choice(_NOUN)}.{r.choice(_ADJ)}{r.randint(10, 99)}"
            h = "@" + h
            if h not in self._used:
                self._used.add(h)
                return h
        raise RuntimeError("handle space exhausted")

    def organic(self) -> Account:
        r = self.rng
        if r.random() < 0.12:  # organic new accounts exist too
            age = r.randint(0, NEW_ACCOUNT_DAYS)
        else:
            age = int(min(5000, max(NEW_ACCOUNT_DAYS + 1, r.lognormvariate(math.log(600), 0.9))))
        followers = int(min(5_000_000, r.lognormvariate(math.log(250), 1.7)))
        if age <= NEW_ACCOUNT_DAYS:
            followers = min(followers, 20 + age * 15)
        return Account(self.handle(), followers, age)

    def campaign(self) -> Account:
        r = self.rng
        return Account(self.handle(), r.randint(0, 60), r.randint(0, 7))

    def organic_pool(self, size: int) -> list[Account]:
        return [self.organic() for _ in range(size)]


def engagement(rng: random.Random, followers: int) -> int:
    """Likes+shares+comments at ingest time; same formula for every post."""
    rate = rng.lognormvariate(math.log(0.03), 1.0)
    return max(0, int(followers * rate + rng.expovariate(1 / 5)))
