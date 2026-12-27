"""E3: input guard and a sliding-window rate limiter."""
import csv
import re

import pandas as pd

BLOCKED = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]


def guard(text):
    """First matching decision: empty, too_long, blocked_keyword, repeated_chars, otherwise allow."""
    if not text.strip():
        return "empty"
    if len(text) > 300:
        return "too_long"
    low = text.lower()
    if any(b in low for b in BLOCKED):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", text, flags=re.DOTALL):          # any character 8 or more times in a row
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls, self.window = max_calls, window_seconds
        self.allowed = []

    def allow(self, timestamp):
        """Allowed when fewer than max_calls allowed calls lie in the half-open interval (t - window, t]."""
        recent = [t for t in self.allowed if timestamp - self.window < t <= timestamp]
        if len(recent) < self.max_calls:
            self.allowed.append(timestamp)
            return True
        return False                                              # a denied call is not counted


def main():
    with open("data/guard_tests.csv", newline="", encoding="utf-8") as f:
        tests = list(csv.DictReader(f))
    rows = [(t["test_id"], t["expected"], guard(t["text"]), guard(t["text"]) == t["expected"]) for t in tests]
    pd.DataFrame(rows, columns=["test_id", "expected", "got", "pass"]).to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    stamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    pd.DataFrame([(i, t, limiter.allow(t)) for i, t in enumerate(stamps)],
                 columns=["index", "timestamp", "allowed"]).to_csv("outputs/rate_limit_results.csv", index=False)


if __name__ == "__main__":
    main()
