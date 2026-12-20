"""Fetch every ticket from the paginated, rate-limited service and write outputs/ingest_report.json."""
import json
import os
import time

import requests

from mock_api import MockTicketAPI


class HTTPFailure(RuntimeError):
    def __init__(self, status_code):
        super().__init__("HTTP %d: request failed and is not retried" % status_code)
        self.status_code = status_code


def _fetch(api, per_page, sleep, headers):
    rows = []
    stats = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0, "timeouts": 0,
             "simulated_wait_seconds": 0, "waits": []}

    def wait(seconds):
        sleep(seconds)
        stats["waits"].append(seconds)
        stats["simulated_wait_seconds"] += seconds

    page = 1
    while True:
        failures = 0
        while True:
            stats["api_calls"] += 1
            try:
                resp = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                failures += 1
                if failures >= 5:
                    raise RuntimeError("page %d failed 5 times in a row (timeout)" % page)
                wait(2 ** (failures - 1))
                continue
            if resp.status_code == 429:
                stats["rate_limited_429"] += 1
                failures += 1
                if failures >= 5:
                    raise RuntimeError("page %d failed 5 times in a row (429)" % page)
                retry_after = resp.headers.get("Retry-After")
                wait(float(retry_after) if retry_after is not None else 2 ** (failures - 1))
                continue
            if resp.status_code in (400, 401):
                raise HTTPFailure(resp.status_code)
            break
        data = resp.json()
        if not data:
            break
        stats["pages_with_data"] += 1
        rows.extend(data)
        page += 1
    return rows, stats


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Return (rows, stats). The token comes from CARE_API_TOKEN (default: the public demo key)."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    return _fetch(api, per_page, sleep, {"Authorization": "Bearer " + token})


def dedupe(rows):
    seen, out = set(), []
    for r in rows:
        if r["ticket_id"] not in seen:
            seen.add(r["ticket_id"])
            out.append(r)
    return out


def probe_auth_failure():
    """Call a fresh service without the header; return (status seen, whether the code retried)."""
    api = MockTicketAPI()
    try:
        _fetch(api, 50, lambda s: None, {})
    except HTTPFailure as e:
        return e.status_code, api.calls > 1
    return None, api.calls > 1


def ingest():
    """Fetch, dedupe, write the report; return the unique ticket rows."""
    rows, stats = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    unique = dedupe(rows)
    status, retried = probe_auth_failure()
    report = {"raw_rows_fetched": len(rows), "unique_tickets": len(unique),
              "duplicates_removed": len(rows) - len(unique), "api_calls": stats["api_calls"],
              "pages_with_data": stats["pages_with_data"], "rate_limited_429": stats["rate_limited_429"],
              "timeouts": stats["timeouts"], "simulated_wait_seconds": int(stats["simulated_wait_seconds"]),
              "auth_failure_status": status, "auth_failure_retried": retried}
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ingest_report.json", "w") as f:
        json.dump(report, f, indent=2)
    return unique


if __name__ == "__main__":
    ingest()
    print(open("outputs/ingest_report.json").read())
