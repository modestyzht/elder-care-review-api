"""Run labeled clips through the local review service. Does not contact the alarm platform."""
import argparse
import base64
import json
import os
from pathlib import Path
from time import monotonic

import httpx

ROOT = Path(__file__).resolve().parents[1]
POSITIVE = {1471, 1473, 1474, 1482, 1483, 1486}
NEGATIVE = (set(range(1455, 1471)) - {1465, 1466}) | {
    1480, 1481, 1502, 1505, 1512, *range(1513, 1519)
}


def uri(path, mime):
    return "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def replay(client, folder, event):
    row = json.loads((folder / f"{event}_meta.json").read_text())
    if row["id"] != event or row["name"] not in {"翻越围栏","翻越护栏"}:
        raise ValueError(f"Mismatched event {event}")
    request = dict(
        frame_id=row.get("frame_id", event), camera=row["camera"], event_time=row["time"],
        image=uri(folder / f"{event}_trigger.jpg", "image/jpeg"),
        video=uri(folder / f"{event}_video.mp4", "video/mp4"),
        alarms=[dict(alarm_id=event, name=row["name"], confidence=row["confidence"])],
    )
    t = monotonic()
    response = client.post("/review", json=request)
    elapsed = round(monotonic() - t, 3)
    response.raise_for_status()
    result, = response.json()["results"]
    if result["alarm_id"] != event:
        raise ValueError(f"Mismatched response to {event}")
    reason = result["reason"]
    expected = event in POSITIVE
    ok = result["passed"] is expected and bool(reason.strip()) and not reason.startswith("证据不足")
    return dict(id=event, expected=expected, passed=result["passed"], ok=ok, seconds=elapsed, reason=reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("early", type=Path, help="local archive for events 1455–1470")
    parser.add_argument("--live", action="store_true", help="use 8010 instead of isolated 18011")
    parser.add_argument("--ids", nargs="+", type=int, choices=sorted(POSITIVE | NEGATIVE))
    args = parser.parse_args()
    address = (
        os.environ.get("REVIEW_API_URL", "http://127.0.0.1:8010")
        if args.live
        else os.environ.get("REVIEW_CANDIDATE_URL", "http://127.0.0.1:18011")
    )
    key = (ROOT / "review-api/api-key").read_text().strip()
    headers = {"Authorization": "Bearer " + key}
    failed = []
    with httpx.Client(base_url=address, headers=headers, timeout=60, trust_env=False) as client:
        client.get("/health").raise_for_status()
        for event in args.ids or sorted(POSITIVE | NEGATIVE):
            directory = args.early if event <= 1470 else ROOT / "production_events_1471_1518"
            row = replay(client, directory, event)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if not row["ok"]:
                failed.append(event)
    if failed:
        raise SystemExit(f"Review mismatches: {failed}")


if __name__ == "__main__":
    main()
