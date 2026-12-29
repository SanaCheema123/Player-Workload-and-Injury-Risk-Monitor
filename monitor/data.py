"""Daily logs in one simple table, from three sources.

demo       a simulated tennis club (see simulate.py), always available offline
soccermon  real subjective reports of two elite women's football teams (SoccerMon, CC BY 4.0)
club       your own club, imported from a CSV file or logged day by day in the dashboard

Every source is stored as data/<source>/daily.csv with the columns in COLUMNS.
"""
import csv
import io
import json
import math
import re
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

from . import paths

COLUMNS = ["player", "date", "minutes", "rpe", "daily_load", "serves", "resting_hr", "sleep_hours",
           "fatigue", "soreness", "sleep_quality", "stress", "mood", "readiness", "injury"]
NUMERIC = COLUMNS[2:]
SOURCES = ("demo", "soccermon", "club")
SOCCERMON_URL = "https://zenodo.org/records/10033832/files/subjective.zip?download=1"


class DataError(Exception):
    pass


def table_path(source):
    return paths.DATA / source / "daily.csv"


def _num(value):
    if value is None:
        return math.nan
    text = str(value).strip().replace(",", ".")
    if text == "" or text.lower() in ("nan", "na", "none", "null", "-"):
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def parse_date(text):
    text = str(text).strip()[:10]
    for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise DataError(f"cannot read the date '{text}'. Use YYYY-MM-DD")


def clean_row(raw):
    """One row in the standard layout. Missing daily load is computed from minutes x RPE."""
    player = str(raw.get("player", "")).strip()
    if not player:
        raise DataError("a row has no player name")
    row = {"player": player[:60], "date": parse_date(raw.get("date", "")).isoformat()}
    for key in NUMERIC:
        row[key] = _num(raw.get(key))
    if math.isnan(row["daily_load"]) and not (math.isnan(row["minutes"]) or math.isnan(row["rpe"])):
        row["daily_load"] = row["minutes"] * row["rpe"]
    if row["sleep_hours"] > 24:                        # some apps report minutes
        row["sleep_hours"] /= 60
    for key in ("fatigue", "soreness", "sleep_quality", "stress", "mood"):
        if not math.isnan(row[key]) and not 1 <= row[key] <= 5:
            raise DataError(f"{key} must be 1 to 5 (higher is better), got {row[key]} for {player}")
    if not math.isnan(row["rpe"]) and not 0 <= row["rpe"] <= 10:
        raise DataError(f"rpe must be 0 to 10, got {row['rpe']} for {player}")
    row["injury"] = 1.0 if row["injury"] == row["injury"] and row["injury"] > 0 else 0.0
    return row


def write_table(source, rows):
    final = table_path(source)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_suffix(".tmp")
    rows = sorted(rows, key=lambda r: (r["player"], r["date"]))
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("" if isinstance(r[k], float) and math.isnan(r[k]) else
                                 (round(r[k], 3) if isinstance(r[k], float) else r[k])) for k in COLUMNS})
    paths.replace(tmp, final)
    return final


def read_table(source):
    path = table_path(source)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [clean_row(r) for r in csv.DictReader(f)]


def read_csv_text(text):
    """Rows from a CSV someone exported from a watch, phone or spreadsheet."""
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    if not reader.fieldnames:
        raise DataError("the file is empty")
    names = {h: re.sub(r"[^a-z_]", "", h.strip().lower().replace(" ", "_")) for h in reader.fieldnames}
    alias = {"name": "player", "athlete": "player", "day": "date", "duration": "minutes", "mins": "minutes",
             "srpe": "daily_load", "load": "daily_load", "rhr": "resting_hr", "restinghr": "resting_hr",
             "sleep": "sleep_hours", "sleepquality": "sleep_quality", "injured": "injury"}
    names = {h: alias.get(n, n) for h, n in names.items()}
    if "player" not in names.values() or "date" not in names.values():
        raise DataError("the CSV needs at least a player column and a date column")
    rows = []
    for i, raw in enumerate(reader, start=2):
        try:
            rows.append(clean_row({names[k]: v for k, v in raw.items() if k in names}))
        except DataError as error:
            raise DataError(f"line {i}: {error}") from None
    if not rows:
        raise DataError("the file has a header but no rows")
    return rows


def merge(old, new):
    """New rows replace old rows for the same player and day."""
    keyed = {(r["player"], r["date"]): r for r in old}
    keyed.update({(r["player"], r["date"]): r for r in new})
    return list(keyed.values())


# ---------------------------------------------------------------- demo club

def make_demo(players=40, days=560, seed=7, force=False):
    if table_path("demo").exists() and not force:
        return table_path("demo")
    from .simulate import club
    return write_table("demo", [clean_row(r) for r in club(players, days, seed)])


# ---------------------------------------------------------------- SoccerMon

def download_soccermon(log=print):
    """Downloads the 0.7 MB subjective part of SoccerMon once (the 99 GB GPS part is not needed)."""
    import requests
    target = paths.RAW / "soccermon_subjective.zip"
    if target.exists() and zipfile.is_zipfile(target):
        log("SoccerMon file already downloaded")
        return target
    paths.RAW.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    for attempt in range(1, 4):
        try:
            with requests.get(SOCCERMON_URL, stream=True, timeout=60) as response:
                response.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in response.iter_content(1 << 16):
                        f.write(chunk)
            if zipfile.is_zipfile(tmp):
                paths.replace(tmp, target)
                return target
            raise DataError("the download is not a zip file")
        except Exception as error:                                     # network trouble, retry
            log(f"download attempt {attempt} failed: {error}")
    raise DataError("could not download SoccerMon from zenodo.org. Check the internet connection, "
                    "or download subjective.zip from https://zenodo.org/records/10033832 by hand "
                    f"and save it as {target}")


def _wide_csv(zf, member):
    """A file with a Date column and one column per player."""
    text = zf.read(member).decode("utf-8-sig", errors="replace")
    reader = csv.reader(io.StringIO(text))
    header = next(reader, None)
    if not header:
        return {}
    out = {}
    for line in reader:
        if not line or not line[0].strip():
            continue
        try:
            day = parse_date(line[0]).isoformat()
        except DataError:
            continue
        for name, value in zip(header[1:], line[1:]):
            out.setdefault(name.strip(), {})[day] = _num(value)
    return out


def import_soccermon(zip_path):
    """Turns the feature files (daily_load.csv, fatigue.csv, ... one column per player) into daily rows."""
    wanted = {"daily_load": "daily_load", "fatigue": "fatigue", "mood": "mood", "readiness": "readiness",
              "sleep_duration": "sleep_hours", "sleep_quality": "sleep_quality", "soreness": "soreness",
              "stress": "stress"}
    with zipfile.ZipFile(zip_path) as zf:
        members = {Path(m).stem.lower(): m for m in zf.namelist()
                   if m.lower().endswith(".csv") and "per_player" not in m.lower()}
        found = {ours: _wide_csv(zf, members[theirs]) for theirs, ours in wanted.items() if theirs in members}
        if "daily_load" not in found or "fatigue" not in found:
            raise DataError("SoccerMon zip does not have the expected feature files (daily_load.csv, "
                            f"fatigue.csv). Files seen: {sorted(members)[:12]}")
        injuries = set()
        injury_member = next((members[k] for k in ("injuries", "injury") if k in members), None)
        if injury_member:
            text = zf.read(injury_member).decode("utf-8-sig", errors="replace")
            for r in csv.DictReader(io.StringIO(text)):
                low = {k.strip().lower(): v for k, v in r.items() if k}
                who = next((v for k, v in low.items() if "player" in k or k == "name"), None)
                when = next((v for k, v in low.items() if "time" in k or "date" in k), None)
                if who and when:
                    try:
                        injuries.add((who.strip(), parse_date(when).isoformat()))
                    except DataError:
                        pass
    rows = []
    players = sorted(found["daily_load"])
    for player in players:
        days = sorted(set().union(*(found[k].get(player, {}).keys() for k in found)))
        for day in days:
            raw = {"player": player, "date": day, "injury": 1.0 if (player, day) in injuries else 0.0}
            for key, table in found.items():
                raw[key] = table.get(player, {}).get(day, math.nan)
            if raw.get("sleep_hours", math.nan) > 24:
                raw["sleep_hours"] /= 60
            for key in ("fatigue", "mood", "sleep_quality", "soreness", "stress"):
                v = raw.get(key, math.nan)
                if v == v and not 1 <= v <= 5:
                    raw[key] = math.nan
            rows.append(clean_row(raw))
    if not rows:
        raise DataError("SoccerMon import produced no rows")
    return rows


def make_soccermon(log=print, force=False):
    if table_path("soccermon").exists() and not force:
        return table_path("soccermon")
    rows = import_soccermon(download_soccermon(log))
    log(f"SoccerMon: {len({r['player'] for r in rows})} players, {len(rows)} player days, "
        f"{int(sum(r['injury'] for r in rows))} injury reports")
    return write_table("soccermon", rows)


# ---------------------------------------------------------------- one player's days in order

def player_series(rows):
    """{player: dict of arrays over every calendar day from the first to the last log}."""
    import numpy as np
    by_player = {}
    for r in rows:
        by_player.setdefault(r["player"], []).append(r)
    out = {}
    for player, items in by_player.items():
        items.sort(key=lambda r: r["date"])
        first, last = date.fromisoformat(items[0]["date"]), date.fromisoformat(items[-1]["date"])
        n = (last - first).days + 1
        arrays = {k: np.full(n, np.nan) for k in NUMERIC}
        logged = np.zeros(n, dtype=bool)
        for r in items:
            i = (date.fromisoformat(r["date"]) - first).days
            logged[i] = True
            for k in NUMERIC:
                arrays[k][i] = r[k]
        arrays["daily_load"] = np.nan_to_num(arrays["daily_load"])     # a day without a log is rest
        arrays["injury"] = np.nan_to_num(arrays["injury"])
        arrays["dates"] = [(first + timedelta(days=i)).isoformat() for i in range(n)]
        arrays["logged"] = logged
        out[player] = arrays
    return out
