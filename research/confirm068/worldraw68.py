"""Frozen source queries, with no modelling."""

import csv
import hashlib
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "outputs/confirm068/world"
QUERIES = """calhome calgary vdjc-pybd globalid getbusid first_iss_dt comdistcd homeoccind
calcheck calgary 8ced-xbvn processid inspectioncompleteddate inspectiontype disciplinetype jobtypedescription issuedate x_coord y_coord deficiencies
edgarage edmonton dkk9-cj3x account_number year_built lot_size ward latitude longitude garage
edpet edmonton 7hy9-wuyj row_id pet_id animal_type sex neighbourhood_id transaction_date spayed_or_neutered
edhire edmonton p6uk-hk2w row_id vehicle_for_hire_type inspection_date latitude longitude action_needed
edwork edmonton 7wiq-4rgy file_number work_reason start_date latitude longitude pedestrian_affected
edfruit edmonton eecg-fc54 id location_type planted_date diameter_breast_height condition_percent latitude longitude bears_edible_fruit
edticket edmonton xb8m-zs67 row_id issue_date bylaw_code bylaw_section ab_registered_vehicle
wincycle winnipeg kjd9-dvf5 id length road_location location two_way_travel
winwalk winnipeg g3p4-h83y address_id block_id street_type street_side priority plow_zone has_alley location has_walk
nswild novascotia i5e4-vyc8 harvest_id report_card_id harvest_year date_of_kill harvest_method county sex"""
SOURCE = {}
for row in QUERIES.splitlines():
    name, city, code, *columns = row.split()
    provider = (
        "Province of Nova Scotia" if city == "novascotia" else "City of " + city.title()
    )
    root = "https://data." + city + ".ca"
    url = (
        root
        + "/resource/"
        + code
        + ".json?"
        + urllib.parse.urlencode(
            {
                "$select": ",".join(columns),
                "$limit": 30000,
                "$order": columns[0] + ",:id",
            },
            safe="$,:",
        )
    )
    SOURCE[name] = (provider, root + "/d/" + code, url, columns[-1])


for name, path, target in [
    ("friends15", "thanksgiving-2015/thanksgiving-2015-poll-data.csv", "55"),
    ("filmfan", "star-wars-survey/StarWars.csv", "2"),
    ("comma", "comma-survey/comma-survey.csv", "2"),
]:
    SOURCE[name] = (
        "FiveThirtyEight",
        "https://github.com/fivethirtyeight/data/tree/fcf572c4fba05a42f1f34f415bd5e6dc389efd68/"
        + path.split("/")[0],
        "https://raw.githubusercontent.com/fivethirtyeight/data/fcf572c4fba05a42f1f34f415bd5e6dc389efd68/"
        + path,
        target,
    )
SOURCE["nflot"] = (
    "nflverse",
    "https://github.com/nflverse/nflverse-data/releases/tag/schedules",
    "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv",
    "overtime",
)


def download(name):
    RAW.mkdir(parents=True, exist_ok=True)
    file = RAW / name
    if not file.exists():
        url = SOURCE[name][2]
        with urllib.request.urlopen(url, timeout=100) as response:
            data = response.read()
        if ".json?" in url:
            assert isinstance(json.loads(data), list)
        file.write_bytes(data)
    return hashlib.sha256(file.read_bytes()).hexdigest()


def prepare():
    RAW.mkdir(parents=True, exist_ok=True)
    file = HERE / "world_sources.csv"
    with ThreadPoolExecutor(5) as pool:
        futures = {k: pool.submit(download, k) for k in SOURCE}
        rows = []
        for k, future in futures.items():
            try:
                rows.append([k, *SOURCE[k], future.result()])
            except (OSError, ValueError) as e:
                print(k, str(e))
    if len(rows) == len(SOURCE):
        if file.exists():
            with file.open(encoding="utf8") as f:
                prev = list(csv.reader(f))[1:]
                assert prev == rows[: len(prev)], "Changed source"
            if len(prev) != len(rows):
                with file.open("a", encoding="utf8", newline="") as f:
                    csv.writer(f, lineterminator="\n").writerows(rows[len(prev) :])
        else:
            with file.open("x", encoding="utf8", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(
                    ["task", "provider", "card", "url", "response", "sha256"]
                )
                writer.writerows(rows)


if __name__ == "__main__":
    prepare()
