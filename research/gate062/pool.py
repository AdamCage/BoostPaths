"""Screen public catalogue records only. No data downloads or private inputs.

The default run verifies and summarizes the local metadata snapshot. The optional
--check-live repeats only the public metadata requests and checks for changes.
"""

import argparse
import csv
import io
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

from scipy.stats import nct, t

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
API = "https://www.openml.org/api/v1/json"
BA = (
    "https://raw.githubusercontent.com/autogluon/tabarena/"
    "149be1ed1b9bb106bce5395423585945b0de04d4/"
    "packages/tabarena/src/tabarena/legacy/benchmark/task/metadata/sources/data/"
    "BeyondArena_tasks_metadata.csv"
)
SUITES = (99, 271, 334, 337, 457)
FIELDS = (
    "catalogue",
    "public_id",
    "suites",
    "binary",
    "split",
    "rows",
    "family",
    "screen",
)

# Manual, conservative matches to PUBLIC development materials.
# OpenML ID 15 is a related dataset on the explicit blocked-alias list.
DEV = {
    22: (3,),
    17: (15, 1510),
    27: (29, 40981, "credit_approval"),
    522: (31, 46918, "credit_g"),
    94: (44,),
    101: (50,),
    222: (1461, 44126, 46910, "bank_marketing"),
    267: (1462,),
    176: (1464, 46913, "blood_transfusion"),
    225: (1480, "indian_liver_patient_dataset"),
    2: (1590,),
    327: (4534,),
    32: (6332,),
    159: (44125,),
    350: (45020, 45036, 46919, "credit_card_clients_default"),
    603: (46937, "in_vehicle_coupon_recommendation"),
    468: (46947, "online_shoppers_purchasing_intention_dataset"),
    563: ("iranian_churn",),
}

# Each tuple is one proposed family. A single ID is a singleton. The first
# public identifier is used as the key. Categories identify review priorities,
# not ground truth or access to a held-out test.
FAMILIES = {
    "time": [
        (151, 44120, 44156),
        1169,
        1487,
        23517,
        41162,
        42732,
        (46956, "seismic_bumps"),
    ],
    "group": [
        (1049, 1050, 1053, 1063, 1067, 1068, 46979, "jm1"),
        1486,
        1489,
        (4135, 46905, "amazon_employee_access"),
        40978,
        40983,
        42733,
        (44130, 44157),
        45038,
        (46930, "hazelnut_spread_contaminant_detection"),
        (46950, "polish_companies_bankruptcy"),
        "emscad",
        "labour_inspection_compliance",
    ],
    "origin": [
        (40701, 46915, "churn"),
        41142,
        41143,
        41144,
        41145,
        41146,
        (41147, 45035),
        (41150, 44128),
        41156,
        41158,
        41159,
        41161,
        44122,
    ],
    "target": [
        1485,
        40900,
        40994,
        (42769, 44129),
        (44121, 44159),
        44123,
        45021,
        (45022, 46922, "diabetes_130_us"),
        45028,
    ],
    "review": [
        (37, 46921),
        (38, "thyroid_discordant"),
        (1111, 43072, 46939, "kdd_cup_09_appetency"),
        (1494, 46952, "qsar_biodeg"),
        (4134, 45019, 46912, "bioresponse"),
        23381,
        (41138, 46908, "aps_failure"),
        (42742, "porto_seguro"),
        (44089, 46929, "give_me_some_credit"),
        (45026, 46932, "heloc"),
        45039,
        (46911, "bank_customer_churn"),
        (46916, "coil_2000"),
        (46920, "customer_satisfaction_in_airline"),
        (46924, "ecommerce_shipping"),
        (46927, "fitness_club"),
        (46935, "hr_analytics"),
        (46938, "bad_customer_detection"),
        (46940, "marketing_campaign"),
        (46962, "taiwanese_bankruptcy_prediction"),
        (46969, "naticusdroid_android_permissions_dataset"),
        "hiva_agnostic",
        "drug_induced_autoimmunity_prediction",
        "home_credit_default_risk",
        "homesite_quote_conversion",
        "pva_revenue_prediction_kddcup98",
        "regensburg_pediatric_appendicitis",
        (
            "santander_customer_satisfaction",
            "santander_customer_transaction_prediction",
        ),
        "sepsis_survival_minimal_clinical_records",
        "south_africa_coronary_heart_disease",
        "tour_travels_churn",
        "wids_diabetes_mellitus",
        "homeq_default_prediction",
    ],
}


def mapping():
    with (RESEARCH / "development-registry.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        old = {
            int(x["source_id"][4:])
            for x in csv.DictReader(f)
            if x["kind"].startswith("uci-")
        }
    newer = {
        x["id"]
        for x in json.loads(
            (RESEARCH / "maxbias/novel_sources.json").read_text("utf-8")
        )
    }
    assert (len(old), len(newer), len(old | newer)) == (46, 12, 58)
    assert DEV.keys() <= old | newer
    result = {}

    def register(ids, group, screen):
        for i in ids:
            assert str(i) not in result, i
            result[str(i)] = (group, screen)

    for source, entries in DEV.items():
        register(entries, f"uci-{source}", "development")
    for screen, families in FAMILIES.items():
        for item in families:
            ids = item if isinstance(item, tuple) else (item,)
            register(ids, str(ids[0]), screen)
    return result


def classify(rows):
    match = mapping()
    result = []
    for src, identifier, suites, binary, split, n in rows:
        if int(binary) == 0:
            family, screen = "", "other_task"
        elif split != "random" and src == "BeyondArena":
            family, screen = "", "other_split"
        elif int(n) < 328:
            family, screen = "", "small"
        else:
            family, screen = match.pop(str(identifier))
        result.append(
            tuple(map(str, (src, identifier, suites, binary, split, n, family, screen)))
        )
    assert not match, match
    return sorted(result)


def request(url):
    req = Request(url, headers={"User-Agent": "BoostPaths-PublicMetadata/1.0"})
    with urlopen(req, timeout=60) as response:
        return response.read().decode("utf-8-sig")


def fetch():
    memberships = defaultdict(list)
    for suite in SUITES:
        study = json.loads(request(f"{API}/study/{suite}"))["study"]
        for number in study["data"]["data_id"]:
            memberships[int(number)].append(str(suite))
    ids = sorted(memberships)
    records = []
    for start in range(0, len(ids), 90):
        group = ",".join(str(i) for i in ids[start : start + 90])
        payload = json.loads(request(f"{API}/data/list/data_id/{group}"))["data"][
            "dataset"
        ]
        for d in payload:
            did = int(d["did"])
            q = {s["name"]: float(s["value"]) for s in d["quality"]}
            records.append(
                (
                    "OpenML",
                    did,
                    "|".join(memberships.pop(did)),
                    int(q["NumberOfClasses"] == 2),
                    "unscreened",
                    int(q["NumberOfInstances"]),
                )
            )
    assert not memberships
    ba = {}
    for row in csv.DictReader(io.StringIO(request(BA))):
        key = row["tabarena_task_name"]
        fields = (
            "BeyondArena",
            row["dataset_name"],
            "",
            int(row["problem_type"] == "binary"),
            row["task_type"],
            int(row["num_instances"]),
        )
        assert ba.setdefault(key, fields) == fields
    return classify(records + list(ba.values()))


def snapshot():
    with (HERE / "pool.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        assert tuple(next(reader)) == FIELDS
        rows = [tuple(x) for x in reader]
    assert len({r[:2] for r in rows}) == len(rows) == 328
    assert rows == classify([x[:6] for x in rows])
    return rows


def wider(rows):
    payload = json.loads(request(f"{API}/data/list/number_classes/2"))["data"][
        "dataset"
    ]
    assert len({d["did"] for d in payload}) == len(payload)
    in_suites = {int(r[1]) for r in rows if r[0] == "OpenML"}
    records = []
    for d in payload:
        q = {s["name"]: float(s["value"]) for s in d["quality"]}
        assert d["status"] == "active" and q["NumberOfClasses"] == 2
        name = re.sub(r"[\W_]+", "", d["name"].casefold())
        records.append((int(d["did"]), q.get("NumberOfInstances", 0), name))
    for n in (0, 328, 712):
        subset = [(i, s) for i, size, s in records if size >= n]
        print(
            "all public OpenML binary",
            n,
            "IDs / normalized names / IDs outside the suites",
            len(subset),
            len({s for i, s in subset}),
            sum(i not in in_suites for i, s in subset),
        )


def summarize(rows):
    for source in ("OpenML", "BeyondArena", "both"):
        subset = [r for r in rows if source == "both" or r[0] == source]
        binary = [r for r in subset if r[3] == "1"]
        passed = [r for r in subset if r[6]]
        families = {r[6]: r[7] for r in passed}
        print(
            source,
            len(subset),
            len(binary),
            "binary by split",
            Counter(r[4] for r in binary),
        )
        print("pre-screen rows", len(passed), Counter(r[7] for r in passed))
        print("provisional families", len(families), Counter(families.values()))
    for suite in SUITES:
        d = [r for r in rows if str(suite) in r[2].split("|")]
        print(
            "suite",
            suite,
            len(d),
            sum(r[3] == "1" for r in d),
            sum(bool(r[6]) for r in d),
        )
    for n in (328, 456, 712):
        print(
            "review families with any record at least",
            n,
            len({r[6] for r in rows if r[7] == "review" and int(r[5]) >= n}),
        )


def costs():
    def values(file, model, key):
        with (RESEARCH / f"maxbias/{file}.csv").open(encoding="utf-8", newline="") as f:
            return [
                float(r[key])
                for r in csv.DictReader(f)
                if r["B"] == "128" and r["model"] == model
            ]

    # Each group_seconds value covers all four competitors. Take only one copy.
    for model, seconds in [
        ("Gate", values("new", "Gate", "seconds")),
        ("FB", values("new", "FB", "seconds")),
        ("Cat+CatCV+LGB+ET", values("competitors", "Cat", "group_seconds")),
    ]:
        assert len(seconds) == 72
        print(
            model,
            "mean/median/p95",
            statistics.mean(seconds),
            statistics.median(seconds),
            statistics.quantiles(seconds, n=20, method="inclusive")[18],
        )
    for families in (len(FAMILIES["review"]), 60, 100, 180):
        jobs = 10 * families
        print(
            "families, splits, Gate paths, nested fits, worker-hours (60s/300s per procedure)",
            families,
            jobs,
            12 * jobs,
            4 * (3 * 16 + 1) * jobs,
            jobs / 60,
            jobs / 12,
        )
        for sd, effect in [(0.01622, 0.006), (0.00375, 0.001)]:
            critical = t.ppf(1 - 0.025 / 2, families - 1)
            delta = effect * math.sqrt(families) / sd
            print(
                "  power",
                sd,
                effect,
                nct.cdf(-critical, families - 1, delta)
                + nct.sf(critical, families - 1, delta),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-live", action="store_true", help="compare against public catalogues"
    )
    parser.add_argument(
        "--wide", action="store_true", help="count additional public OpenML metadata"
    )
    args = parser.parse_args()
    local = snapshot()
    if args.check_live and fetch() != local:
        raise ValueError(
            "Public metadata differ from pool.csv. Review changes manually."
        )
    summarize(local)
    costs()
    if args.wide:
        wider(local)
