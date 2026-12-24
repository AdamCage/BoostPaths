"""Exploratory equal-cohort recall audit for the 005 transfer design."""
from episteme.domains import api

from .capture import capture
from .programs import PRIMARY, REANALYSIS
from .ranking import GROUPS, MAIN, N, PACK, contrasts, digest, rankings, validate_manifest


FILES = {"raw_data": "raw.json", "metrics": "metrics.json"}
ESTIMAND = "Mean paired recall gain at 10% inspection budget for support over base in experiment 005."
STOP = "One frozen table of 96 cohorts of 250 rows. Score and recount every cohort once."
LIMITS = [
    "The CSV predates the EpistemeOS recount. The analysis is exploratory.",
    "The same rows underlie both calculations. The pack does not refit models or audit transfer splits.",
    "Splits share observations. The contrasts do not validate PD or establish independent replication.",
]
MANIFEST = {
    "contract_version": 1, "pack_id": PACK, "pack_version": "1", "description": ESTIMAND,
    "roster_semantics": ["deterministic_single"],
    "metrics": [{"name": MAIN, "unit": "fraction", "description": ESTIMAND}],
    "outputs": {k: {"path": v, "schema_id": f"{PACK}/{k}-v1"} for k, v in FILES.items()},
    "numeric_tolerance": 0, "hidden_inputs": [], "execution_profiles": ["trusted_local_python_v1"],
    "statistical_capabilities": ["estimand", "estimator", "point_estimate", "assumptions", "sample_size",
                                 "effect_size", "stopping_rule", "sensitivity_analysis", "deviations"],
    "interpretation_cautions": LIMITS, "capture": True,
}


def describe():
    return api.ParameterCatalog(
        schema_version=1, pack_id=PACK, pack_version="1",
        description=ESTIMAND, metric=MAIN, outputs=FILES, limitations=LIMITS,
        parameters_schema={"type": "object", "additionalProperties": False, "properties": {}})


def validate_parameters(parameters):
    if parameters:
        raise ValueError("the transfer audit has no free parameters")


def compile_protocol(request):
    if request.host_inputs or request.capture is None:
        raise ValueError("requires captured results only")
    files = request.capture.files
    upstream = validate_manifest(files)
    design = {
        "schema_version": 1, "mode": "exploratory", "experimental_unit": "dataset, algorithm, size, split",
        "estimand": ESTIMAND, "primary_metric": {"name": MAIN, "unit": "fraction"},
        "secondary_metrics": [], "sample_size": len(GROUPS),
        "sample_size_rationale": "Four tables, three learners, two training sizes, four splits.",
        "uncertainty": {"method": "not_applicable", "resampling_unit": None,
                        "rationale": "Descriptive recount of fixed groups with overlapping splits."},
        "exclusions": [], "stopping_rule": {"kind": "fixed_sample", "rule": STOP},
        "multiple_testing": {"family": [], "correction": "not_applicable",
                             "rationale": "No significance claim."},
        "data_splits": [{"id": "scores", "digest": digest(files["scores.csv"]),
                         "role": "discovery", "exposure_policy": "open"}],
    }
    return api.ProtocolDraft(
        schema_version=1, design=f"Post-hoc transfer audit. Declared upstream protocol SHA-256 {upstream}.",
        analysis_plan=("Take the 25 highest scores per cohort with ties broken by ascending row. "
                       "Count overlap with the 25 highest instability values. Average paired "
                       "differences in recall for support minus base, full minus support and full minus permuted."),
        metric=MAIN, stopping_rule=STOP, statistical_design=design,
        roster=[0], roster_semantics="deterministic_single", sample_size_scope="total",
        run_limit=2, replication_tolerance=0, seen_data=sorted(map(digest, files.values())))


def compile_execution(request):
    return api.ExecutionPlan(
        primary_program=PRIMARY, reanalysis_program=REANALYSIS,
        input=request.capture.files["scores.csv"], outputs=dict(FILES),
        wall_seconds=90, max_output_bytes=4 * 1024 * 1024, required_capabilities=[],
        execution_profile="trusted_local_python_v1", environment_requirements=api.environment_requirements())


def validate_protocol(context):
    p = context.protocol
    files = {f["path"]: f["sha256"] for f in context.capture["inventory"]}
    if (p["metric"] != MAIN or list(p["seeds"]) != [0] or p["protocol_mode"] != "exploratory"
            or p["data"] != files["scores.csv"] or p["statistical_design"]["sample_size"] != len(GROUPS)
            or p["data"] != context.execution_plan["input"]["sha256"]
            or not set(files.values()).issubset(p["seen_data"])):
        raise ValueError("expected open, exploratory transfer protocol")


def _recompute(context, cas):
    files = {f["path"]: cas.read(f["sha256"]) for f in context.capture["inventory"]}
    upstream = validate_manifest(files)
    ranks = rankings(files["scores.csv"])
    return ranks, contrasts(ranks), upstream


def validate_outputs(context, cas):
    ranks, values, _ = _recompute(context, cas)
    checks = []
    for row in context.slots:
        raw, metrics = row["outputs"]["raw_data"], row["outputs"]["metrics"]
        findings = []
        if cas.json(raw, "ranks") != ranks:
            findings.append("rank lists differ from captured scores")
        if cas.json(metrics, "metrics") != values:
            findings.append("paired recall contrasts differ from derived results")
        checks.append(api.OutputCheck(
            schema_version=1, slot=row["slot"], roster_unit=row["roster_unit"], mode=row["mode"],
            result=row["result"], raw_data=raw, metrics=metrics, findings=findings,
            status="failed" if findings else "passed"))
    return checks


def recompute_metrics(context, cas):
    ranks, values, _ = _recompute(context, cas)
    primary = context.slot("primary:0")["outputs"]
    repeated = context.slot("reanalysis:0")["outputs"]
    if primary["raw_data"] != repeated["raw_data"] or cas.json(primary["raw_data"], "ranks") != ranks:
        raise ValueError("recorded and recomputed top selections differ")
    p = cas.json(primary["metrics"], "primary")
    r = cas.json(repeated["metrics"], "reanalysis")
    if p != values or r != values:
        raise ValueError("the three contrasts must agree exactly on every pass")
    return [api.Recomputation(
        schema_version=1, roster_unit=0, metric=MAIN, recomputed=values[MAIN],
        primary_recorded=p[MAIN], reanalysis_recorded=r[MAIN],
        primary_absolute_difference=abs(p[MAIN]-values[MAIN]),
        reanalysis_absolute_difference=abs(r[MAIN]-values[MAIN]), tolerance=0)]


def analyse(context, cas, checks, recomputations):
    ranks, values, upstream = _recompute(context, cas)
    gain = values[MAIN]
    if (len(checks) != 2 or any(check.status != "passed" for check in checks)
            or len(recomputations) != 1 or gain != recomputations[0].recomputed):
        raise ValueError("incomplete or inconsistent calculation")
    design = context.draft.typed_design()
    report = api.StatisticalReport.from_dict({
        "schema_version": 1, "protocol_hash": context.protocol_hash,
        "estimand": api.supplied({"protocol_hash": context.protocol_hash, "text": design.estimand}),
        "estimator": api.supplied({"name": "paired_recall_gain", "hook": "recompute_metrics",
                                   "description": "Unweighted mean of paired top-decile recall differences."}),
        "point_estimate": api.supplied({"metric": MAIN, "unit": "fraction", "value": gain,
                                        "by_roster_unit": [{"roster_unit": 0, "value": gain}]}),
        "uncertainty": api.not_applicable("Fixed descriptive comparison of existing scores."),
        "confidence_interval": api.not_supplied("The repeated splits are dependent."),
        "effect_size": api.supplied({"measure": "recall difference", "reference": "base", "value": gain}),
        "assumptions": api.supplied([
            {"assumption": "Methods share all planned rows.", "status": "holds",
             "reference": "Complete indices across all 96 cohorts and paired row scores."},
            {"assumption": "Diagnostics transfer across tables and learners.", "status": "unchecked",
             "reference": "Requires inspecting upstream generation and splits."}]),
        "sample_size": api.supplied({"experimental_unit": design.experimental_unit, "unit_scope": "total",
                                     "planned": len(GROUPS), "planned_total": len(GROUPS),
                                     "analysed": len(ranks), "exclusions": [], "missing_slots": []}),
        "multiple_testing": api.not_applicable("No significance test."),
        "stopping_rule": api.supplied({"rule_sha256": digest(STOP.encode()),
                                       "roster_complete": True, "interim_looks": 0}),
        "sensitivity_analysis": api.supplied([
            {"name": key, "timing": "post_hoc", "result": f"Mean paired difference {v:.12g}"}
            for key, v in values.items() if key != MAIN]),
        "deviations": api.supplied([]),
    })
    return api.AnalysisReport(
        pack_id=PACK, pack_version="1", protocol_hash=context.protocol_hash,
        statement=(f"Mean recall differences on the 96 supplied cohorts were {gain:.12g} "
                   f"for support minus base, {values['full_minus_support']:.12g} for full minus support "
                   f"and {values['full_minus_permuted']:.12g} for full minus permuted."),
        limitations=LIMITS, outcome="inconclusive", inference_mode="exploratory",
        details=dict(domain=PACK, cohorts=len(ranks), rows=N * len(ranks), protocol_sha256=upstream,
                     scores_sha256=context.protocol["data"], **values), statistical_report=report)
