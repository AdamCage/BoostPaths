"""Exploratory audit of precomputed, paired out-of-sample instability scores."""
import hashlib
import math

from episteme.domains import api

from .capture import read as capture
from .metrics import METRIC, PACK_ID, parse, recompute
from .programs import PRIMARY, REANALYSIS


OUTPUTS = {"raw_data": "raw.json", "metrics": "metrics.json"}
LIMITATIONS = [
    "The CSV was generated before this EpistemeOS protocol. This is post-hoc analysis.",
    "Primary and repeat use the same observations and pack. No independent replication.",
    "CatBoost training, separation of upstream partitions and the upstream hash are external.",
    "The rank contrast describes the supplied examples. It does not validate default risk.",
]
ESTIMAND = "Mean paired top-decile recall gain of full over combined on the supplied cohorts."
RULE = "Include every captured cohort once, with one primary pass and one same-data recount."
MANIFEST = {
    "contract_version": 1, "pack_id": PACK_ID, "pack_version": "1",
    "description": ESTIMAND, "roster_semantics": ["deterministic_single"],
    "metrics": [{"name": METRIC, "unit": "fraction", "description": ESTIMAND}],
    "outputs": {k: {"path": v, "schema_id": f"{PACK_ID}/{k}-v1"} for k, v in OUTPUTS.items()},
    "numeric_tolerance": 0, "hidden_inputs": [], "execution_profiles": ["trusted_local_python_v1"],
    "statistical_capabilities": ["estimand", "estimator", "point_estimate", "assumptions", "sample_size",
                                 "effect_size", "stopping_rule", "sensitivity_analysis", "deviations"],
    "interpretation_cautions": LIMITATIONS, "capture": True,
}


def describe():
    return api.ParameterCatalog(
        schema_version=1, pack_id=PACK_ID, pack_version="1",
        description=ESTIMAND, metric=METRIC, outputs=OUTPUTS, limitations=LIMITATIONS,
        parameters_schema={"type": "object", "additionalProperties": False, "properties": {}})


def validate_parameters(parameters):
    if parameters:
        raise ValueError("fixed comparison accepts no parameters")


def compile_protocol(request):
    if request.host_inputs or request.capture is None:
        raise ValueError("requires captured results only")
    files = request.capture.files
    groups, protocol = parse(files)
    scores = hashlib.sha256(files["scores.csv"]).hexdigest()
    design = {
        "schema_version": 1, "mode": "exploratory", "experimental_unit": "world, n_train, replicate",
        "estimand": ESTIMAND, "primary_metric": {"name": METRIC, "unit": "fraction"},
        "secondary_metrics": [], "sample_size": len(groups),
        "sample_size_rationale": "All captured cohorts. Equal weight per cohort.",
        "uncertainty": {"method": "not_applicable", "resampling_unit": None,
                        "rationale": "Descriptive recount only. No independence of rows assumed."},
        "exclusions": [], "stopping_rule": {"kind": "fixed_sample", "rule": RULE},
        "multiple_testing": {"family": [], "correction": "not_applicable",
                             "rationale": "No significance claim."},
        "data_splits": [{"id": "scores", "digest": scores, "role": "discovery", "exposure_policy": "open"}],
    }
    return api.ProtocolDraft(
        schema_version=1, design=f"Post-hoc analysis. Declared upstream protocol SHA-256 {protocol}.",
        analysis_plan=("Take floor(n/10) largest scores per cohort, ties by ascending row. "
                       "Count overlap with the top instability set. Average full minus combined "
                       "recall across cohorts. Recount full minus permuted as an order control."),
        metric=METRIC, stopping_rule=RULE, statistical_design=design,
        roster=[0], roster_semantics="deterministic_single", sample_size_scope="total",
        run_limit=2, replication_tolerance=0,
        seen_data=sorted(hashlib.sha256(data).hexdigest() for data in files.values()))


def compile_execution(request):
    return api.ExecutionPlan(
        primary_program=PRIMARY, reanalysis_program=REANALYSIS,
        input=request.capture.files["scores.csv"], outputs=dict(OUTPUTS),
        wall_seconds=60, max_output_bytes=16 * 1024 * 1024, required_capabilities=[],
        execution_profile="trusted_local_python_v1", environment_requirements=api.environment_requirements())


def validate_protocol(context):
    protocol = context.protocol
    files = {f["path"]: f["sha256"] for f in context.capture["inventory"]}
    if (protocol["metric"] != METRIC or list(protocol["seeds"]) != [0]
            or protocol["protocol_mode"] != "exploratory"
            or protocol["data"] != files["scores.csv"]
            or protocol["data"] != context.execution_plan["input"]["sha256"]
            or not set(files.values()).issubset(protocol["seen_data"])):
        raise ValueError("expected open, exploratory paired reanalysis of captured scores")


def _from_capture(context, cas):
    return recompute({f["path"]: cas.read(f["sha256"]) for f in context.capture["inventory"]})


def validate_outputs(context, cas):
    ranks, _, _, _ = _from_capture(context, cas)
    checks = []
    for row in context.slots:
        raw, metrics = row["outputs"]["raw_data"], row["outputs"]["metrics"]
        findings = []
        if cas.json(raw, "ranks") != ranks:
            findings.append("rank lists differ from captured scores")
        value = cas.json(metrics, "metrics").get(METRIC)
        if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1:
            findings.append("invalid gain")
        checks.append(api.OutputCheck(
            schema_version=1, slot=row["slot"], roster_unit=row["roster_unit"], mode=row["mode"],
            result=row["result"], raw_data=raw, metrics=metrics, findings=findings,
            status="failed" if findings else "passed"))
    return checks


def recompute_metrics(context, cas):
    ranks, gain, _, _ = _from_capture(context, cas)
    primary = context.slot("primary:0")["outputs"]
    repeated = context.slot("reanalysis:0")["outputs"]
    if primary["raw_data"] != repeated["raw_data"] or cas.json(primary["raw_data"], "ranks") != ranks:
        raise ValueError("captured scores, primary and repeated raw rankings disagree")
    p = cas.json(primary["metrics"], "primary")[METRIC]
    r = cas.json(repeated["metrics"], "reanalysis")[METRIC]
    if p != gain or r != gain:
        raise ValueError("recomputed recall differs from recorded gain")
    return [api.Recomputation(
        schema_version=1, roster_unit=0, metric=METRIC, recomputed=gain,
        primary_recorded=p, reanalysis_recorded=r,
        primary_absolute_difference=abs(p-gain), reanalysis_absolute_difference=abs(r-gain), tolerance=0)]


def analyse(context, cas, checks, recomputations):
    ranks, gain, control, protocol = _from_capture(context, cas)
    if (len(checks) != 2 or any(check.status != "passed" for check in checks)
            or len(recomputations) != 1 or gain != recomputations[0].recomputed):
        raise ValueError("incomplete or inconsistent paired comparison")
    design = context.draft.typed_design()
    report = api.StatisticalReport.from_dict({
        "schema_version": 1, "protocol_hash": context.protocol_hash,
        "estimand": api.supplied({"protocol_hash": context.protocol_hash, "text": design.estimand}),
        "estimator": api.supplied({"name": "paired_recall_gain", "hook": "recompute_metrics",
                                   "description": "Unweighted mean of paired top-decile recall differences."}),
        "point_estimate": api.supplied({"metric": METRIC, "unit": "fraction", "value": gain,
                                        "by_roster_unit": [{"roster_unit": 0, "value": gain}]}),
        "uncertainty": api.not_applicable("Fixed descriptive comparison of existing scores."),
        "confidence_interval": api.not_supplied("The separate upstream experiment handles resampling."),
        "effect_size": api.supplied({"measure": "recall difference", "reference": "combined", "value": gain}),
        "assumptions": api.supplied([
            {"assumption": "Methods use identical cohorts.", "status": "holds",
             "reference": "Each row has all scores and a unique cohort-local index."},
            {"assumption": "Upstream scores are out of sample.", "status": "unchecked",
             "reference": "Requires inspecting upstream generation and splits."}]),
        "sample_size": api.supplied({"experimental_unit": design.experimental_unit, "unit_scope": "total",
                                     "planned": design.sample_size, "planned_total": design.sample_size,
                                     "analysed": len(ranks), "exclusions": [], "missing_slots": []}),
        "multiple_testing": api.not_applicable("No significance test."),
        "stopping_rule": api.supplied({"rule_sha256": hashlib.sha256(RULE.encode()).hexdigest(),
                                       "roster_complete": True, "interim_looks": 0}),
        "sensitivity_analysis": api.supplied([{"name": "full_minus_permuted", "timing": "post_hoc",
                                               "result": f"Mean paired difference {control:.12g}"}]),
        "deviations": api.supplied([]),
    })
    return api.AnalysisReport(
        pack_id=PACK_ID, pack_version="1", protocol_hash=context.protocol_hash,
        statement=(f"Across {len(ranks)} captured cohorts, mean top-decile recall difference was "
                   f"{gain:.12g} for full minus combined and {control:.12g} for full minus permuted. "
                   "This post-hoc comparison only describes the captured scores."),
        limitations=LIMITATIONS, outcome="inconclusive", inference_mode="exploratory",
        details=dict(domain=PACK_ID, cohorts=len(ranks), rows=sum(r["n"] for r in ranks),
                     protocol_sha256=protocol, scores_sha256=context.protocol["data"],
                     full_minus_combined=gain, full_minus_permuted=control),
        statistical_report=report)
