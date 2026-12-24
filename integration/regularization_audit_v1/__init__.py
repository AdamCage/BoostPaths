"""Audit paired credit losses after tuning with an equal number of candidates."""
from episteme.domains import api

from .capture import capture
from .design import (GROUPS, MAIN, PACK, REPLICATES, TRIALS, contrasts, digest, paired_rows,
                     validate_manifest)
from .programs import PRIMARY, REANALYSIS


FILES = {"raw_data": "raw.json", "metrics": "metrics.json"}
UNIT = "nats"
ESTIMAND = ("Mean expected log loss difference, adaptive minus standard, on high requests "
            "with nine such training requests in experiment 011.")
STOP = "One frozen result table. Pair all sixteen repetitions once, with no exclusions."
LIMITS = [
    "Results were available before this post-hoc arithmetic audit.",
    "Equal counts of recorded validation candidates need not imply equal computational cost.",
    "The pack checks the selected trials and paired differences using upstream metrics.",
    "No model fitting, recalculation from individual loans, or external validation is performed.",
]
MANIFEST = {
    "contract_version": 1, "pack_id": PACK, "pack_version": "1", "description": ESTIMAND,
    "roster_semantics": ["deterministic_single"],
    "metrics": [{"name": MAIN, "unit": UNIT, "description": ESTIMAND}],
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
        raise ValueError("the regularization audit has no free parameters")


def compile_protocol(request):
    if request.host_inputs or request.capture is None:
        raise ValueError("requires captured results only")
    files = request.capture.files
    upstream = validate_manifest(files)
    design = {
        "schema_version": 1, "mode": "exploratory", "experimental_unit": "paired simulation replicate",
        "estimand": ESTIMAND, "primary_metric": {"name": MAIN, "unit": UNIT},
        "secondary_metrics": [], "sample_size": len(REPLICATES),
        "sample_size_rationale": "All sixteen simulations of the nine-request training condition.",
        "uncertainty": {"method": "not_applicable", "resampling_unit": None,
                        "rationale": "Deterministic arithmetic audit of the supplied point estimates."},
        "exclusions": [], "stopping_rule": {"kind": "fixed_sample", "rule": STOP},
        "multiple_testing": {"family": [], "correction": "not_applicable",
                             "rationale": "No significance claim."},
        "data_splits": [{"id": name, "digest": digest(files[name+".csv"]),
                         "role": "discovery", "exposure_policy": "open"} for name in ("metrics", "tuning")],
    }
    return api.ProtocolDraft(
        schema_version=1, design=f"Post-hoc audit of experiment 011. Upstream protocol SHA-256 {upstream}.",
        analysis_plan=("Check six distinct settings per method, level and replicate. Confirm the trial "
                       "minimizing validation loss with the lower index breaking ties. For nine high "
                       "training requests, average adaptive minus standard differences in expected loss, "
                       "observed log loss, calibration error, instability and response MAE."),
        metric=MAIN, stopping_rule=STOP, statistical_design=design,
        roster=[0], roster_semantics="deterministic_single", sample_size_scope="total",
        run_limit=2, replication_tolerance=0, seen_data=sorted(map(digest, files.values())))


def compile_execution(request):
    return api.ExecutionPlan(
        primary_program=PRIMARY, reanalysis_program=REANALYSIS,
        input=request.capture.files["metrics.csv"], outputs=dict(FILES),
        wall_seconds=90, max_output_bytes=4 * 1024 * 1024, required_capabilities=[],
        execution_profile="trusted_local_python_v1", environment_requirements=api.environment_requirements())


def validate_protocol(context):
    p = context.protocol
    files = {f["path"]: f["sha256"] for f in context.capture["inventory"]}
    if (p["metric"] != MAIN or list(p["seeds"]) != [0] or p["protocol_mode"] != "exploratory"
            or p["data"] != files["metrics.csv"] or p["statistical_design"]["sample_size"] != len(REPLICATES)
            or p["data"] != context.execution_plan["input"]["sha256"]
            or not set(files.values()).issubset(p["seen_data"])):
        raise ValueError("expected open, exploratory paired protocol")


def _recompute(context, cas):
    files = {f["path"]: cas.read(f["sha256"]) for f in context.capture["inventory"]}
    upstream = validate_manifest(files)
    pairs = paired_rows(files)
    return pairs, contrasts(pairs), upstream


def validate_outputs(context, cas):
    pairs, values, _ = _recompute(context, cas)
    checks = []
    for row in context.slots:
        raw, metrics = row["outputs"]["raw_data"], row["outputs"]["metrics"]
        findings = []
        if cas.json(raw, "pairs") != pairs:
            findings.append("selected pairs differ from captured results")
        if cas.json(metrics, "metrics") != values:
            findings.append("paired differences do not match")
        checks.append(api.OutputCheck(
            schema_version=1, slot=row["slot"], roster_unit=row["roster_unit"], mode=row["mode"],
            result=row["result"], raw_data=raw, metrics=metrics, findings=findings,
            status="failed" if findings else "passed"))
    return checks


def recompute_metrics(context, cas):
    pairs, values, _ = _recompute(context, cas)
    primary = context.slot("primary:0")["outputs"]
    repeated = context.slot("reanalysis:0")["outputs"]
    if primary["raw_data"] != repeated["raw_data"] or cas.json(primary["raw_data"], "pairs") != pairs:
        raise ValueError("recorded and recomputed pairs differ")
    p = cas.json(primary["metrics"], "primary")
    r = cas.json(repeated["metrics"], "reanalysis")
    if p != values or r != values:
        raise ValueError("all five contrasts must agree exactly on every pass")
    return [api.Recomputation(
        schema_version=1, roster_unit=0, metric=MAIN, recomputed=values[MAIN],
        primary_recorded=p[MAIN], reanalysis_recorded=r[MAIN],
        primary_absolute_difference=abs(p[MAIN]-values[MAIN]),
        reanalysis_absolute_difference=abs(r[MAIN]-values[MAIN]), tolerance=0)]


def analyse(context, cas, checks, recomputations):
    pairs, values, upstream = _recompute(context, cas)
    delta = values[MAIN]
    if (len(checks) != 2 or any(check.status != "passed" for check in checks)
            or len(recomputations) != 1 or delta != recomputations[0].recomputed):
        raise ValueError("incomplete or inconsistent calculation")
    design = context.draft.typed_design()
    report = api.StatisticalReport.from_dict({
        "schema_version": 1, "protocol_hash": context.protocol_hash,
        "estimand": api.supplied({"protocol_hash": context.protocol_hash, "text": design.estimand}),
        "estimator": api.supplied({"name": "paired_loss_difference", "hook": "recompute_metrics",
                                   "description": "Unweighted mean of paired differences after tuning."}),
        "point_estimate": api.supplied({"metric": MAIN, "unit": UNIT, "value": delta,
                                        "by_roster_unit": [{"roster_unit": 0, "value": delta}]}),
        "uncertainty": api.not_applicable("Fixed arithmetic comparison of existing simulation outputs."),
        "confidence_interval": api.not_applicable("No population inference in this audit."),
        "effect_size": api.supplied({"measure": "loss difference", "reference": "standard", "value": delta}),
        "assumptions": api.supplied([
            {"assumption": "Methods have the same number of recorded candidates.", "status": "holds",
             "reference": "Validated all settings, selected trials and simulation indices."},
            {"assumption": "Methods share data within a simulation.", "status": "unchecked",
             "reference": "Upstream training data and simulations are outside this audit."}]),
        "sample_size": api.supplied({"experimental_unit": design.experimental_unit, "unit_scope": "total",
                                     "planned": len(REPLICATES), "planned_total": len(REPLICATES),
                                     "analysed": len(pairs), "exclusions": [], "missing_slots": []}),
        "multiple_testing": api.not_applicable("No significance test."),
        "stopping_rule": api.supplied({"rule_sha256": digest(STOP.encode()),
                                       "roster_complete": True, "interim_looks": 0}),
        "sensitivity_analysis": api.supplied([
            {"name": key, "timing": "post_hoc", "result": f"Mean paired difference {v:.12g}"}
            for key, v in values.items() if key != MAIN]),
        "deviations": api.supplied([]),
    })
    files = {f["path"]: f["sha256"] for f in context.capture["inventory"]}
    return api.AnalysisReport(
        pack_id=PACK, pack_version="1", protocol_hash=context.protocol_hash,
        statement=(f"Mean expected loss difference for adaptive minus standard was {delta:.12g} nats "
                   "across the sixteen supplied repetitions with nine high training requests."),
        limitations=LIMITS, outcome="inconclusive", inference_mode="exploratory",
        details=dict(domain=PACK, files=files, protocol_sha256=upstream, n_high=9, pairs=len(pairs),
                     metrics_rows=len(GROUPS), tuning_rows=len(GROUPS) * len(TRIALS),
                     trials_per_method=len(TRIALS), adaptive_minus_standard=values),
        statistical_report=report)
