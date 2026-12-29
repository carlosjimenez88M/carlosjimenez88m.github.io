#!/usr/bin/env python3
"""Run the real LangGraph metadata/lyrics gate, not a finished analysis pipeline.

This executable skeleton reads only public JSON metadata and saved availability
probes. It never reads .env, lyric text or raw provider receipts, and makes no
network/API calls. Later analysis stages are contracts only: even if metadata
eventually passes the gate, the ``analysis_planned`` node performs no analysis.

Run from the repository root with the research environment::

    .research-cache/fear-lyrics/.venv/bin/python \
        research/qotsa-evolution/workflow.py --dry-run

The dry run writes workflow-dry-run.json next to this file. The trace names only
nodes actually executed. A manifest with no verified lyrics must stop before
``analysis_planned`` rather than fabricate evidence from song titles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph


STUDY_DIR = Path(__file__).resolve().parent
PLANNED_ANALYSES = [
    "lyric_segmentation_and_repeat_sensitivity",
    "embedding_generation_and_tfidf_lsa_baselines",
    "original_space_geometry_pca_and_umap",
    "global_bertopic_and_topics_over_time",
    "within_topic_stance_and_narrative_readings",
    "cross_encoder_rsa_neighbors_and_cka",
    "retrieval_and_controlled_context_ablations",
    "empirical_figures_notebook_and_article_findings",
]


class WorkflowState(TypedDict, total=False):
    """Public, serializable state; no lyrics, credentials or private paths."""

    mode: str
    status: str
    cutoff_date: str
    coverage: dict[str, Any]
    provider_readiness: list[dict[str, Any]]
    manifest_issues: list[str]
    readiness_issues: list[str]
    trace: list[dict[str, Any]]
    executed_nodes: list[str]
    input_hashes: dict[str, str]
    gate_passed: bool
    blocked_analyses: list[str]
    planned_analysis_contracts: list[str]
    analysis_executed: bool
    lyric_text_read: bool
    api_calls_made: int
    analysis_implementation: str


def read_json(name: str) -> tuple[Any, str]:
    """Read one declared public metadata file, returning its content and hash."""
    allowed = {
        "albums.json",
        "release-boundary.json",
        "provider-inventory.json",
        "provider-probes.json",
    }
    if name not in allowed:
        raise ValueError(f"Not a declared metadata input: {name}")
    payload = (STUDY_DIR / name).read_bytes()
    return json.loads(payload), hashlib.sha256(payload).hexdigest()


def traced(
    state: WorkflowState,
    node: str,
    outcome: str,
    details: dict[str, Any],
    **updates: Any,
) -> WorkflowState:
    """Return a node update while preserving the ordered, actually run trace."""
    return {
        **updates,
        "trace": [
            *state.get("trace", []),
            {"node": node, "outcome": outcome, "details": details},
        ],
        "executed_nodes": [*state.get("executed_nodes", []), node],
    }


def audit_manifest(state: WorkflowState) -> WorkflowState:
    albums, albums_hash = read_json("albums.json")
    boundary, boundary_hash = read_json("release-boundary.json")
    issues: list[str] = []
    if not isinstance(albums, list) or not albums:
        raise ValueError("albums.json must contain a nonempty album list")
    tracks = [track for album in albums for track in album.get("tracks", [])]
    album_ids = [album["id"] for album in albums]
    song_ids = [track["song_id"] for track in tracks]
    if len(set(album_ids)) != len(album_ids):
        issues.append("Duplicate album IDs in manifest")
    if len(set(song_ids)) != len(song_ids):
        issues.append("Duplicate song IDs in manifest")

    # Acquisition and verification are distinct declarations. No lyric file is
    # opened here; even 'verified' below describes manifest status, not a new
    # textual verification performed by this gate.
    acquired_states = {"acquired", "acquired_unverified", "verified", "verified_complete"}
    verified_states = {"verified", "verified_complete"}
    acquired = [t for t in tracks if t.get("lyric_status") in acquired_states]
    verified = [t for t in tracks if t.get("lyric_status") in verified_states]
    instrumental_candidates = [t for t in tracks if t.get("instrumental_candidate")]
    confirmed_instrumental_states = {"confirmed", "confirmed_instrumental", "verified_instrumental"}
    confirmed_instrumentals = [
        t for t in tracks
        if t.get("instrumental_verification") in confirmed_instrumental_states
    ]
    unresolved_instrumentals = [
        t for t in instrumental_candidates
        if t.get("instrumental_verification") not in confirmed_instrumental_states
    ]
    for track in verified:
        # A verified label without a content hash and source is insufficient.
        digest = track.get("lyric_sha256", "")
        source = track.get("lyric_source")
        if not (isinstance(digest, str) and len(digest) == 64
                and all(c in "0123456789abcdef" for c in digest.lower())
                and isinstance(source, str) and source.strip()):
            issues.append(f"Verified lyric lacks hash/source attestation: {track['song_id']}")
    declared = boundary.get("main_corpus", {})
    checks = {
        "albums": len(albums),
        "track_records": len(tracks),
        "instrumental_candidates": len(instrumental_candidates),
        "candidate_lyrical_records": len(tracks) - len(instrumental_candidates),
        "lyrics_acquired": len(acquired),
    }
    for field, observed in checks.items():
        if declared.get(field) != observed:
            issues.append(f"Boundary mismatch for {field}: declared {declared.get(field)!r}, manifest {observed}")
    coverage = {
        **checks,
        "verified_lyrics_in_manifest": len(verified),
        "confirmed_instrumentals": len(confirmed_instrumentals),
        "unresolved_instrumental_candidates": len(unresolved_instrumentals),
        "release_years": [album["year"] for album in albums],
        "exact_release_dates_documented": sum(bool(a.get("release_date")) for a in albums),
        "credit_records_unresolved": sum(t.get("credits_status") != "verified" for t in tracks),
        "instrumental_candidates_are_not_confirmed_exclusions": bool(unresolved_instrumentals),
        "verification_scope": "Public manifest declarations only; lyric text was not read",
    }
    return traced(
        state, "audit_manifest", "issues_found" if issues else "metadata_consistent",
        {"albums": len(albums), "tracks": len(tracks), "lyrics_acquired": len(acquired),
         "verified_lyrics_in_manifest": len(verified), "issues": issues},
        coverage=coverage,
        cutoff_date=boundary["cutoff_date"],
        manifest_issues=issues,
        input_hashes={"albums.json": albums_hash, "release-boundary.json": boundary_hash},
    )


def audit_provider_readiness(state: WorkflowState) -> WorkflowState:
    inventory, inventory_hash = read_json("provider-inventory.json")
    probes, probes_hash = read_json("provider-probes.json")
    issues: list[str] = []
    readiness: list[dict[str, Any]] = []
    probe_rows = probes.get("results", [])
    if any(row.get("lyrics_sent") is not False for row in probe_rows):
        issues.append("At least one saved probe does not explicitly attest lyrics_sent=false")
    for configured in inventory.get("providers", []):
        name = configured["provider"]
        rows = [row for row in probe_rows if row.get("provider") == name]
        successes = [row for row in rows if row.get("success") is True]
        failures = [row for row in rows if row.get("success") is False]
        if successes:
            observed = "original_probe_succeeded_not_corpus_validated"
        elif failures:
            observed = "saved_probe_rejected_no_retry_performed"
        elif configured.get("lyrics_endpoint") is False:
            observed = "metadata_search_only_no_lyrics_endpoint"
        else:
            observed = "listing_only_inference_not_established"
        readiness.append({
            "provider": name,
            "configured_in_saved_inventory": bool(configured.get("configured")),
            "inventory_http_status": configured.get("http_status"),
            "listed_model_count": len(configured.get("models", [])),
            "observed_readiness": observed,
            "successful_original_probes": [
                {"model": row.get("model"), "returned_dimensions": row.get("returned_dimensions")}
                for row in successes
            ],
            "unsuccessful_original_probes": [
                {"model": row.get("model"), "http_status": row.get("http_status"),
                 "reused_saved_status": bool(row.get("reused_previous_status"))}
                for row in failures
            ],
            "corpus_processing_validated": False,
            "checked_live_in_this_run": False,
        })
    return traced(
        state, "audit_provider_readiness", "saved_evidence_audited",
        {"providers": len(readiness), "live_requests": 0,
         "scope": "Availability evidence only; not musical evidence", "issues": issues},
        provider_readiness=readiness,
        readiness_issues=issues,
        input_hashes={**state.get("input_hashes", {}),
                      "provider-inventory.json": inventory_hash,
                      "provider-probes.json": probes_hash},
    )


def gate_lyrics(state: WorkflowState) -> WorkflowState:
    coverage = state["coverage"]
    verified = coverage["verified_lyrics_in_manifest"]
    expected = coverage["track_records"] - coverage["confirmed_instrumentals"]
    if verified == 0:
        status = "needs_verified_lyrics"
        reason = "No verified lyric records: no semantic or narrative analysis may run"
    elif state.get("manifest_issues"):
        status = "needs_consistent_manifest"
        reason = "Resolve manifest inconsistencies or missing verification attestations"
    elif coverage["unresolved_instrumental_candidates"]:
        status = "needs_instrumental_eligibility_verification"
        reason = "Instrumental candidates are not confirmed exclusions"
    elif verified < expected:
        status = "needs_verified_lyrics"
        reason = "Verified lyric coverage is incomplete for the main comparison"
    else:
        status = "metadata_gate_passed_analysis_planned_only"
        reason = "Manifest attestations pass; actual corpus execution remains unimplemented"
    passed = status == "metadata_gate_passed_analysis_planned_only"
    return traced(
        state, "gate_lyrics", "pass_contract_only" if passed else "stop",
        {"reason": reason, "verified_lyrics_in_manifest": verified,
         "instrumental_candidates_unresolved": coverage["unresolved_instrumental_candidates"],
         "next": "analysis_planned" if passed else "END"},
        status=status,
        gate_passed=passed,
        blocked_analyses=list(PLANNED_ANALYSES),
        planned_analysis_contracts=list(PLANNED_ANALYSES),
        analysis_executed=False,
        analysis_implementation="not_implemented_contracts_only",
    )


def route_after_gate(state: WorkflowState) -> Literal["stop", "planned"]:
    return "planned" if state["gate_passed"] else "stop"


def analysis_planned(state: WorkflowState) -> WorkflowState:
    """Expose a future contract; do not simulate embeddings, labels or findings."""
    return traced(
        state, "analysis_planned", "no_analysis_implementation",
        {"planned_contract_count": len(PLANNED_ANALYSES),
         "executed_analysis_count": 0,
         "next": "END"},
        status="analysis_planned_not_implemented",
        analysis_executed=False,
    )


def build_workflow():
    """Compile the four-node graph; three nodes execute when lyric coverage is zero."""
    graph = StateGraph(WorkflowState)
    graph.add_node("audit_manifest", audit_manifest)
    graph.add_node("audit_provider_readiness", audit_provider_readiness)
    graph.add_node("gate_lyrics", gate_lyrics)
    graph.add_node("analysis_planned", analysis_planned)
    graph.add_edge(START, "audit_manifest")
    graph.add_edge("audit_manifest", "audit_provider_readiness")
    graph.add_edge("audit_provider_readiness", "gate_lyrics")
    graph.add_conditional_edges("gate_lyrics", route_after_gate,
                                {"stop": END, "planned": "analysis_planned"})
    graph.add_edge("analysis_planned", END)
    return graph.compile()


def run_dry_run() -> WorkflowState:
    initial: WorkflowState = {
        "mode": "dry_run_public_metadata_only",
        "trace": [],
        "executed_nodes": [],
        "analysis_executed": False,
        "lyric_text_read": False,
        "api_calls_made": 0,
    }
    result = build_workflow().invoke(initial)
    # Executable invariant: the current zero-lyrics corpus must not reach the
    # future contract node, let alone make up an analysis result.
    if result["coverage"]["verified_lyrics_in_manifest"] == 0:
        assert result["status"] == "needs_verified_lyrics"
        assert result["executed_nodes"] == [
            "audit_manifest", "audit_provider_readiness", "gate_lyrics"
        ]
        assert not result["analysis_executed"]
        assert result["blocked_analyses"] == PLANNED_ANALYSES
    assert not result["lyric_text_read"] and result["api_calls_made"] == 0
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Audit saved public metadata and serialize the actual gate trace")
    args = parser.parse_args()
    if not args.dry_run:
        parser.error("Only --dry-run is implemented; analysis stages are contracts, not a pipeline")
    result = run_dry_run()
    output = STUDY_DIR / "workflow-dry-run.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "coverage": result["coverage"],
                      "executed_nodes": result["executed_nodes"],
                      "analysis_executed": result["analysis_executed"],
                      "api_calls_made": result["api_calls_made"],
                      "output": output.name}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
