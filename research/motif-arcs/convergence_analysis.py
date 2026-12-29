"""Local, reproducible diagnostics of proximity and interpretive agreement.

Reads the frozen pilot and v2 extension. Makes no provider calls, does not read
credentials, and publishes no lyrics. Agreement is not narrative ground truth.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
PROVIDERS = ("openai", "anthropic")
POLICIES = ("dense_top2", "endpoints", "ordered_song")
FIELDS = ("relation", "voice", "event")
MOTIFS = ("autonomy", "bond", "control", "departure", "memory", "mortality", "shelter", "status")
ROLES = {"valued_goal", "obstacle", "threat", "means", "ambivalent"}


def read(relative):
    return json.loads((HERE / relative).read_text())


def ratio(n, d):
    return n / d if d else None


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def counts(values):
    return dict(sorted(Counter(values).items()))


def passes(row):
    return bool(row.get("validation", {}).get("valid") and row.get("target_binding_valid"))


def label(row, field):
    return (row.get("parsed") or {}).get(field)


def agreement(rows, cases):
    index = {(r["case_id"], r["policy"], r["provider"]): r for r in rows}
    summaries = []
    details = []
    for policy in POLICIES:
        for field in FIELDS:
            eligible = []
            raw = []
            for case in cases:
                pair = [index.get((case["case_id"], policy, p), {}) for p in PROVIDERS]
                labels = [label(r, field) for r in pair]
                usable = all(passes(r) for r in pair) and all(v is not None for v in labels)
                same = labels[0] == labels[1] if all(v is not None for v in labels) else None
                if same is not None:
                    raw.append(same)
                if usable:
                    eligible.append(same)
                details.append({"case_id": case["case_id"], "song_id": case["song_id"],
                                "policy": policy, "field": field,
                                "labels": dict(zip(PROVIDERS, labels)),
                                "both_pass_source_and_target_checks": usable,
                                "same_label": same})
            summaries.append({"policy": policy, "field": field,
                              "agreement_n": sum(eligible), "eligible_pairs": len(eligible),
                              "agreement_rate": ratio(sum(eligible), len(eligible)),
                              "raw_agreement_n": sum(raw), "raw_pairs": len(raw),
                              "eligible_confusion": counts(
                                  f'{d["labels"]["openai"]} | {d["labels"]["anthropic"]}'
                                  for d in details if d["policy"] == policy and d["field"] == field
                                  and d["both_pass_source_and_target_checks"])})
    transitions = []
    for case in cases:
        for provider in PROVIDERS:
            endpoint = index[(case["case_id"], "endpoints", provider)]
            full = index[(case["case_id"], "ordered_song", provider)]
            transitions.append({"case_id": case["case_id"], "song_id": case["song_id"],
                                "provider": provider,
                                "both_pass_source_and_target_checks": passes(endpoint) and passes(full),
                                "fields": {field: {"from": label(endpoint, field),
                                                   "to": label(full, field),
                                                   "changed": label(endpoint, field) != label(full, field)}
                                           for field in FIELDS}})
    transition_summary = {}
    for field in FIELDS:
        eligible = [t for t in transitions if t["both_pass_source_and_target_checks"]]
        transition_summary[field] = {
            "changed_n": sum(t["fields"][field]["changed"] for t in eligible),
            "eligible_cells": len(eligible),
            "transition_counts": counts(f'{t["fields"][field]["from"]} -> {t["fields"][field]["to"]}' for t in eligible),
            "changed_cells": [{"case_id": t["case_id"], "provider": t["provider"], **t["fields"][field]}
                              for t in eligible if t["fields"][field]["changed"]],
        }
    return {"summary": summaries, "by_case": details,
            "endpoints_to_ordered_transitions": transitions,
            "transition_summary": transition_summary}


def motif_diagnostics(votes, songs, albums):
    lyrical = [s for s in songs if not s.get("is_instrumental")]
    songmap = {s["song_id"]: s for s in lyrical}
    valid_ids = {s["song_id"]: set(s["block_ids"]) for s in lyrical}
    index = {(v["song_id"], v["provider"]): v for v in votes}
    selected = {}
    audit = []
    for song in lyrical:
        sid = song["song_id"]
        for provider in PROVIDERS:
            vote = index[(sid, provider)]
            motifs = (vote.get("parsed") or {}).get("motifs", [])
            retained = {}
            for ordinal, motif in enumerate(motifs):
                if not isinstance(motif, dict):
                    audit.append({"song_id": sid, "provider": provider, "ordinal": ordinal,
                                  "accepted": False, "reason": "motif_not_object"})
                    continue
                support = motif.get("support_ids")
                label_ok = motif.get("label") in MOTIFS
                address_ok = isinstance(support, list) and bool(support) and all(i in valid_ids[sid] for i in support)
                accepted = label_ok and address_ok
                audit.append({"song_id": sid, "provider": provider, "ordinal": ordinal,
                              "motif": motif.get("label"), "accepted": accepted,
                              "label_allowed": label_ok, "nonempty_same_song_addresses": address_ok,
                              "role_allowed": motif.get("role") in ROLES,
                              "full_annotation_schema_valid": vote.get("validation", {}).get("valid", False)})
                if accepted:
                    retained.setdefault(motif["label"], []).append({
                        "role": motif.get("role"), "role_allowed": motif.get("role") in ROLES,
                        "support_ids": sorted(set(support))})
            selected[(sid, provider)] = retained
    by_song = []
    for song in lyrical:
        sid = song["song_id"]
        a, b = (set(selected[(sid, p)]) for p in PROVIDERS)
        shared, union = a & b, a | b
        by_song.append({"song_id": sid, "title": song["title"], "album_id": song["album_id"],
                        "selections": {p: selected[(sid, p)] for p in PROVIDERS},
                        "intersection": sorted(shared), "union": sorted(union),
                        "openai_only": sorted(a - b), "anthropic_only": sorted(b - a),
                        "jaccard": ratio(len(shared), len(union)),
                        "full_annotation_schema_valid": {
                            p: index[(sid, p)].get("validation", {}).get("valid", False) for p in PROVIDERS}})
    by_album_motif = []
    for album in albums:
        songids = {s["song_id"] for s in lyrical if s["album_id"] == album["id"]}
        for motif in MOTIFS:
            a, b = ({sid for sid in songids if motif in selected[(sid, p)]} for p in PROVIDERS)
            by_album_motif.append({"album_id": album["id"], "motif": motif,
                                    "lyrical_tracks": len(songids),
                                    "selected_song_ids": {"openai": sorted(a), "anthropic": sorted(b)},
                                    "intersection_song_ids": sorted(a & b), "union_song_ids": sorted(a | b),
                                    "openai_only_song_ids": sorted(a - b), "anthropic_only_song_ids": sorted(b - a),
                                    "intersection_n": len(a & b), "union_n": len(a | b),
                                    "jaccard": ratio(len(a & b), len(a | b))})
    by_album = []
    for album in albums:
        subset = [s for s in by_song if s["album_id"] == album["id"]]
        inter = sum(len(s["intersection"]) for s in subset)
        union = sum(len(s["union"]) for s in subset)
        by_album.append({"album_id": album["id"], "lyrical_tracks": len(subset),
                         "shared_song_motif_decisions": inter, "union_song_motif_decisions": union,
                         "micro_jaccard": ratio(inter, union), "mean_song_jaccard": mean(s["jaccard"] for s in subset),
                         "identical_selection_song_ids": [s["song_id"] for s in subset if s["jaccard"] == 1],
                         "disjoint_selection_song_ids": [s["song_id"] for s in subset if s["jaccard"] == 0]})
    strict = [s for s in by_song if all(s["full_annotation_schema_valid"].values())]
    common = sum(len(s["intersection"]) for s in by_song)
    union = sum(len(s["union"]) for s in by_song)
    strict_common = sum(len(s["intersection"]) for s in strict)
    strict_union = sum(len(s["union"]) for s in strict)
    shared_roles = []
    for s in by_song:
        for motif in s["intersection"]:
            roles = {p: sorted({m["role"] for m in s["selections"][p][motif] if m["role_allowed"]}) for p in PROVIDERS}
            shared_roles.append({"song_id": s["song_id"], "album_id": s["album_id"], "motif": motif,
                                 "roles": roles, "same_role_sets": roles["openai"] == roles["anthropic"],
                                 "role_sets_nonempty": all(roles.values())})
    eligible_roles = [r for r in shared_roles if r["role_sets_nonempty"]]
    return {"measurement": "Two requested salient categories, from eight fixed motif labels; not topic modelling or motif prevalence.",
            "acceptance_rule": "Allowed motif label and nonempty block IDs all belonging to the same song. Other annotation errors do not remove this field-level observation.",
            "citation_scope": "Addresses are checked; support entailment and salience have no independent adjudication.",
            "nonselection_means": "Not selected among requested salient motifs; does not establish absence.",
            "summary": {"lyrical_songs": len(lyrical), "annotations": len(votes),
                        "fully_schema_valid_annotations": sum(v.get("validation", {}).get("valid", False) for v in votes),
                        "shared_song_motif_decisions": common, "union_song_motif_decisions": union,
                        "micro_jaccard": ratio(common, union), "mean_song_jaccard": mean(s["jaccard"] for s in by_song),
                        "identical_selection_song_ids": [s["song_id"] for s in by_song if s["jaccard"] == 1],
                        "disjoint_selection_song_ids": [s["song_id"] for s in by_song if s["jaccard"] == 0],
                        "both_full_schema_valid_songs": len(strict),
                        "strict_pair_sensitivity_micro_jaccard": ratio(strict_common, strict_union),
                        "shared_motif_role_set_agreement_n": sum(r["same_role_sets"] for r in eligible_roles),
                        "shared_motif_role_set_eligible_n": len(eligible_roles)},
            "by_song": by_song, "by_album": by_album, "by_album_motif": by_album_motif,
            "shared_motif_roles": shared_roles, "field_acceptance_audit": audit}


def geometry_diagnostics(analysis, cases, songs, readings):
    songmap = {s["song_id"]: s for s in songs}
    index = {(r["case_id"], r["policy"], r["provider"]): r for r in readings}
    casemap = {c["case_id"]: c for c in cases}
    profiles = []
    for g in analysis["geometry"]:
        case = casemap[g["case_id"]]
        ids = g["block_ids"]
        first, final = ids.index(case["first"]), ids.index(case["return"])
        profile = g["self_similarity"][first]
        comparator = [v for i, v in enumerate(profile) if i != first]
        endpoint = profile[final]
        profiles.append({"case_id": case["case_id"], "song_id": case["song_id"],
                         "title": songmap[case["song_id"]]["title"],
                         "album_id": songmap[case["song_id"]]["album_id"], "model": g["model"],
                         "first_id": case["first"], "return_id": case["return"],
                         "first_index": first, "return_index": final,
                         "block_ids": ids, "block_positions": [int(i.split(":B")[1]) for i in ids],
                         "cosine_to_first_target": profile,
                         "endpoint_cosine": endpoint,
                         "endpoint_rank_desc_excluding_self_min": 1 + sum(v > endpoint + 1e-12 for v in comparator),
                         "comparison_blocks_excluding_self": len(comparator),
                         "nonself_cosine_min": min(comparator), "nonself_cosine_max": max(comparator),
                         "target_interval_block_ids": ids[first:final+1],
                         "all_retained_block_relation_labels": {p: label(index[(case["case_id"], "ordered_song", p)], "relation") for p in PROVIDERS},
                         "all_retained_block_voice_labels": {p: label(index[(case["case_id"], "ordered_song", p)], "voice") for p in PROVIDERS}})
        assert abs(endpoint - g["endpoint_cosine"]) < 1e-6
        assert all(-1.00001 <= v <= 1.00001 for v in profile)
    separability = []
    for model in ("small", "large"):
        matched = [p for p in profiles if p["model"] == model and len(set(p["all_retained_block_relation_labels"].values())) == 1]
        groups = defaultdict(list)
        for p in matched:
            groups[next(iter(p["all_retained_block_relation_labels"].values()))].append(p)
        values = {k: [p["endpoint_cosine"] for p in v] for k, v in groups.items()}
        stable, changed = values.get("stable", []), values.get("recontextualized", [])
        comparisons = [(s, c) for s in stable for c in changed]
        # Descriptive concordance, not a classifier evaluation: these labels are model outputs on selected cases.
        higher_changed = sum(c > s for s, c in comparisons)
        ties = sum(abs(c - s) < 1e-12 for s, c in comparisons)
        separability.append({"model": model, "label_source": "Both readers' ordered_song relation labels; no gold labels",
                             "groups": {k: {"n": len(v), "min": min(v), "max": max(v), "mean": mean(v)} for k, v in values.items()},
                             "recontextualized_higher_cosine_than_stable_pairs": higher_changed,
                             "all_cross_label_pairs": len(comparisons),
                             "descriptive_concordance": ratio(higher_changed + .5 * ties, len(comparisons)),
                             "monotone_increasing_threshold_separates_observed_groups": bool(stable and changed and min(changed) > max(stable)),
                             "monotone_decreasing_threshold_separates_observed_groups": bool(stable and changed and max(changed) < min(stable))})
    return {"reference": "Each point is cosine(block, designated earlier target) in the original embedding space.",
            "not_measured": "Stance convergence, validity, causal transition, musical repetition, or model quality.",
            "axis": "Presentation order of fixed six-retained-line blocks; not musical sections or event time. Some one-word lines were filtered out upstream.",
            "model_scale": "Small and large cosine scales are not calibrated to a shared semantic-change probability.",
            "profiles": profiles, "descriptive_label_separability": separability}


def event_diagnostic(agreement_data):
    rows = [r for r in agreement_data["by_case"] if r["field"] == "event" and r["policy"] in ("endpoints", "ordered_song")]
    return {"status": "Measurement-design diagnosis; no new adjudication and no source relabelling.",
            "problem": "A single event enum mixes temporal placement, factual commitment, discourse embedding, absence and uncertainty. Its labels can describe different aspects of the same passage, while one cell can contain multiple propositions.",
            "nonexclusive_examples": [
                {"labels": ["actual", "recalled"], "why": "An occurrence may be represented as having happened and be narrated retrospectively."},
                {"labels": ["quoted", "hypothetical"], "why": "A reported utterance can contain a hypothetical or promised future."},
                {"labels": ["quoted", "actual"], "why": "An utterance may be represented as having occurred without making its quoted proposition true."}],
            "proposed_multiaxis_schema": {
                "unit": "One proposition, with speaker_id, source_block_ids and textual span offsets before aggregation.",
                "temporal_reference": ["past", "present", "future", "atemporal", "unclear"],
                "commitment": ["asserted_occurrence", "desired", "hypothetical", "promised", "denied", "unclear"],
                "discourse_embedding": ["direct_speaker", "reported_speech", "recollection", "dream_or_imagination", "unclear"],
                "speaker_alignment": ["same_role", "different_roles", "unclear"],
                "limits": "These axes are a proposed replacement for a future experiment, not retrospectively measured results."},
            "observed_case_labels": rows,
            "interpretation_limit": "Low agreement identifies a fragile field, but cannot by itself distinguish ambiguity, prompt inadequacy and reading errors."}


def main():
    sources = ["results/extension-v2-analysis.json", "results/extension-v2-readings.json", "results/votes.json", "results/songs.json", "extension-cases.json", "albums.json"]
    loaded = {s: read(s) for s in sources}
    analysis, readings = loaded[sources[0]], loaded[sources[1]]
    votes, songs, cases, albums = (loaded[s] for s in sources[2:])
    agr = agreement(readings, cases)
    motifs = motif_diagnostics(votes, songs, albums)
    geometry = geometry_diagnostics(analysis, cases, songs, readings)
    result = {
        "status": "Exploratory local reanalysis of frozen observations; no new provider calls.",
        "analysis_date_local": "2026-10-16",
        "provenance": {"script": "research/motif-arcs/convergence_analysis.py",
                       "source_sha256": {s: hashlib.sha256((HERE / s).read_bytes()).hexdigest() for s in sources},
                       "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       "source_counts": {"songs_including_instrumental": len(songs), "votes": len(votes), "selected_return_cases": len(cases), "extension_v2_cells": len(readings)},
                       "provider_models": {p: sorted({r.get("model", "unknown") for r in readings if r["provider"] == p}) for p in PROVIDERS}},
        "definitions": {
            "semantic_proximity": "Cosine similarity between embedding vectors; no proposition or stance polarity is encoded in this operational definition.",
            "reader_agreement": "Exact categorical equality between two model readings of the same supplied condition; not interpretive truth.",
            "motif_coselection": "Both readers select the same fixed salient motif for the same song with same-song source addresses.",
            "stance_convergence": "Not established by the existing labels: would require source-bound propositions, comparable targets, speaker roles and directional relations.",
            "divergence": "Always qualify its object: geometric separation, model-label disagreement, and opposition between voices are different measurements."},
        "agreement": agr,
        "motif_coselection": motifs,
        "embedding_trajectories": geometry,
        "event_schema_diagnostic": event_diagnostic(agr),
        "findings": {
            "readers_with_all_blocks": {r["field"]: {"agreement_n": r["agreement_n"], "eligible_pairs": r["eligible_pairs"]} for r in agr["summary"] if r["policy"] == "ordered_song"},
            "policy_relation_changes": agr["transition_summary"]["relation"],
            "motif_coselection_summary": motifs["summary"],
            "same_topic_role_caution": "Shared motif selection does not entail shared role assignment; role-set agreement is computed only on the mutually selected motifs.",
            "geometry_counterexample": {p["case_id"]: {p2["model"]: p2["endpoint_cosine"] for p2 in geometry["profiles"] if p2["case_id"] == p["case_id"]} for p in geometry["profiles"] if p["model"] == "small"},
            "no_cosine_threshold_separates_observed_consensus_labels": all(not r["monotone_increasing_threshold_separates_observed_groups"] and not r["monotone_decreasing_threshold_separates_observed_groups"] for r in geometry["descriptive_label_separability"]),
        },
        "limits": [
            "Eight cases were selected after the pilot; there is no representative sampling, independent gold standard, or artist ranking.",
            "Two model readers are not two human annotators or independent stochastic replications.",
            "Ordered-song evidence contains more text than endpoint-only evidence; the policies do not isolate a pure ordering or bridging effect.",
            "The motif task requests two salient categories, uses a fixed taxonomy, and accepts some field-level observations from globally invalid annotations.",
            "Source-address and target-binding checks do not measure source entailment.",
            "Embedding profiles track fixed filtered blocks and whole-block similarities; they do not isolate negation, speaker change, or musical sections.",
            "Repeated positions and overlapping blocks are dependent observations; no significance tests or confidence intervals are claimed.",
        ],
    }
    assert len(agr["endpoints_to_ordered_transitions"]) == 16
    assert len(motifs["by_song"]) == 53
    assert len(geometry["profiles"]) == 16
    dest = OUT / "convergence-analysis.json"
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(dest.relative_to(HERE)), "findings": result["findings"],
                      "agreement_summary": agr["summary"], "album_motif_agreement": motifs["by_album"],
                      "label_separability": geometry["descriptive_label_separability"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
