"""Research audit compilation and rendering for dataset builds.

Every number in the audit is measured from the verified inputs, the work store
or the exported files. Rule-based warnings and documented method limitations
are kept in separate sections so that measurements, assumptions and
recommendations are not conflated.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import fmean, median
from typing import TYPE_CHECKING, Any

from kurdish_nlp.langid.acquisition.licenses import LICENSE_RIGHTS, LicenseId
from kurdish_nlp.langid.build.config import SPLIT_ORDER
from kurdish_nlp.langid.build.textkeys import length_bucket

if TYPE_CHECKING:
    from kurdish_nlp.langid.build.builder import DatasetBuilder

EXCLUDED, DUPLICATE = 1, 2
SIZE_BUCKETS = (
    (1, "1"),
    (2, "2"),
    (5, "3-5"),
    (10, "6-10"),
    (50, "11-50"),
    (100, "51-100"),
    (1000, "101-1000"),
)

LIMITATIONS = (
    (
        "Labels are unreviewed source labels (Tatoeba language codes, PARME corpus "
        "membership, Wikipedia edition membership). No human adjudication has been "
        "applied in this version."
    ),
    (
        "Exact and loose duplicate detection is complete for the stated keys. The loose "
        "key folds NFKC compatibility forms, case, punctuation, ZWNJ/ZWJ and tatweel "
        "only; it never folds Arabic/Persian/Kurdish letter variants, so orthographic "
        "variants that differ by letter are treated as distinct texts."
    ),
    (
        "Near-duplicate detection is an exact character 5-gram Jaccard similarity join "
        "over the sampled pool only. Candidate generation has no false negatives for that "
        "definition, but it does not detect paraphrases, re-ordered or partially "
        "overlapping texts below the threshold, transliterations, or translations. "
        "Records outside the sampled pool were not compared with each other because they "
        "are not exported."
    ),
    (
        "Absence of detected near-duplicates is not proof of zero leakage: similarity "
        "below the threshold, semantic overlap and shared named entities can still "
        "connect splits."
    ),
    (
        "Sentence containment uses the Wikimedia extractor's punctuation-based boundary "
        "rule and a minimum sentence length; sentences without terminal punctuation are "
        "not split."
    ),
    (
        "Benchmark protection compares every candidate with every protected UD sentence "
        "(exact, loose, sentence containment, 5-gram Jaccard and containment). It cannot "
        "detect paraphrased or translated benchmark content. Sentence containment only "
        "counts shared sentences of at least the configured token length, so one-word "
        "interjections do not link unrelated texts. On short texts the Jaccard layer is "
        "deliberately conservative: minimal pairs that differ by one word or affix can "
        "match and are quarantined rather than kept, so quarantine counts are an upper "
        "bound on true benchmark overlap."
    ),
    (
        "Giant translation components grow by transitive closure over duplicate and "
        "sentence-containment links; the resulting group can absorb records from other "
        "sources (reported under largest groups)."
    ),
    (
        "Giant translation components are kept whole in train and subsampled at each "
        "class's own sampling rate. Their records never appear in dev/test, so train and "
        "evaluation splits do not share the giant component's (highly translated, mostly "
        "short) sentence population."
    ),
    (
        "Split assignment is a deterministic greedy heuristic; realized ratios per "
        "stratum deviate from targets where groups are large relative to a stratum. "
        "Deviations are reported."
    ),
    (
        "Contributors and translators can span splits. Splits are group-disjoint, not "
        "contributor-disjoint, so contributor idiolect can be shared between train and "
        "test."
    ),
    (
        "Domains are confounded with labels: translated prompts occur only in sdh "
        "(PARME), and encyclopedic prose is a much larger share of ckb and kmr than of "
        "ar, fa, tr and en. The available Kurdish data makes perfect domain balancing "
        "impossible."
    ),
    (
        "Script is confounded with orthography: every sdh training record is Arabic "
        "script, while the protected UD Garrusi benchmark is Latin script."
    ),
    (
        "The licensing gate is an engineering safeguard, not legal advice; attribution "
        "and share-alike obligations must be reviewed before redistribution."
    ),
)


def _counter(rows: Any) -> dict[str, int]:
    return dict(sorted(Counter(rows).items()))


def _nested(rows: Any) -> dict[str, dict[str, int]]:
    result: dict[str, Counter[str]] = defaultdict(Counter)
    for outer, inner in rows:
        result[outer][inner] += 1
    return {key: dict(sorted(value.items())) for key, value in sorted(result.items())}


def _summary(values: list[int]) -> dict[str, float]:
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "min": min(values),
        "median": float(median(values)),
        "mean": round(fmean(values), 3),
        "max": max(values),
    }


def _size_bucket(size: int) -> str:
    for upper, name in SIZE_BUCKETS:
        if size <= upper:
            return name
    return ">1000"


def compile_audit(builder: DatasetBuilder) -> dict[str, Any]:
    config = builder.config
    store = builder.store
    assert store is not None
    stats = builder.stats
    attributes = builder.attributes
    split_of = builder.split_of
    final = sorted(split_of)

    # 1. Original source counts --------------------------------------------
    by_source: dict[str, dict[str, Any]] = {}
    for family, source_id, label, count in store.query(
        "SELECT family, source_id, label, COUNT(*) FROM records GROUP BY 1, 2, 3 ORDER BY 1, 2, 3"
    ):
        entry = by_source.setdefault(family, {"by_source_id_label": {}, "records": 0})
        entry["by_source_id_label"].setdefault(source_id, {})[label] = count
        entry["records"] += count
    for source in builder.sources:
        audit = source.importer_audit
        by_source[source.family].update(
            {
                "manifests": {
                    source_id: {
                        "source_version": manifest.source_version,
                        "license": manifest.license.identifier.value,
                        "provenance_status": manifest.provenance_status.value,
                    }
                    for source_id, manifest in sorted(source.manifests.items())
                },
                "acquisition": source.acquisition,
                "canonical_sha256": source.config.canonical.sha256,
                "provenance_sha256": source.config.provenance.sha256,
                "importer_accepted": audit.get(
                    "accepted_records", audit.get("segments_accepted")
                ),
            }
        )
    input_by_label = _counter(
        row[0] for row in store.query("SELECT label FROM records")
    )

    # 2. License eligibility -------------------------------------------------
    policy_warnings = {
        source_id: {
            role: sorted(item["code"] for item in decision["warnings"])
            for role, decision in roles.items()
        }
        for source in builder.sources
        for source_id, roles in sorted(source.policy.items())
    }
    final_licenses = _nested((attributes[o][6], split_of[o]) for o in final)
    obligations = {}
    notes = defaultdict(set)
    for source in builder.sources:
        for manifest in source.manifests.values():
            notes[manifest.license.identifier.value].update(manifest.license.notes)
    for license_id in sorted({attributes[o][6] for o in final}):
        commercial, redistribution, derivatives, attribution, share_alike = (
            LICENSE_RIGHTS[LicenseId(license_id)]
        )
        obligations[license_id] = {
            "records": sum(final_licenses[license_id].values()),
            "commercial_use": commercial.value,
            "redistribution": redistribution.value,
            "derivatives": derivatives.value,
            "attribution_required": attribution,
            "share_alike_required": share_alike,
            "source_notes": sorted(notes.get(license_id, ())),
        }
    input_licenses: dict[str, dict[str, int]] = {}
    for source_id, license_id, count in store.query(
        "SELECT source_id, license, COUNT(*) FROM records GROUP BY 1, 2 ORDER BY 1, 2"
    ):
        input_licenses.setdefault(source_id, {})[license_id] = count

    # 3. Rejections ----------------------------------------------------------
    excluded_attr = store.rows_for(builder.excluded, ("label", "source_id"))
    reason_rows = [
        (reason, excluded_attr[o][0], excluded_attr[o][1])
        for o in builder.excluded
        for reason in builder.reasons[o]
    ]
    duplicates = [o for o, value in enumerate(builder.status) if value == DUPLICATE]
    duplicate_attr = store.rows_for(duplicates, ("label", "source_id"))
    upstream = {}
    for source in builder.sources:
        audit = source.importer_audit
        upstream[source.family] = {
            key: audit[key]
            for key in ("rejection_counts", "rejected_counts", "pages")
            if key in audit
        }

    # 4/6/7. Duplicates, ambiguity, cross-source overlap ---------------------
    cross_source = Counter()
    split_conflicts = Counter()
    for cluster in builder.clusters:
        families = "+".join(cluster["families"])
        if len(cluster["families"]) > 1:
            cross_source[f"{cluster['kind']}:{families}"] += 1
        if len({member["source_split"] for member in cluster["members"]}) > 1:
            split_conflicts[cluster["kind"]] += 1
    ambiguity_pairs = Counter(
        "+".join(cluster["labels"]) for cluster in builder.ambiguous_clusters
    )

    # 8. Benchmark protection --------------------------------------------------
    guard = builder.guard
    assert guard is not None
    strict = {entry.record_id: entry.strict_external for entry in guard.entries}
    match_types = Counter()
    matched_benchmark = set()
    quarantined_records = []
    for record_id, matches in sorted(builder.benchmark_match_rows.items()):
        for match in matches:
            match_types[match["match_type"]] += 1
            matched_benchmark.add(match["benchmark_record_id"])
        quarantined_records.append(
            {
                "record_id": record_id,
                "matches": [
                    {
                        **match,
                        "benchmark_strict_external": strict.get(
                            match["benchmark_record_id"]
                        ),
                    }
                    for match in matches
                ],
            }
        )
    benchmark_by_source = _counter(
        excluded_attr[o][1]
        for o in builder.excluded
        if "benchmark_overlap" in builder.reasons[o]
    )

    # 9/10. Groups ----------------------------------------------------------------
    sizes = builder.eligible_group_sizes
    base_sizes = [size for size in sizes if size]
    top_roots = sorted(range(len(sizes)), key=lambda root: (-sizes[root], root))[:10]
    top_members: dict[int, list[int]] = defaultdict(list)
    wanted = set(top_roots)
    for ord_, root in enumerate(builder.base_roots):
        if root in wanted and builder.status[ord_] == 0:
            top_members[root].append(ord_)
    member_attr = store.rows_for(
        [o for members in top_members.values() for o in members],
        ("label", "family", "doc"),
    )
    root_ids = store.rows_for(top_roots, ("record_id",))
    largest = []
    for root in top_roots:
        if not sizes[root]:
            continue
        members = top_members[root]
        largest.append(
            {
                "root_record_id": root_ids[root][0],
                "eligible_records": sizes[root],
                "by_label": _counter(member_attr[o][0] for o in members),
                "by_family": _counter(member_attr[o][1] for o in members),
                "source_documents": len({member_attr[o][2] for o in members}),
                "giant": root in builder.giant_roots,
                "selected_by_label": _counter(
                    member_attr[o][0] for o in members if builder.selected[o]
                ),
            }
        )
    multi_label_groups = store.connection.execute(
        "SELECT COUNT(*) FROM (SELECT g.root FROM base_groups g JOIN records r ON r.ord = g.ord"
        " WHERE g.status = 0 GROUP BY g.root HAVING COUNT(DISTINCT r.label) > 1)"
    ).fetchone()[0]
    multi_source_groups = store.connection.execute(
        "SELECT COUNT(*) FROM (SELECT g.root FROM base_groups g JOIN records r ON r.ord = g.ord"
        " WHERE g.status = 0 GROUP BY g.root HAVING COUNT(DISTINCT r.family) > 1)"
    ).fetchone()[0]
    final_sizes = [len(members) for members in builder.group_members.values()]
    final_multi_label = sum(
        len({attributes[o][1] for o in members}) > 1
        for members in builder.group_members.values()
    )
    final_multi_source = sum(
        len({attributes[o][4] for o in members}) > 1
        for members in builder.group_members.values()
    )
    near_unions = stats["near_duplicates"]["counts"]

    # 12-16. Final distributions ----------------------------------------------
    by_label_split = {
        label: {split: 0 for split in SPLIT_ORDER} for label in config.labels
    }
    for o in final:
        by_label_split[attributes[o][1]][split_of[o]] += 1
    for counts in by_label_split.values():
        counts["total"] = sum(counts[s] for s in SPLIT_ORDER)
    by_split = {
        split: sum(by_label_split[label][split] for label in config.labels)
        for split in SPLIT_ORDER
    }
    source_split = defaultdict(lambda: defaultdict(Counter))
    domain_split = defaultdict(lambda: defaultdict(Counter))
    script_split = defaultdict(lambda: defaultdict(Counter))
    length_split = defaultdict(lambda: defaultdict(Counter))
    chars = defaultdict(lambda: defaultdict(list))
    tokens = defaultdict(lambda: defaultdict(list))
    for o in final:
        attr = attributes[o]
        label, split = attr[1], split_of[o]
        source_split[label][attr[2]][split] += 1
        domain_split[label][attr[5]][split] += 1
        script_split[label][attr[10]][split] += 1
        length_split[label][length_bucket(attr[12])][split] += 1
        chars[label][split].append(attr[11])
        tokens[label][split].append(attr[12])

    def freeze(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: freeze(item) for key, item in sorted(value.items())}
        return value

    top_source_share = {}
    for label in config.labels:
        counts = Counter(
            {
                source: sum(splits.values())
                for source, splits in source_split[label].items()
            }
        )
        total = sum(counts.values())
        if total:
            source, count = counts.most_common(1)[0]
            top_source_share[label] = {
                "source_id": source,
                "share": round(count / total, 4),
            }
    domain_share = {}
    for label in config.labels:
        counts = Counter(
            {
                domain: sum(splits.values())
                for domain, splits in domain_split[label].items()
            }
        )
        total = sum(counts.values())
        domain_share[label] = (
            {
                domain: round(count / total, 4)
                for domain, count in sorted(counts.items())
            }
            if total
            else {}
        )

    # Source split reconciliation -----------------------------------------------
    transitions = defaultdict(Counter)
    for o in final:
        transitions[attributes[o][4]][f"{attributes[o][8]}->{split_of[o]}"] += 1
    conflicting_groups = sum(
        len({attributes[o][8] for o in members}) > 1
        for members in builder.group_members.values()
    )
    changed = sum(attributes[o][8] != split_of[o] for o in final)
    parme_original = _nested(
        (attributes[o][19] or "-", split_of[o])
        for o in final
        if attributes[o][4] == "parme"
    )

    # 17. Contributors -------------------------------------------------------------
    contributors_final = {}
    for label in config.labels:
        names = Counter(
            attributes[o][9]
            for o in final
            if attributes[o][1] == label and attributes[o][9]
        )
        missing = sum(
            1 for o in final if attributes[o][1] == label and not attributes[o][9]
        )
        total = sum(names.values()) + missing
        contributors_final[label] = {
            "records_with_contributor": sum(names.values()),
            "records_without_contributor": missing,
            "distinct_contributors": len(names),
            "top": [
                {
                    "contributor": name,
                    "records": count,
                    "share_of_label": round(count / total, 4),
                }
                for name, count in names.most_common(5)
            ]
            if total
            else [],
        }
    pool_contributors = {}
    for label, source_id, name, count in store.query(
        "SELECT r.label, r.source_id, r.contributor, COUNT(*) FROM records r JOIN base_groups g ON g.ord = r.ord"
        " WHERE g.status = 0 AND r.contributor IS NOT NULL GROUP BY 1, 2, 3"
    ):
        entry = pool_contributors.setdefault(
            f"{label}|{source_id}", {"records": 0, "distinct": 0, "top": None}
        )
        entry["records"] += count
        entry["distinct"] += 1
        if entry["top"] is None or (count, name) > (entry["top"][1], entry["top"][0]):
            entry["top"] = (name, count)
    pool_contributors = {
        key: {
            "records_with_contributor": value["records"],
            "distinct_contributors": value["distinct"],
            "top_contributor": value["top"][0],
            "top_share": round(value["top"][1] / value["records"], 4),
        }
        for key, value in sorted(pool_contributors.items())
    }
    sdh = [o for o in final if attributes[o][1] == "sdh"]
    southern = {
        "final_by_source_split": freeze(source_split["sdh"]),
        "parme_variety_by_split": _nested(
            (attributes[o][3] or "-", split_of[o])
            for o in sdh
            if attributes[o][4] == "parme"
        ),
        "parme_translator_by_split": _nested(
            (attributes[o][9] or "-", split_of[o])
            for o in sdh
            if attributes[o][4] == "parme"
        ),
        "script_by_source": _nested((attributes[o][2], attributes[o][10]) for o in sdh),
        "eligible_pool_variety": {
            variety or "-": count
            for variety, count in store.query(
                "SELECT r.variety, COUNT(*) FROM records r JOIN base_groups g ON g.ord = r.ord"
                " WHERE g.status = 0 AND r.label = 'sdh' GROUP BY 1 ORDER BY 1"
            )
        },
        "input_variety": {
            variety or "-": count
            for variety, count in store.query(
                "SELECT variety, COUNT(*) FROM records WHERE label = 'sdh' GROUP BY 1 ORDER BY 1"
            )
        },
        "variety_policy": {
            label: sorted(values)
            for label, values in sorted(config.admitted_varieties.items())
        },
    }

    # 18. Risks ---------------------------------------------------------------------
    risks = []
    for label, item in top_source_share.items():
        if item["share"] >= 0.8:
            risks.append({"code": "source_dominance", "label": label, **item})
    for label, item in contributors_final.items():
        for top in item["top"][:1]:
            if top["share_of_label"] >= 0.25:
                risks.append({"code": "contributor_dominance", "label": label, **top})
    domains_by_label = defaultdict(set)
    for o in final:
        domains_by_label[attributes[o][5]].add(attributes[o][1])
    for domain, labels in sorted(domains_by_label.items()):
        if len(labels) == 1:
            risks.append(
                {
                    "code": "domain_exclusive_to_label",
                    "domain": domain,
                    "label": next(iter(labels)),
                }
            )
    totals = {label: by_label_split[label]["total"] for label in config.labels}
    largest_class = max(totals.values())
    for label, total in totals.items():
        if total < 0.6 * largest_class:
            risks.append(
                {
                    "code": "class_imbalance",
                    "label": label,
                    "records": total,
                    "largest_class_records": largest_class,
                }
            )
    for label in config.labels:
        scripts = Counter(
            {
                script: sum(splits.values())
                for script, splits in script_split[label].items()
            }
        )
        if scripts and len(scripts) == 1:
            risks.append(
                {
                    "code": "single_script_label",
                    "label": label,
                    "script": next(iter(scripts)),
                }
            )
    if builder.forced_roots:
        risks.append(
            {
                "code": "giant_group_train_only",
                "groups": len(builder.forced_roots),
                "records": sum(
                    len(builder.group_members[root]) for root in builder.forced_roots
                ),
            }
        )
    flagged = sum(1 for o in final if attributes[o][13] or builder.review_flags.get(o))
    risks.append(
        {
            "code": "unreviewed_labels",
            "records": len(final),
            "flagged_for_review": flagged,
        }
    )

    sampling = stats["sampling"]
    pre_sampling = {
        label: sampling[label]["eligible_by_source"] for label in config.labels
    }
    post_sampling = {
        label: sampling[label]["selected_by_source"] for label in config.labels
    }
    return {
        "audit_schema_version": 1,
        "dataset": config.dataset_name,
        "dataset_version": config.dataset_version,
        "config_sha256": config.sha256,
        "evidence_note": (
            "Counts are measurements over the verified inputs and exported files. 'risks' are "
            "rule-based warnings computed from those measurements; 'limitations' are documented "
            "properties of the methods. Neither is an expert linguistic judgement."
        ),
        "sources": {
            "by_family": by_source,
            "input_by_label": input_by_label,
            "input_lines": stats["input_line_counts"],
        },
        "licensing": {
            "profile": config.profile.value,
            "required_roles": [role.value for role in config.required_roles],
            "policy_warnings": policy_warnings,
            "input_records_by_source_license": input_licenses,
            "final_by_license_split": final_licenses,
            "obligations": obligations,
            "note": "Engineering policy gate only; not a legal determination.",
        },
        "rejections": {
            "builder_exclusions_by_reason": _counter(
                reason for reason, _, _ in reason_rows
            ),
            "builder_exclusions_by_reason_label": _nested(
                (reason, label) for reason, label, _ in reason_rows
            ),
            "builder_exclusions_by_reason_source": _nested(
                (reason, source) for reason, _, source in reason_rows
            ),
            "duplicates_removed_by_label": _counter(
                duplicate_attr[o][0] for o in duplicates
            ),
            "duplicates_removed_by_source": _counter(
                duplicate_attr[o][1] for o in duplicates
            ),
            "upstream_importer_rejections": upstream,
        },
        "deduplication": {
            "exact_key": "normalize_text_v1",
            "loose_key": "nfkc_casefold_alnum_v1",
            "counts": stats["deduplication"],
            "cross_source_clusters": _counter(cross_source.elements()),
            "clusters_with_conflicting_source_splits": dict(
                sorted(split_conflicts.items())
            ),
            "sentence_containment": stats["containment"],
        },
        "near_duplicates": stats["near_duplicates"],
        "cross_label_ambiguity": {
            "clusters": len(builder.ambiguous_clusters),
            "records": sum(
                len(cluster["members"]) for cluster in builder.ambiguous_clusters
            ),
            "by_label_set": dict(sorted(ambiguity_pairs.items())),
            "policy": "excluded from supervised data; preserved in ambiguous.jsonl",
        },
        "benchmark_protection": {
            "matching": config.raw["benchmark_protection"]["matching"],
            "benchmarks": builder.benchmark_summaries,
            "denied_source_ids": sorted(config.denied_source_ids),
            "denied_path_prefixes": list(config.denied_path_prefixes),
            "summary": {
                "candidates_screened": sum(stats["input_line_counts"].values()),
                "quarantined_records": len(builder.benchmark_match_rows),
                "quarantined_by_source": benchmark_by_source,
                "match_types": dict(sorted(match_types.items())),
                "benchmark_records_matched": len(matched_benchmark),
                "matched_benchmark_records_in_strict_slice": sum(
                    bool(strict.get(item)) for item in matched_benchmark
                ),
                "final_output_recheck_matches": stats["validation"][
                    "benchmark_recheck_matches"
                ],
            },
            "quarantined": quarantined_records,
        },
        "groups": {
            "edges": "source document; exact/loose duplicate cluster; sentence containment; near-duplicate (sampled pool)",
            "base_union_operations": stats["base_union_edges"],
            "near_duplicate_union_inputs": near_unions,
            "eligible_base_groups": len(base_sizes),
            "eligible_base_group_size_distribution": _counter(
                _size_bucket(size) for size in base_sizes
            ),
            "multi_label_base_groups": multi_label_groups,
            "multi_source_base_groups": multi_source_groups,
            "largest_base_groups": largest,
            "giant_group_min_records": config.giant_group_min_records,
            "giant_groups": len(builder.giant_roots),
            "final_groups": len(final_sizes),
            "final_group_size_distribution": _counter(
                _size_bucket(size) for size in final_sizes
            ),
            "final_group_size_summary": _summary(final_sizes),
            "final_multi_label_groups": final_multi_label,
            "final_multi_source_groups": final_multi_source,
            "forced_train_groups": len(builder.forced_roots),
        },
        "sampling": {
            "per_label": sampling,
            "pre_sampling_eligible": pre_sampling,
            "post_sampling_selected": post_sampling,
            "method_counts": _counter(builder.selection_method[o] for o in final),
        },
        "final_distribution": {
            "by_label_split": by_label_split,
            "by_split": by_split,
            "total": sum(by_split.values()),
        },
        "splits": {
            "target_ratios": {
                split: float(value) for split, value in config.split_ratios.items()
            },
            "realized_by_label": {
                label: {
                    split: round(
                        by_label_split[label][split] / by_label_split[label]["total"], 4
                    )
                    for split in SPLIT_ORDER
                }
                for label in config.labels
                if by_label_split[label]["total"]
            },
            "strata": stats["splits"]["strata"],
            "source_split_transitions": {
                family: dict(sorted(value.items()))
                for family, value in sorted(transitions.items())
            },
            "records_whose_split_changed_from_source_export": changed,
            "final_groups_with_conflicting_source_splits": conflicting_groups,
            "parme_upstream_split_by_final_split": parme_original,
        },
        "source_domain_distribution": {
            "by_label_source_split": freeze(source_split),
            "by_label_domain_split": freeze(domain_split),
            "top_source_share": top_source_share,
            "domain_share": domain_share,
        },
        "script_distribution": freeze(script_split),
        "length_distribution": {
            "buckets_by_label_split": freeze(length_split),
            "characters": {
                label: {split: _summary(values) for split, values in sorted(by.items())}
                for label, by in sorted(chars.items())
            },
            "tokens": {
                label: {split: _summary(values) for split, values in sorted(by.items())}
                for label, by in sorted(tokens.items())
            },
        },
        "contributors": {
            "final_by_label": contributors_final,
            "eligible_pool_by_label_source": pool_contributors,
            "semantics": {
                source.family: source.config.contributor_field
                or "not used (no authorship semantics)"
                for source in builder.sources
            },
        },
        "southern_kurdish": southern,
        "risks": risks,
        "review": {
            "status": "unreviewed" if not builder.reviews else "partially_reviewed",
            **stats["review"],
            "records_flagged_for_review": flagged,
            "queue_file": "review_queue.jsonl",
        },
        "validation": stats["validation"],
        "reproducibility": {
            "record_order": "byte-wise record ID order; ord = rank, independent of input order",
            "group_roots": "minimum ord per union-find component",
            "random_keys": "BLAKE2b/SHA-256 of the configured seed and stable IDs; Python hash() is never used",
            "outputs": "sorted, compact, sorted-key JSON; no timestamps in reproducible files",
            "inputs": "every input pinned by SHA-256 in the configuration and re-hashed while streaming",
            "lock": "output hashes are frozen in the configured lock file and compared on rebuild",
        },
        "limitations": list(LIMITATIONS),
        "policies": {
            key: config.raw[key]
            for key in (
                "text_policy",
                "variety_policy",
                "deduplication",
                "near_duplicates",
                "grouping",
                "sampling",
                "splits",
            )
        },
    }


# --------------------------------------------------------------------- render
def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    cells = [[str(item) for item in row] for row in [headers, *rows]]
    widths = [max(len(row[index]) for row in cells) for index in range(len(headers))]

    def line(row: list[str]) -> str:
        return "  ".join(
            value.ljust(widths[index]) if index == 0 else value.rjust(widths[index])
            for index, value in enumerate(row)
        )

    return [
        line(cells[0]),
        "  ".join("-" * width for width in widths),
        *(line(row) for row in cells[1:]),
    ]


def render_text(report: dict[str, Any]) -> str:
    labels = list(report["final_distribution"]["by_label_split"])
    out: list[str] = [
        f"{report['dataset']} {report['dataset_version']} - research audit",
        f"Configuration SHA-256: {report['config_sha256']}",
        "",
        report["evidence_note"],
        "",
    ]

    def section(number: int, title: str) -> None:
        out.extend(
            ["", f"{number}. {title}", "=" * (len(title) + len(str(number)) + 2)]
        )

    sources = report["sources"]
    section(1, "Original source counts (records entering the builder)")
    rows = []
    for family, entry in sorted(sources["by_family"].items()):
        for source_id, by_label in sorted(entry["by_source_id_label"].items()):
            for label, count in sorted(by_label.items()):
                rows.append([family, source_id, label, count])
    out += _table(["family", "source_id", "label", "records"], rows)
    out.append(f"Input records by label: {sources['input_by_label']}")

    licensing = report["licensing"]
    section(2, "License eligibility")
    out.append(
        f"Profile: {licensing['profile']}; required roles: {', '.join(licensing['required_roles'])}"
    )
    for source_id, roles in sorted(licensing["policy_warnings"].items()):
        out.append(
            f"  {source_id}: allowed for all required roles; warnings {sorted({w for ws in roles.values() for w in ws})}"
        )
    out += _table(
        ["license", "records", "attribution", "share-alike", "commercial"],
        [
            [
                license_id,
                item["records"],
                item["attribution_required"],
                item["share_alike_required"],
                item["commercial_use"],
            ]
            for license_id, item in licensing["obligations"].items()
        ],
    )
    out.append(licensing["note"])

    rejections = report["rejections"]
    section(3, "Records rejected by reason")
    out += _table(
        ["reason", "records"],
        [[k, v] for k, v in rejections["builder_exclusions_by_reason"].items()],
    )
    out.append(
        f"Duplicates removed (retained canonical elsewhere): {rejections['duplicates_removed_by_label']}"
    )
    for family, item in sorted(rejections["upstream_importer_rejections"].items()):
        out.append(f"Upstream {family} importer rejections: {item}")

    dedup = report["deduplication"]
    section(4, "Exact and loose duplicates")
    out += _table(["measure", "count"], [[k, v] for k, v in dedup["counts"].items()])

    near = report["near_duplicates"]
    section(5, "Near-duplicates")
    out.append(
        f"Method {near['method']}: character {near['shingle_size']}-grams, Jaccard >= {near['jaccard_threshold']}, "
        f"scope {near['scope']} ({near['pool_records']} records)."
    )
    out.append(f"Join statistics: {near['join']}")
    out += _table(["measure", "count"], [[k, v] for k, v in near["counts"].items()])

    ambiguity = report["cross_label_ambiguity"]
    section(6, "Cross-label ambiguity")
    out.append(
        f"Clusters: {ambiguity['clusters']}; records excluded: {ambiguity['records']}; {ambiguity['policy']}"
    )
    out.append(f"By label set: {ambiguity['by_label_set']}")

    section(7, "Cross-source overlap")
    out.append(f"Cross-source duplicate clusters: {dedup['cross_source_clusters']}")
    out.append(
        f"Clusters whose members had conflicting source splits: {dedup['clusters_with_conflicting_source_splits']}"
    )
    out.append(f"Sentence containment edges: {dedup['sentence_containment']}")

    benchmark = report["benchmark_protection"]
    section(8, "Benchmark contamination exclusions")
    summary = benchmark["summary"]
    for item in benchmark["benchmarks"]:
        out.append(
            f"Protected {item['benchmark_id']}: {item['records']} records ({item['strict_external']} strict) {item['by_language']}"
        )
    out.append(
        f"Candidates screened: {summary['candidates_screened']}; quarantined: {summary['quarantined_records']} {summary['quarantined_by_source']}"
    )
    out.append(
        f"Match types: {summary['match_types']}; benchmark records matched: {summary['benchmark_records_matched']} "
        f"(strict slice: {summary['matched_benchmark_records_in_strict_slice']})"
    )
    out.append(
        f"Final-output re-check matches: {summary['final_output_recheck_matches']}"
    )
    for item in benchmark["quarantined"]:
        out.append(
            f"  {item['record_id']}: "
            + "; ".join(
                f"{m['match_type']} {m['benchmark_record_id']}" for m in item["matches"]
            )
        )

    groups = report["groups"]
    section(9, "Global connected-group statistics")
    out.append(f"Union operations: {groups['base_union_operations']}")
    out.append(
        f"Eligible base groups: {groups['eligible_base_groups']} (multi-label {groups['multi_label_base_groups']}, multi-source {groups['multi_source_base_groups']})"
    )
    out.append(
        f"Base group size distribution: {groups['eligible_base_group_size_distribution']}"
    )
    out.append(
        f"Final groups: {groups['final_groups']} {groups['final_group_size_summary']}; multi-label {groups['final_multi_label_groups']}, multi-source {groups['final_multi_source_groups']}, forced train {groups['forced_train_groups']}"
    )

    section(10, "Largest group sizes")
    out += _table(
        ["root record", "eligible", "giant", "selected", "labels"],
        [
            [
                item["root_record_id"],
                item["eligible_records"],
                item["giant"],
                sum(item["selected_by_label"].values()),
                item["by_label"],
            ]
            for item in groups["largest_base_groups"]
        ],
    )

    sampling = report["sampling"]
    section(11, "Sampling counts")
    rows = []
    for label in labels:
        entry = sampling["per_label"][label]
        rows.append(
            [
                label,
                entry["eligible_total"],
                entry["cap"] if entry["cap"] is not None else "none",
                entry["selected_total"],
                entry["mode"],
            ]
        )
    out += _table(["label", "eligible", "cap", "selected", "mode"], rows)
    for label in labels:
        out.append(
            f"  {label}: pre {sampling['pre_sampling_eligible'][label]} -> post {sampling['post_sampling_selected'][label]}"
        )

    distribution = report["final_distribution"]
    section(12, "Final class distribution")
    out += _table(
        ["label", *SPLIT_ORDER, "total"],
        [
            [
                label,
                *(distribution["by_label_split"][label][s] for s in SPLIT_ORDER),
                distribution["by_label_split"][label]["total"],
            ]
            for label in labels
        ]
        + [
            [
                "all",
                *(distribution["by_split"][s] for s in SPLIT_ORDER),
                distribution["total"],
            ]
        ],
    )

    splits = report["splits"]
    section(13, "Split distribution and reconciliation")
    out += _table(
        ["label", *SPLIT_ORDER],
        [
            [label, *(value[s] for s in SPLIT_ORDER)]
            for label, value in splits["realized_by_label"].items()
        ],
    )
    out.append(
        f"Records whose split differs from the source export: {splits['records_whose_split_changed_from_source_export']}"
    )
    out.append(
        f"Final groups combining conflicting source splits: {splits['final_groups_with_conflicting_source_splits']}"
    )
    for family, value in splits["source_split_transitions"].items():
        out.append(f"  {family} source->final: {value}")

    distributions = report["source_domain_distribution"]
    section(14, "Source and domain distribution")
    for label, value in distributions["by_label_source_split"].items():
        out.append(f"  {label}: {value}")
    out.append(f"Domain share by label: {distributions['domain_share']}")

    section(15, "Script distribution")
    for label, value in report["script_distribution"].items():
        out.append(f"  {label}: {value}")

    lengths = report["length_distribution"]
    section(16, "Text-length distribution")
    rows = []
    for label, by_split in lengths["tokens"].items():
        for split, value in by_split.items():
            rows.append(
                [
                    label,
                    split,
                    value.get("median"),
                    value.get("mean"),
                    value.get("max"),
                    lengths["characters"][label][split].get("median"),
                ]
            )
    out += _table(
        ["label", "split", "tok median", "tok mean", "tok max", "char median"], rows
    )

    contributors = report["contributors"]
    section(17, "Contributor and translator concentration")
    for label, value in contributors["final_by_label"].items():
        top = value["top"][0] if value["top"] else None
        out.append(
            f"  {label}: {value['distinct_contributors']} contributors; "
            + (
                f"top {top['contributor']} {top['records']} ({top['share_of_label']:.1%})"
                if top
                else "no contributor metadata"
            )
        )
    southern = report["southern_kurdish"]
    out.append(f"  sdh PARME varieties by split: {southern['parme_variety_by_split']}")
    out.append(
        f"  sdh PARME translators by split: {southern['parme_translator_by_split']}"
    )
    out.append(f"  sdh script by source: {southern['script_by_source']}")

    section(18, "Remaining data-quality risks (rule-based warnings)")
    for risk in report["risks"]:
        out.append("  - " + ", ".join(f"{k}={v}" for k, v in risk.items()))

    section(19, "Reproducibility verification")
    for key, value in report["reproducibility"].items():
        out.append(f"  {key}: {value}")
    validation = report["validation"]
    out.append(
        "  Output validation: "
        + ", ".join(
            f"{k}={v}" for k, v in validation.items() if not isinstance(v, dict)
        )
    )

    section(20, "Known algorithmic limitations")
    for item in report["limitations"]:
        out.append(f"  - {item}")
    return "\n".join(out) + "\n"
