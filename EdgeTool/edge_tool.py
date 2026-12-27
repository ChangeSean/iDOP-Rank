"""Trace iDOP-Rank transfers and recompute nominations after incoming-edge deletions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from ranking import idop_rank
from retention import local_bounds


def load(path, columns):
    table = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if set(columns) != set(table.columns):
        raise ValueError(f"{path}: expected columns {', '.join(columns)}")
    for key in set(columns) & {"gene", "source", "target"}:
        if any(not name or name != name.strip() for name in table[key]):
            raise ValueError(f"{path}: empty ID or surrounding whitespace in {key}")
    return table.sort_values(columns, kind="stable").reset_index(drop=True)


def pool_ranks(score, pool):
    # The full node list is already in Unicode gene order. Stable sorting breaks ties.
    order = pool[np.argsort(-score[pool], kind="stable")]
    position = np.zeros(len(score), dtype=int)
    position[order] = np.arange(1, len(order) + 1)
    return position, order


def fraction(amount, total):
    return np.divide(amount, total, out=np.full(len(amount), np.nan), where=total > 0)


def rank_crossings(initial, final_rank):
    """Count previously higher-ranked nodes overtaken, using a prefix-count tree."""
    tree = np.zeros(len(initial) + 1, dtype=int)
    passed = np.zeros(len(final_rank), dtype=int)
    for earlier, i in enumerate(initial):
        j = final_rank[i]
        passed[i] = earlier
        while j:
            passed[i] -= tree[j]
            j -= j & -j
        j = final_rank[i]
        while j < len(tree):
            tree[j] += 1
            j += j & -j
    return passed


def analyze(nodes, edges, quota, out, targets=None, strength=0.1, retention_only=False):
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Choose a new or empty output directory.")
    a = load(nodes, ["gene", "p", "eligible"])
    b = load(edges, ["source", "target"])
    genes = pd.Index(a.gene)
    if not genes.is_unique or not len(genes):
        raise ValueError("Provide a nonempty set of unique genes.")
    p = a.p.to_numpy(dtype=float)
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("p must be finite and nonnegative.")
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError("The penalty strength must be finite and positive.")
    flags = a.eligible.str.lower().map({"1": True, "0": False, "true": True, "false": False})
    if flags.isna().any():
        raise ValueError("Use 1/0 or true/false in eligible.")
    eligible = flags.to_numpy(dtype=bool)
    pool = np.flatnonzero(eligible)
    if not 1 <= quota <= len(pool):
        raise ValueError("quota must be between one and the size of the eligible pool.")
    source = genes.get_indexer(b.source)
    target = genes.get_indexer(b.target)
    if (source < 0).any() or (target < 0).any() or (source == target).any() or b.duplicated().any():
        raise ValueError("Edges must be unique, non-self pairs of known IDs.")

    def solve(keep):
        # Rows are recipients, columns are senders. No change to p or eligibility.
        matrix = csr_matrix((np.ones(keep.sum()), (target[keep], source[keep])),
                            shape=(len(genes), len(genes)))
        score, received, sent = idop_rank(matrix, p, strength)
        flow = strength * np.maximum(score[source] - score[target], 0.0)
        flow[~keep] = 0.0
        pos, order = pool_ranks(score, pool)
        return score, received, sent, flow, pos, order

    keep = np.ones(len(b), dtype=bool)
    r, inc, sent, flow, after, ranked = solve(keep)
    before, initial = pool_ranks(p, pool)
    start = eligible & (before <= quota)
    finish = eligible & (after <= quota)
    entrants = finish & ~start
    active = flow > 0
    if targets is None:
        selected = ranked[entrants[ranked]]
    else:
        selected = genes.get_indexer(list(dict.fromkeys(targets)))
        if (selected < 0).any() or not eligible[selected].all():
            raise ValueError("Every --target must be a known eligible gene.")

    a["p"], a["eligible"] = p, eligible
    a["in_degree"] = np.bincount(target, minlength=len(genes))
    a["out_degree"] = np.bincount(source, minlength=len(genes))
    a["active_in"] = np.bincount(target[active], minlength=len(genes))
    a["active_out"] = np.bincount(source[active], minlength=len(genes))
    a["received"], a["sent"], a["net"], a["score"] = inc, sent, inc - sent, r
    a["balance_residual"] = r - p - inc + sent
    a["input_rank"] = pd.Series(before).where(eligible).astype("Int64")
    a["rank"] = pd.Series(after).where(eligible).astype("Int64")
    a["rank_gain"] = a.input_rank - a["rank"]
    a["passed"] = pd.Series(rank_crossings(initial, after)).where(eligible).astype("Int64")
    a["passed_by"] = a.passed - a.rank_gain
    a["selected_input"], a["selected"] = start, finish
    a["status"] = np.select([~eligible, entrants, start & finish, start],
                            ["ineligible", "entered", "retained", "exited"], default="outside")
    a["input_gap_to_cutoff"] = np.where(eligible, p - p[initial[quota - 1]], np.nan)
    a["gap_to_cutoff"] = np.where(eligible, r - r[ranked[quota - 1]], np.nan)
    margins = np.full(len(genes), np.nan)
    if quota < len(pool):
        margins[finish] = r[finish] - r[ranked[quota]]
    a["baseline_margin"] = margins

    b["source_p"], b["target_p"] = p[source], p[target]
    b["initial_gap"] = p[source] - p[target]
    b["source_score"], b["target_score"] = r[source], r[target]
    b["final_gap"] = r[source] - r[target]
    b["active"], b["flow"] = active, flow
    b["share_of_inflow"] = fraction(flow, inc[target])
    b["share_of_outflow"] = fraction(flow, sent[source])

    columns = [
        "target", "scenario", "source", "removed_sources", "removed_count", "removed_flow",
        "share_of_baseline_inflow", "baseline_margin", "certified_retained",
        "rank_before", "rank_after", "rank_loss", "selected_before", "selected_after",
        "lost_nomination", "score_before", "score_after", "score_change", "received_after",
        "sent_after", "active_edges_after", "newly_active_edges", "total_score_residual",
    ]
    results = []
    buffer = 1e-8 * max(1.0, float(p.max()))
    skipped = 0
    if retention_only:
        columns.extend(["local_drop_bound", "local_limit", "local_certified_retained", "refit_performed"])
        tested = np.full_like(margins, np.nan)
        tested[selected] = margins[selected]
        bounds = local_bounds(p, r, source, target, tested, strength)
    for i in selected:
        incoming = np.flatnonzero(target == i)
        positive = incoming[active[incoming]]
        cases = [("single_active", np.array([j])) for j in positive]
        # Keep both joint labels even when they involve exactly the same set of edges.
        if positive.size and not retention_only:
            cases.append(("joint_active", positive))
        if incoming.size and not retention_only:
            cases.append(("all_incoming", incoming))
        for mode, cut in cases:
            amount = flow[cut].sum()
            cert = None
            if mode == "single_active" and np.isfinite(margins[i]):
                cert = bool(margins[i] > 2 * amount + buffer)
            row = [
                genes[i], mode, genes[source[cut[0]]] if mode == "single_active" else None,
                json.dumps(genes[source[cut]].tolist(), ensure_ascii=False),
                len(cut), amount, amount / inc[i] if inc[i] > 0 else None, margins[i], cert,
            ]
            extra = []
            if retention_only:
                e = cut[0]
                skip = bool(bounds["local"][e])
                extra = [bounds["drop_bound"][e], bounds["local_limit"][e], skip, not skip]
                if skip:
                    # Only membership follows from the certificate.
                    results.append(row + [after[i], None, None, True, True, False, r[i]]
                                   + [None] * 7 + extra)
                    skipped += 1
                    continue
            mask = keep.copy()
            mask[cut] = False
            y, got, paid, changed, pos, _ = solve(mask)
            retained = pos[i] <= quota
            if cert and not retained:
                raise AssertionError(f"Retention certificate failed for {genes[i]}")
            results.append(row + [
                after[i], pos[i], pos[i] - after[i], finish[i], retained, finish[i] and not retained,
                r[i], y[i], y[i] - r[i], got[i], paid[i], (changed > 0).sum(),
                ((changed > 0) & ~active).sum(), y.sum() - p.sum(),
            ] + extra)
    cuts = pd.DataFrame(results, columns=columns)
    if retention_only:
        for col in ("rank_after", "rank_loss", "active_edges_after", "newly_active_edges"):
            cuts[col] = cuts[col].astype("Int64")
    summary = {
        "nodes": len(genes), "edges": len(b), "active_edges": int(active.sum()),
        "strength": strength, "eligible": len(pool), "quota": quota,
        "initial_cutoff": float(p[initial[quota - 1]]), "final_cutoff": float(r[ranked[quota - 1]]),
        "entrants": genes[ranked[entrants[ranked]]].tolist(), "targets": genes[selected].tolist(),
        "targets_without_incoming_edges": genes[selected[a.in_degree.to_numpy()[selected] == 0]].tolist(),
        "targets_without_positive_inflow": genes[selected[a.active_in.to_numpy()[selected] == 0]].tolist(),
        "total_p": float(p.sum()), "total_score": float(r.sum()),
        "total_score_residual": float(r.sum() - p.sum()),
        "max_abs_node_residual": float(a.balance_residual.abs().max()),
        "sum_received_minus_sent": float(inc.sum() - sent.sum()),
        "certificate_buffer": buffer, "deletion_solves": len(cuts) - skipped,
        "single_active_solves": int(cuts.scenario.eq("single_active").sum()) - skipped,
        "certified_retained": int(cuts.certified_retained.eq(True).sum()),
    }
    if retention_only:
        summary.update(retention_only=True, single_active_tests=len(cuts),
                       local_certified_retained=skipped, skipped_refits=skipped)
    out.mkdir(parents=True, exist_ok=True)
    for filename, frame in (("nodes", a), ("edges", b), ("deletions", cuts)):
        frame.to_csv(out / (filename + ".csv"), index=False, lineterminator="\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                                allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=Path, required=True, help="CSV with gene,p,eligible")
    parser.add_argument("--edges", type=Path, required=True, help="CSV with source,target")
    parser.add_argument("--quota", type=int, required=True, help="Fixed number of eligible nominations")
    parser.add_argument("--target", action="append", help="Eligible gene to test; repeat for several. Default: entrants.")
    parser.add_argument("--strength", type=float, default=0.1, help="Common penalty coefficient (default 0.1)")
    parser.add_argument("--retention-only", action="store_true",
                        help="Single active inputs only. Skip refits when the local bound guarantees retention.")
    parser.add_argument("--out", type=Path, required=True, help="New or empty results folder")
    args = parser.parse_args()
    try:
        info = analyze(args.nodes, args.edges, args.quota, args.out, args.target, args.strength,
                       retention_only=args.retention_only)
    except (ValueError, OSError, ArithmeticError) as error:
        parser.error(str(error))
    if args.retention_only:
        print(f"{info['skipped_refits']} of {info['single_active_tests']} single-edge refits skipped.")
    print(f"{len(info['entrants'])} entrants, {info['deletion_solves']} deletions recomputed, "
          f"score sum residual {info['total_score_residual']:.3g}. Results in {args.out}")


if __name__ == "__main__":
    main()
