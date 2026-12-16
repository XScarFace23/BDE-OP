"""Bounded multi-path Dijkstra alignment, with explicit model/log deviations."""
from collections import Counter
import heapq
import itertools
import time


def align(net, candidates, config):
    started = time.monotonic()
    serial = itertools.count()
    queue = [((0, 0), 0, next(serial), 0, net.initial, ())]
    visits = Counter()
    paths = []
    optimum = None
    limit_reason = None
    expanded = 0
    per_state = config.max_alignments if config.multiple_mappings else 1
    target = per_state
    # Costs are lexicographic: structural deviations, then semantic mismatch.
    # A valid full replay takes priority over a locally tempting label mapping.
    while queue:
        if len(queue) > config.max_states * 2:
            limit_reason = "frontier_budget"
            break
        if time.monotonic() - started > config.timeout_seconds:
            limit_reason = "timeout"
            break
        cost, steps, _, pos, marking, path = heapq.heappop(queue)
        if optimum is not None and (cost[0] > optimum[0] or cost[1] > optimum[1] + 30):
            break
        state = (pos, marking)
        if visits[state] >= per_state:
            continue
        if expanded >= config.max_states:
            limit_reason = "max_states"
            break
        visits[state] += 1
        expanded += 1
        if pos == len(candidates) and marking == net.final:
            if optimum is None:
                optimum = cost
            signature = tuple((m["kind"], m.get("node_id"), m.get("position")) for m in path if m["kind"] != "silent")
            if not any(signature == p["signature"] for p in paths):
                paths.append(dict(cost=list(cost), moves=list(path), signature=signature))
            if len(paths) >= target:
                limit_reason = "alignment_count"
                break
            continue

        def push(next_cost, next_pos, next_marking, move):
            if optimum is None or next_cost[0] <= optimum[0]:
                heapq.heappush(queue, (next_cost, steps+1, next(serial), next_pos,
                                      next_marking, (*path, move)))

        enabled = net.enabled(marking)
        match = {c["node_id"]: c for c in candidates[pos]} if pos < len(candidates) else {}
        for transition in enabled:
            after = net.fire(marking, transition)
            base = dict(node_id=transition.id, label=transition.label,
                        scope=list(transition.scope))
            if transition.label is None:
                push(cost, pos, after, dict(base, kind="silent"))
            else:
                if transition.id in match:
                    candidate = match[transition.id]
                    penalty = round(100 * (1-candidate["score"]))
                    push((cost[0], cost[1]+penalty), pos+1, after,
                         dict(base, kind="sync", position=pos+1, basis=candidate["basis"]))
                push((cost[0]+1, cost[1]), pos, after,
                     dict(base, kind="model", position=pos+1))
        if pos < len(candidates):
            push((cost[0]+1, cost[1]), pos+1, marking,
                 dict(kind="log", position=pos+1, node_id=None, scope=[]))
    for path in paths:
        path.pop("signature")
        loop_rounds = Counter()
        occurrences = Counter()
        deviations = []
        matches = []
        for move in path["moves"]:
            node_id = move.get("node_id") or ""
            if node_id.endswith(":enter"):
                loop_rounds[node_id[:-6]] = 1
            elif node_id.endswith(":redo"):
                loop_rounds[node_id[:-5]] += 1
            if node_id:
                occurrences[node_id] += 1
            if move["kind"] in {"model", "log", "sync"}:
                compact = dict(move)
                compact["occurrence"] = occurrences[node_id] if node_id else 1
                # Only active enclosing loops belong to an occurrence's scope.
                # A loop completed earlier is not the scope of a later event.
                active_loops = {scope.split("/loop:", 1)[0]
                                for scope in move["scope"] if "/loop:" in scope}
                compact["loop_rounds"] = {key: loop_rounds[key] for key in sorted(active_loops)}
                if move["kind"] == "sync":
                    # Retain the selected mapping, not the full marking history.
                    # Candidates alone cannot establish which duplicate node the
                    # complete execution actually selected.
                    matches.append(compact)
                else:
                    deviations.append(compact)
        path["moves"] = deviations
        path["matches"] = matches
    return dict(paths=paths, optimum=list(optimum) if optimum is not None else None,
                optimum_proven=optimum is not None, expanded_states=expanded,
                alternatives_complete=not queue and limit_reason is None,
                limit_reason=limit_reason, elapsed_seconds=round(time.monotonic()-started, 5))
