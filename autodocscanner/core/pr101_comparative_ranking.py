"""PR10.1 shadow comparison of competing hypotheses, no new geometry.

Compare shared seed membership and observed side states, not counts of
threshold views. Missing observations are not contradictory observations.
PR10 remains the tie-break baseline and its review gate cannot be relaxed.
"""
from __future__ import annotations
from itertools import combinations
from autodocscanner.core.pr10_candidate_selection import rank_candidates, SAFETY


def _ids(values):
    if not isinstance(values,list) or any(type(v) is not int or v<=0 for v in values) or len(values)!=len(set(values)):
        raise ValueError('invalid seed membership')
    return set(values)


def _evidence(row, base):
    inside,crossing,outside=(_ids(row[k]) for k in ('enclosed_seed_ids','crossing_seed_ids','outside_seed_ids'))
    if inside&crossing or inside&outside or crossing&outside:
        raise ValueError('overlapping seed states')
    states=[s['state'] for s in row['sides']]
    return dict(inside=inside,crossing=crossing,outside=outside,
                centered=states.count('centered_transition'),displaced=states.count('displaced_transition'),
                unresolved=states.count('unresolved')+states.count('ambiguous_transition'),
                frame=states.count('frame_limited'),spatial=base['spatial_supported'],joint=base['joint_supported'])


def _dominates(a,b,nested):
    # No comparison of unrelated structures or spatially unsupported objects.
    if not (a['spatial'] and b['spatial']) or a['joint']!=b['joint']:
        return False
    ai,bi=a['inside'],b['inside']; ac,bc=a['crossing'],b['crossing']
    if not bi or not bi<=ai or len(bi)*2<len(ai):
        return False
    # Enlarging around unrelated seed groups is not evidence of better extent.
    # Only recovered previously crossing groups establish improved enclosure.
    gained=ai-bi
    if gained-bc or ac-bc or bc-(ac|ai):
        return False
    # A nested outer region is never promoted solely for containing more ink.
    if nested and gained and a['centered']<=b['centered']:
        return False
    # Preserve positive side evidence. Fewer contradictions only count if
    # they did not merely become unknown (frame-limited or unresolved).
    if (a['centered']<b['centered'] or a['displaced']>b['displaced'] or
        a['centered']+a['displaced']<b['centered']+b['displaced'] or a['frame']>b['frame']):
        return False
    return bool(gained or a['centered']>b['centered'] or a['displaced']<b['displaced'])


def _order(ids, edges, key):
    """Stable topological order; choose the best PR10 priority among ready nodes."""
    remaining=set(ids); incoming={i:set() for i in ids}
    for a,b in edges:
        if a in remaining and b in remaining: incoming[b].add(a)
    result=[]
    while remaining:
        ready=[i for i in remaining if not incoming[i]&remaining]
        if not ready: raise ValueError('cyclic comparison')
        i=min(ready,key=key);remaining.remove(i);result.append(i)
    return result


def rank_comparative(reconciliation, spatial):
    base=rank_candidates(reconciliation,spatial)
    rows=base['candidates']; evidence=[_evidence(r,c) for r,c in zip(reconciliation['candidates'],rows,strict=True)]
    universe=[v['inside']|v['crossing']|v['outside'] for v in evidence]
    if universe and any(u!=universe[0] for u in universe):raise ValueError('inconsistent scene seeds')
    nested=set()
    for r in reconciliation['nested_relations']:
        a,b,inner=r['a'],r['b'],r['inner_candidate_id']
        if any(type(i) is not int or not 1<=i<=len(rows) for i in (a,b,inner)) or a==b or inner not in (a,b) or r['kind']!='nested':
            raise ValueError('invalid nested relation')
        nested.add(frozenset((a,b)))
    edges=[]
    for a,b in combinations(range(1,len(rows)+1),2):
        x,y=evidence[a-1],evidence[b-1]; n=frozenset((a,b)) in nested
        if _dominates(x,y,n):edges.append((a,b))
        elif _dominates(y,x,n):edges.append((b,a))
    def key(i):
        c=rows[i-1];return (-int(c['spatial_supported']),-c['heuristic_score'],i)
    groups=[]
    for g in base['ranked_groups']:
        rep=_order(g['member_ids'],edges,key)[0]
        groups.append({**g,'representative_id':rep})
    by_rep={g['representative_id']:g for g in groups}
    ordered=_order(list(by_rep),edges,key)
    ranked=[by_rep[i] for i in ordered]
    proposed=base['review_candidate_id']; reasons=list(base['review_reasons'])
    # Never grant a review that PR10 denied or change a previously approved ID.
    if proposed is not None and (not ordered or ordered[0]!=proposed):
        proposed=None;reasons.append('comparative_top_changed')
    if proposed is not None and any(b==proposed for a,b in edges):
        proposed=None;reasons.append('comparative_contradiction')
    for c,e in zip(rows,evidence,strict=True):
        c.update(enclosed_groups=len(e['inside']),crossing_groups=len(e['crossing']),
                 displaced_sides=e['displaced'],unresolved_sides=e['unresolved'],frame_limited_sides=e['frame'])
    return dict(candidates=rows,ranked_groups=ranked,comparative_edges=[dict(preferred=a,alternative=b) for a,b in edges],
                baseline_top_id=base['ranked_groups'][0]['representative_id'] if base['ranked_groups'] else None,
                review_candidate_id=proposed,review_status='shadow_review_proposal' if proposed is not None else 'manual_review_required',
                review_reasons=reasons,baseline_score_margin=base['score_margin'],**SAFETY)
