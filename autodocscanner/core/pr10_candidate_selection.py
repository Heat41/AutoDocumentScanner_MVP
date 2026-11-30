"""Shadow-only candidate ranking. Scores are heuristic, not confidence.

Inputs: sanitized PR9.12 and PR9.13 evidence, never reference/error data.
No new geometry, votes from duplicates, or automatic crop/selection.
"""
from __future__ import annotations
import math

WEIGHTS = (0.45, 0.40, 0.15)
REVIEW_MARGIN = 0.10
SAFETY = dict(auto_select=None, auto_crop_allowed=False, requires_manual_confirmation=True)
SIDE_STATES = {'centered_transition', 'displaced_transition', 'ambiguous_transition', 'unresolved', 'frame_limited'}


def _safe(parent):
    if any(k not in parent or parent[k] is not v for k, v in SAFETY.items()):
        raise ValueError('unsafe parent contract')


def _unit(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('invalid normalized evidence')
    return float(value)


def _count(value, maximum):
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError('invalid evidence count')
    return value


def _flag(value):
    if type(value) is not bool:
        raise ValueError('invalid evidence flag')
    return value


def _groups(parent, rows):
    groups = {}; seen = set()
    for g in parent['groups']:
        gid = g['group_id']; members = g['members']
        if type(gid) is not int or gid <= 0 or gid in groups or not members:
            raise ValueError('invalid geometry group')
        for i in members:
            if type(i) is not int or not 0 <= i < len(rows) or i in seen or rows[i]['group_id'] != gid:
                raise ValueError('invalid group membership')
            seen.add(i)
        groups[gid] = tuple(sorted(members))
    if len(seen) != len(rows):
        raise ValueError('incomplete groups')
    return groups


def _measure(old, spatial):
    sides = old['sides']
    if len(sides) != 4 or any(s['state'] not in SIDE_STATES for s in sides):
        raise ValueError('invalid sides')
    centered = sum(s['state'] == 'centered_transition' for s in sides)
    frame = any(s['state'] == 'frame_limited' for s in sides)
    coverage = sum(_unit(s['center_coverage']) if s['state'] != 'frame_limited' else 0. for s in sides)/4
    # Do not treat centered sides as four independent votes; use a bounded cue.
    boundary = .65*centered/4 + .35*coverage
    supported = _flag(spatial['spatial_structure_supported'])
    full = _flag(spatial['spatial_joint_supported'])
    if full and (not supported or centered != 4):
        raise ValueError('inconsistent joint evidence')
    tiles = _count(spatial['occupied_tiles'], 16)/16
    quadrants = _count(spatial['occupied_quadrants'], 4)/4
    footprint = _unit(spatial['hull_union_fraction'])
    spans = spatial['axis_spans']
    if len(spans) != 2:
        raise ValueError('invalid axis spans')
    spread = min(_unit(x) for x in spans)
    # Continuous footprint is bounded; broad texture is not proof of identity.
    structure = .25*float(supported) + .25*tiles + .20*quadrants + .15*footprint + .15*spread
    pairs = _count(spatial['measured_neighbor_pairs'], 24)
    agreement = spatial['surface_neighbor_agreement']
    if (pairs == 0) != (agreement is None):
        raise ValueError('inconsistent surface evidence')
    # Missing measurements remain neutral, never inferred as agreement.
    surface = .5 if agreement is None else .5 + (_unit(agreement)-.5)*pairs/24
    score = sum(w*v for w,v in zip(WEIGHTS,(structure,boundary,surface)))
    return dict(candidate_id=old['candidate_id'], group_id=old['group_id'], family=old['family'],
                spatial_supported=supported, joint_supported=full, centered_sides=centered,
                frame_limited=frame, structure_score=structure, boundary_score=boundary,
                surface_score=surface, heuristic_score=score)


def rank_candidates(reconciliation, spatial):
    """Rank one representative per complete-link group; keep all alternatives.

    The ranking and proposed review ID are strictly advisory. A full-evidence
    competitor vetoes review even if its heuristic score is lower. A weak or
    missing boundary may still rank well for diagnostic Top-k evaluation.
    """
    _safe(reconciliation); _safe(spatial)
    a,b = reconciliation['candidates'],spatial['candidates']
    if len(a) != len(b):
        raise ValueError('candidate count changed')
    groups = _groups(reconciliation,a)
    if groups != _groups(spatial,b):
        raise ValueError('geometry groups changed')
    rows=[]
    for i,(old,new) in enumerate(zip(a,b,strict=True)):
        if old['candidate_id'] != i+1 or any(old[k]!=new[k] for k in ('candidate_id','family','group_id')):
            raise ValueError('candidate alignment changed')
        rows.append(_measure(old,new))
    # Spatial evidence is a priority tier, not a hard rejection. Exact score
    # ties are deterministic by ID and cannot pass the review margin.
    def key(c):
        return (-int(c['spatial_supported']),-c['heuristic_score'],c['candidate_id'])
    representatives=[]
    for gid,members in groups.items():
        rep=min((rows[i] for i in members),key=key)
        representatives.append(dict(group_id=gid, representative_id=rep['candidate_id'],
                                    member_ids=[i+1 for i in members],
                                    any_joint_supported=any(rows[i]['joint_supported'] for i in members)))
    representatives.sort(key=lambda g:key(rows[g['representative_id']-1]))
    reasons=[]; proposed=None; margin=None
    if not representatives:
        reasons.append('no_candidates')
    else:
        top=rows[representatives[0]['representative_id']-1]
        if not top['joint_supported']: reasons.append('incomplete_joint_evidence')
        if top['frame_limited']: reasons.append('frame_limited')
        if any(g['any_joint_supported'] for g in representatives[1:]): reasons.append('competing_joint_group')
        if len(representatives)>1:
            # Compare against strongest numerical score, not just tier runner-up.
            margin=top['heuristic_score']-max(rows[g['representative_id']-1]['heuristic_score'] for g in representatives[1:])
            if margin < REVIEW_MARGIN: reasons.append('insufficient_score_margin')
        if not reasons: proposed=top['candidate_id']
    return dict(candidates=rows, ranked_groups=representatives,
                review_candidate_id=proposed, review_status='shadow_review_proposal' if proposed is not None else 'manual_review_required',
                review_reasons=reasons, score_margin=margin, **SAFETY)
