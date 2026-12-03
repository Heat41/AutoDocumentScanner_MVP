"""Shadow-only fusion of existing wide-area and local surface observations.

Unknown ink ownership is not contradictory evidence. No learned weights,
new geometry, annotation inputs or automatic review permission.
"""
from __future__ import annotations
from math import isfinite
from autodocscanner.core.pr102_exterior_ownership import SAFETY, _safe, _order


def _fraction(x):
    if isinstance(x,bool) or not isinstance(x,(int,float)) or not isfinite(x) or not 0<=x<=1:raise ValueError('invalid fraction')
    return x


def _count(x):
    if type(x) is not int or x<0:raise ValueError('invalid count')
    return x


def _index(pairs,ids):
    out={}
    for p in pairs:
        a,b=p['a'],p['b'];key=frozenset((a,b))
        if a==b or not key<=ids or key in out:raise ValueError('invalid comparison pair')
        out[key]=p
    return out


def _side(p,i):return 'a' if p['a']==i else 'b'


def _decision(keep,drop,e,l,cs,gs):
    """One-sided exclusion only; no promotion for an unmeasured extension."""
    a,b=cs[keep],cs[drop];ka,kb=_side(e,keep),_side(e,drop);la,lb=_side(l,keep),_side(l,drop)
    if not a['spatial_supported'] or not b['spatial_supported'] or a['joint_supported']!=b['joint_supported'] or gs[keep]['any_joint_supported']!=gs[drop]['any_joint_supported']:
        return 'protected_tier'
    if a['centered_sides']<b['centered_sides'] or a['displaced_sides']>b['displaced_sides']:return 'boundary_conflict'
    if e['state']!='measured' or l['state']!='measured':return 'unmeasured'
    small,big=e[ka+'_only'],e[kb+'_only']
    # Preserve the previous 2% sliver limit; require a material extension.
    if small['area_relative_to_shared']>.02 or big['area_relative_to_shared']<.10:return 'geometry_tradeoff'
    if abs(small['area_relative_to_shared']-l[la+'_fraction'])>1e-9 or abs(big['area_relative_to_shared']-l[lb+'_fraction'])>1e-9:raise ValueError('area disagreement')
    if min(_count(e['core_tiles']),_count(e['exterior_tiles']))<6 or min(_fraction(e['core_separation']),_fraction(e['exterior_separation']))<.75:return 'ambiguous_surface_banks'
    if _count(big['tiles'])<6 or big['state']!='exterior_like' or _fraction(big['exterior_fraction'])<.90:return 'weak_exterior_evidence'
    if _fraction(big['core_fraction'])>.10 or big['core_seed_ids']:return 'observed_core_conflict'
    if _count(l['shared_sites'])<6 or not e['shared_core_seed_ids']:return 'weak_shared_structure'
    scales=l['scales']
    if len(scales)!=2 or _count(scales[0]['tile'])<1 or scales[1]['tile']!=2*scales[0]['tile']:return 'missing_scales'
    separation=[]
    for s in scales:
        fringe=s[lb];ink=fringe['sites'];n=_count(ink['total']);c=_count(ink['core']);ext=_count(ink['exterior']);unknown=_count(ink['unknown'])
        if c+ext+unknown!=n:raise ValueError('invalid ink counts')
        # Unknown ownership neither supports nor refutes exclusion. Explicit
        # core evidence vetoes it, even where most sites remain unclassified.
        if c>0:return 'observed_core_conflict'
        inner=fringe['inner'];links=_count(inner['links'])
        if links<6:return 'weak_local_observation'
        sep=_fraction(inner['separated']);cont=_fraction(inner['continuous'])
        if sep+cont>1+1e-9:raise ValueError('invalid interface fractions')
        if cont>=.5:return 'local_continuity_conflict'
        separation.append(sep)
    # Require a majority at both scales, with substantial separation at one.
    # No insistence that heterogeneous exterior is locally uniform.
    if min(separation)<=.5 or max(separation)<.65:return 'weak_local_separation'
    return 'corroborated_exterior'


def rank_fusion(base, exterior_pairs, local_pairs, prior_edges):
    _safe(base);rows=base['candidates'];groups=base['ranked_groups'];ids=[g['representative_id'] for g in groups]
    cs={c['candidate_id']:c for c in rows};gs={g['representative_id']:g for g in groups}
    if list(cs)!=list(range(1,len(rows)+1)) or len(cs)!=len(rows) or len(gs)!=len(groups):raise ValueError('invalid candidates')
    if sorted(i for g in groups for i in g['member_ids'])!=list(cs) or len({g['group_id'] for g in groups})!=len(groups) or any(g['representative_id'] not in g['member_ids'] or any(cs[i]['group_id']!=g['group_id'] for i in g['member_ids']) for g in groups):raise ValueError('invalid geometry groups')
    for c in rows:
        if any(type(c[k]) is not bool for k in ('spatial_supported','joint_supported')) or any(_count(c[k])>4 for k in ('centered_sides','displaced_sides','frame_limited_sides')):raise ValueError('invalid candidate evidence')
    ei,li=_index(exterior_pairs,set(ids)),_index(local_pairs,set(ids));prior=set();nonrepresentative_edges=0
    for edge in prior_edges:
        a,b=edge['preferred'],edge['alternative']
        if a==b or not {a,b}<=set(cs):raise ValueError('invalid previous edge')
        if not {a,b}<=set(ids):
            nonrepresentative_edges+=1;continue
        prior.add((a,b))
    diagnostics=[];edges=[]
    for key,e in ei.items():
        if key not in li:continue
        l=li[key]
        for keep,drop in ((e['a'],e['b']),(e['b'],e['a'])):
            reason=_decision(keep,drop,e,l,cs,gs)
            if reason=='corroborated_exterior' and (drop,keep) in prior:reason='prior_evidence_conflict'
            diagnostics.append(dict(preferred=keep,alternative=drop,status=reason))
            if reason=='corroborated_exterior' and (keep,drop) not in prior:edges.append(dict(preferred=keep,alternative=drop,reason=reason))
    # Prior constraints are retained. Contradictory cycles fail closed.
    order,cycle=_order(ids,sorted(prior|{(e['preferred'],e['alternative']) for e in edges})) if edges else (ids,False)
    proposed=base['review_candidate_id'];reasons=list(base['review_reasons'])
    if proposed is not None and (not ids or proposed!=ids[0] or reasons):raise ValueError('invalid prior review')
    if proposed is not None and (cycle or order[0]!=proposed or any(e['alternative']==proposed for e in edges)):
        proposed=None;reasons.append('fusion_conflict')
    return dict(candidates=[dict(c) for c in rows],ranked_groups=[dict(gs[i],member_ids=list(gs[i]['member_ids'])) for i in order],fusion_decisions=diagnostics,fusion_edges=edges,nonrepresentative_prior_edges=nonrepresentative_edges,cycle_fallback=cycle,review_candidate_id=proposed,review_reasons=reasons,review_status='shadow_review_proposal' if proposed is not None else 'manual_review_required',**SAFETY)
