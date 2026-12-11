"""PR10.2 alternative with exterior corroboration; preserve both prior rankings."""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
import cv2
from autodocscanner.core.pr102_exterior_ownership import rank_ownership, SAFETY


def _runtime(row):
    old=row['comparative_selection'];rec=row['reconciliation']
    keys=('candidate_id','family','group_id')
    def safety(r):return {k:r[k] for k in SAFETY}
    a=dict(candidates=[{k:c[k] for k in keys+('enclosed_seed_ids','crossing_seed_ids','outside_seed_ids')} for c in rec['candidates']],**safety(rec))
    b=dict(candidates=[{k:c[k] for k in keys+('spatial_supported','joint_supported','centered_sides','displaced_sides','frame_limited_sides','heuristic_score','structure_score','boundary_score','surface_score')} for c in old['candidates']],
           ranked_groups=[{k:g[k] for k in ('group_id','representative_id','member_ids','any_joint_supported')} for g in old['ranked_groups']],
           review_candidate_id=old['review_candidate_id'],review_reasons=list(old['review_reasons']),**safety(old))
    return a,b


def evaluate_evidence(image,row,raw,seeds,*,ranker=rank_ownership):
    if row['status']!='evaluated':return row
    a,b=_runtime(row)
    # Only runtime fields; no reference measurements or per-candidate errors.
    raw=[{k:c[k] for k in ('corners','family')} for c in raw]
    seeds=[{k:s[k] for k in ('seed_id','points')} for s in seeds]
    result=ranker(image.copy(),raw,seeds,a,b)
    if any(k not in result or result[k] is not v for k,v in SAFETY.items()):raise ValueError('unsafe ownership contract')
    old=row['comparative_selection'];cs=result['candidates']
    # Preserve the original PR10.2 review veto as well as PR10.1.
    prior_surface=row['surface_ownership_selection']
    if any(k not in prior_surface or prior_surface[k] is not v for k,v in SAFETY.items()):raise ValueError('unsafe surface parent')
    if result['review_candidate_id'] is not None and result['review_candidate_id']!=old['review_candidate_id']:
        raise ValueError('review gate relaxed')
    if result['review_candidate_id'] is not None and result['review_candidate_id']!=prior_surface['review_candidate_id']:
        result['review_candidate_id']=None
        result['review_status']='manual_review_required'
        result['review_reasons'].append('prior_surface_review_veto')
    if len(cs)!=len(old['candidates']):raise ValueError('candidate count changed')
    for c,p in zip(cs,old['candidates'],strict=True):
        if any(c[k]!=p[k] for k in ('candidate_id','family','group_id')):raise ValueError('candidate alignment changed')
        c['error']=dict(p['error'])
    rank=result['ranked_groups'];orig={g['group_id']:g for g in old['ranked_groups']}
    if len(rank)!=len(orig) or {g['group_id'] for g in rank}!=set(orig) or any(g!=orig[g['group_id']] for g in rank):raise ValueError('geometry representatives changed')
    ids=[g['representative_id'] for g in rank];proposed=result['review_candidate_id']
    if proposed is not None and (not ids or proposed!=ids[0] or proposed!=old['review_candidate_id'] or result['review_reasons']):raise ValueError('review gate relaxed')
    errors=[cs[i-1]['error'] for i in ids];best=min((c['error']['mean'] for c in cs),default=None)
    result['evaluation']=dict(oracle_mean=best,top1_error=errors[0] if errors else None,top3_best_mean=min((e['mean'] for e in errors[:3]),default=None),
        top1_oracle_gap=errors[0]['mean']-best if errors else None,first_accurate_rank=next((i+1 for i,e in enumerate(errors) if e['mean']<=.02),None),
        review_error=cs[proposed-1]['error'] if proposed is not None else None)
    row['exterior_ownership_selection']=result
    return row


def _capture_parent(image,annotation,detectors):
    from autodocscanner.tools import pr102_validation as prior
    row,raw,seeds=prior._capture(image,annotation,detectors)
    if row['status']!='evaluated':return row,raw,seeds
    # Reuse the exact same capture; the original PR10.2 detector is not rerun.
    row=prior.evaluate_photo(image,annotation,detectors=detectors,parent=lambda *_:(row,raw,seeds))
    return row,raw,seeds


def evaluate_photo(image,annotation,*,detectors=None,parent=_capture_parent,ranker=rank_ownership):
    row,raw,seeds=parent(image,annotation,detectors)
    return evaluate_evidence(image,row,raw,seeds,ranker=ranker)


def metrics(rows):
    from autodocscanner.tools.pr10_validation import metrics as ranking_metrics
    pos=[r for r in rows if r['status']=='evaluated'];out=ranking_metrics([dict(r,candidate_selection=r['exterior_ownership_selection']) for r in pos])
    pairs=[(r['comparative_selection']['evaluation']['top1_error'],r['exterior_ownership_selection']['evaluation']['top1_error']) for r in pos]
    paired=[(a['mean'],b['mean']) for a,b in pairs if a is not None and b is not None]
    edges=[(r['exterior_ownership_selection']['candidates'][e['preferred']-1]['error']['mean'],r['exterior_ownership_selection']['candidates'][e['alternative']-1]['error']['mean']) for r in pos for e in r['exterior_ownership_selection']['ownership_edges']]
    out.update(paired_pr101_count=len(paired),top1_improved=sum(b<a for a,b in paired),top1_regressed=sum(b>a for a,b in paired),top1_unchanged=sum(b==a for a,b in paired),
        top2_within_2pct=sum(r['exterior_ownership_selection']['evaluation']['first_accurate_rank'] in (1,2) for r in pos),
        ownership_edge_count=len(edges),edges_prefer_lower_error=sum(a<b for a,b in edges),edges_prefer_higher_error=sum(a>b for a,b in edges),edges_equal_error=sum(a==b for a,b in edges),
        pair_states=dict(Counter(p['state'] for r in pos for p in r['exterior_ownership_selection']['ownership_pairs'])),
        edge_reasons=dict(Counter(e['reason'] for r in pos for e in r['exterior_ownership_selection']['ownership_edges'])),cycle_fallback_photos=sum(r['exterior_ownership_selection']['cycle_fallback'] for r in pos))
    surface_pairs=[(r['surface_ownership_selection']['evaluation']['top1_error'],r['exterior_ownership_selection']['evaluation']['top1_error']) for r in pos]
    surface_pairs=[(a['mean'],b['mean']) for a,b in surface_pairs if a is not None and b is not None]
    out.update(paired_pr102_count=len(surface_pairs),top1_improved_vs_pr102=sum(b<a for a,b in surface_pairs),top1_regressed_vs_pr102=sum(b>a for a,b in surface_pairs),top1_unchanged_vs_pr102=sum(a==b for a,b in surface_pairs))
    return out


def evaluate_folder(folder,annotations,role,*,evaluator=evaluate_photo):
    from autodocscanner.tools.pr102_validation import evaluate_folder as prior
    out=prior(folder,annotations,role,evaluator=evaluator)
    out['exterior_ownership_metrics']=metrics(out['photos'])
    out['mode']='positive_only_shadow_exterior_ownership_audit'
    out['note']='PR10.1 and original PR10.2 retained. Exterior-corroborated comparisons use observed shared, exclusive and nearby exterior tiles. Seed association and ranking are advisory. Unresolved comparisons preserve prior priority. No relaxed review gate or automatic crop.'
    return out


def main(argv=None):
    p=argparse.ArgumentParser(description='PR10.2 positive-only exterior corroboration audit')
    p.add_argument('folder',type=Path);p.add_argument('--annotations',type=Path,required=True);p.add_argument('--dataset-role',choices=('development','holdout'),required=True);a=p.parse_args(argv)
    try:out=evaluate_folder(a.folder,json.loads(a.annotations.read_text(encoding='utf-8-sig')),a.dataset_role)
    except (OSError,ValueError,TypeError,cv2.error):p.error('Dataset atau kontrak evaluasi tidak valid')
    print(json.dumps(out,indent=2,allow_nan=False));return 0 if out['evaluated_photo_count'] else 2


if __name__=='__main__':raise SystemExit(main())
