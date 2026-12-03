"""PR10.3 positive-only local continuity audit, retaining all parent reports."""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
import cv2
from autodocscanner.core.pr103_local_continuity import rank_local, SAFETY
from autodocscanner.tools import pr102_exterior_validation as prior


def evaluate_evidence(image,row,raw,seeds,*,ranker=rank_local):
    if row['status']!='evaluated':return row
    rec,base=prior._runtime(row)
    old=row['exterior_ownership_selection']
    if any(k not in old or old[k] is not v for k,v in SAFETY.items()):raise ValueError('unsafe parent')
    original={g['group_id']:g for g in base['ranked_groups']}
    rank=old['ranked_groups']
    if len(rank)!=len(original) or {g['group_id'] for g in rank}!=set(original) or any(g!=original[g['group_id']] for g in rank):raise ValueError('parent geometry changed')
    base.update(ranked_groups=[dict(g,member_ids=list(g['member_ids'])) for g in rank],review_candidate_id=old['review_candidate_id'],review_reasons=list(old['review_reasons']))
    result=ranker(image.copy(),[{k:c[k] for k in ('corners','family')} for c in raw],[{k:s[k] for k in ('seed_id','points')} for s in seeds],rec,base)
    if any(k not in result or result[k] is not v for k,v in SAFETY.items()):raise ValueError('unsafe local contract')
    rank=result['ranked_groups'];ids=[g['representative_id'] for g in rank]
    if len(rank)!=len(original) or {g['group_id'] for g in rank}!=set(original) or any(g!=original[g['group_id']] for g in rank):raise ValueError('geometry changed')
    proposed=result['review_candidate_id']
    if proposed is not None and (not ids or proposed!=ids[0] or result['review_reasons'] or any(proposed!=row[key]['review_candidate_id'] for key in ('comparative_selection','surface_ownership_selection','exterior_ownership_selection'))):raise ValueError('review gate relaxed')
    cs=result['candidates'];previous=row['comparative_selection']['candidates']
    if len(cs)!=len(previous):raise ValueError('candidate count changed')
    for c,p in zip(cs,previous,strict=True):
        if any(c[k]!=p[k] for k in ('candidate_id','family','group_id')):raise ValueError('candidate alignment changed')
        c['error']=dict(p['error'])
    errors=[cs[i-1]['error'] for i in ids];best=min((c['error']['mean'] for c in cs),default=None)
    result['evaluation']=dict(oracle_mean=best,top1_error=errors[0] if errors else None,top3_best_mean=min((e['mean'] for e in errors[:3]),default=None),top1_oracle_gap=errors[0]['mean']-best if errors else None,first_accurate_rank=next((i+1 for i,e in enumerate(errors) if e['mean']<=.02),None),review_error=cs[proposed-1]['error'] if proposed is not None else None)
    row['local_continuity_selection']=result
    return row


def evaluate_photo(image,annotation,*,detectors=None,parent=prior._capture_parent,ranker=rank_local):
    row,raw,seeds=parent(image,annotation,detectors)
    if row['status']!='evaluated':return row
    row=prior.evaluate_evidence(image,row,raw,seeds)
    return evaluate_evidence(image,row,raw,seeds,ranker=ranker)


def metrics(rows):
    from autodocscanner.tools.pr10_validation import metrics as ranking_metrics
    pos=[r for r in rows if r['status']=='evaluated'];results=[r['local_continuity_selection'] for r in pos]
    m=ranking_metrics([dict(r,candidate_selection=r['local_continuity_selection']) for r in pos])
    paired=[(r['exterior_ownership_selection']['evaluation']['top1_error'],s['evaluation']['top1_error']) for r,s in zip(pos,results,strict=True)]
    paired=[(a['mean'],b['mean']) for a,b in paired if a is not None and b is not None]
    edges=[(s['candidates'][e['preferred']-1]['error']['mean'],s['candidates'][e['alternative']-1]['error']['mean']) for s in results for e in s['local_edges']]
    m.update(paired_pr102_count=len(paired),top1_improved=sum(b<a for a,b in paired),top1_regressed=sum(b>a for a,b in paired),top1_unchanged=sum(a==b for a,b in paired),top2_within_2pct=sum(s['evaluation']['first_accurate_rank'] in (1,2) for s in results),local_edge_count=len(edges),edge_preferred_lower_error=sum(a<b for a,b in edges),edge_preferred_higher_error=sum(a>b for a,b in edges),edge_equal_error=sum(a==b for a,b in edges),pair_states=dict(Counter(p['state'] for s in results for p in s['local_pairs'])),edge_reasons=dict(Counter(e['reason'] for s in results for e in s['local_edges'])),cycle_fallback_photos=sum(s['cycle_fallback'] for s in results))
    return m


def evaluate_folder(folder,annotations,role,*,evaluator=evaluate_photo):
    out=prior.evaluate_folder(folder,annotations,role,evaluator=evaluator)
    out['local_continuity_metrics']=metrics(out['photos']);out['mode']='positive_only_shadow_local_continuity_audit'
    out['note']='PR10.2 reports retained. Two-scale local interfaces and unique observed ink sites, advisory only. Unresolved evidence preserves previous priority; review permission cannot be increased.'
    return out


def main(argv=None):
    p=argparse.ArgumentParser(description='PR10.3 local continuity audit');p.add_argument('folder',type=Path);p.add_argument('--annotations',type=Path,required=True);p.add_argument('--dataset-role',choices=('development','holdout'),required=True);a=p.parse_args(argv)
    try:out=evaluate_folder(a.folder,json.loads(a.annotations.read_text(encoding='utf-8-sig')),a.dataset_role)
    except (OSError,ValueError,TypeError,cv2.error):p.error('Dataset atau kontrak evaluasi tidak valid')
    print(json.dumps(out,indent=2,allow_nan=False));return 0 if out['evaluated_photo_count'] else 2


if __name__=='__main__':raise SystemExit(main())
