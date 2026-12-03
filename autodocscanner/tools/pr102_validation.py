"""PR10.2 positive-only pixel audit. Raw geometry remains in memory."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import cv2
from autodocscanner.core.pr102_surface_ownership import audit_ownership, SAFETY


def _capture(image,annotation,detectors):
    from autodocscanner.core.pr913_spatial_verification import verify_spatial
    from autodocscanner.tools.pr913_validation import evaluate_photo as spatial_photo
    from autodocscanner.tools.pr10_validation import evaluate_evidence as rank10
    from autodocscanner.tools.pr101_validation import evaluate_evidence as rank101
    captured=[]
    def audit(im,raw,seeds,prior):
        captured.append((raw,seeds))
        return verify_spatial(im,raw,seeds,prior)
    row=spatial_photo(image,annotation,detectors=detectors,audit=audit)
    if row['status']!='evaluated':return row,[],[]
    if len(captured)!=1:raise ValueError('missing raw candidate capture')
    return rank101(rank10(row)),*captured[0]


def evaluate_photo(image,annotation,*,detectors=None,parent=_capture,audit=audit_ownership):
    row,raw,seeds=parent(image,annotation,detectors)
    if row['status']!='evaluated':return row
    old=row['reconciliation'];base=row['comparative_selection']
    common=('candidate_id','group_id','family')
    r=dict(candidates=[dict(**{k:c[k] for k in common+('enclosed_seed_ids','crossing_seed_ids','outside_seed_ids')},sides=[{'state':s['state']} for s in c['sides']]) for c in old['candidates']],**{k:old[k] for k in SAFETY})
    b=dict(candidates=[{k:c[k] for k in common+('spatial_supported','joint_supported')} for c in base['candidates']],
           ranked_groups=[{k:g[k] for k in ('group_id','member_ids','representative_id','any_joint_supported')} for g in base['ranked_groups']],
           **{k:base[k] for k in (*SAFETY,'review_candidate_id','review_reasons')})
    # No reference/error data, or seed retrospective fields, enters the audit.
    result=audit(image.copy(),[{k:c[k] for k in ('corners','family')} for c in raw],[{k:s[k] for k in ('seed_id','points')} for s in seeds],r,b)
    if any(k not in result or result[k] is not v for k,v in SAFETY.items()):raise ValueError('unsafe ownership contract')
    rank=result['ranked_groups'];original={g['group_id']:g for g in b['ranked_groups']}
    if len(rank)!=len(original) or {g['group_id'] for g in rank}!=set(original) or any(g!=original[g['group_id']] for g in rank):raise ValueError('group or representative changed')
    ids=[g['representative_id'] for g in rank];proposed=result['review_candidate_id']
    if proposed is not None and (proposed!=base['review_candidate_id'] or not ids or proposed!=ids[0] or result['review_reasons']):raise ValueError('review gate relaxed')
    candidates=[dict(c,error=dict(c['error'])) for c in base['candidates']]
    errors=[candidates[i-1]['error'] for i in ids];best=min((c['error']['mean'] for c in candidates),default=None)
    result['candidates']=candidates
    result['evaluation']=dict(oracle_mean=best,top1_error=errors[0] if errors else None,top3_best_mean=min((e['mean'] for e in errors[:3]),default=None),
        top1_oracle_gap=errors[0]['mean']-best if errors else None,first_accurate_rank=next((i+1 for i,e in enumerate(errors) if e['mean']<=.02),None),review_error=candidates[proposed-1]['error'] if proposed is not None else None)
    row['surface_ownership_selection']=result
    return row


def metrics(rows):
    from autodocscanner.tools.pr10_validation import metrics as ranking_metrics
    pos=[r for r in rows if r['status']=='evaluated']; results=[r['surface_ownership_selection'] for r in pos]
    m=ranking_metrics([dict(r,candidate_selection=r['surface_ownership_selection']) for r in pos])
    pairs=[(r['comparative_selection']['evaluation']['top1_error'],n['evaluation']['top1_error']) for r,n in zip(pos,results,strict=True)]
    pairs=[(a['mean'],b['mean']) for a,b in pairs if a is not None and b is not None]
    edges=[(n['candidates'][e['preferred']-1]['error']['mean'],n['candidates'][e['alternative']-1]['error']['mean']) for n in results for e in n['ownership_edges']]
    evidence=[p for n in results for p in n['pair_evidence']]
    from collections import Counter
    m.update(paired_pr101_count=len(pairs),top1_improved=sum(b<a for a,b in pairs),top1_regressed=sum(b>a for a,b in pairs),top1_unchanged=sum(a==b for a,b in pairs),
             top2_within_2pct=sum(n['evaluation']['first_accurate_rank'] in (1,2) for n in results),pair_status_counts=dict(Counter(p['status'] for p in evidence)),
             ownership_edge_count=len(edges),edge_preferred_lower_error=sum(a<b for a,b in edges),edge_preferred_higher_error=sum(a>b for a,b in edges),edge_equal_error=sum(a==b for a,b in edges),cycle_fallback_photos=sum(n['cycle_fallback'] for n in results))
    return m


def evaluate_folder(folder,annotations,role,*,evaluator=evaluate_photo):
    from autodocscanner.tools.pr101_validation import evaluate_folder as prior
    out=prior(folder,annotations,role,evaluator=evaluator)
    out['surface_ownership_metrics']=metrics(out['photos'])
    out['mode']='positive_only_shadow_surface_ownership_audit'
    out['note']='Shared observed surface and exclusive fringe comparison; same PR10.1 representatives and conservative review gate. No geometry change or automatic selection. Appearance compatibility is not identity.'
    return out


def main(argv=None):
    p=argparse.ArgumentParser(description='PR10.2 positive-only surface ownership audit')
    p.add_argument('folder',type=Path);p.add_argument('--annotations',type=Path,required=True);p.add_argument('--dataset-role',choices=('development','holdout'),required=True);a=p.parse_args(argv)
    try:out=evaluate_folder(a.folder,json.loads(a.annotations.read_text(encoding='utf-8-sig')),a.dataset_role)
    except (OSError,ValueError,TypeError,cv2.error):p.error('Dataset atau kontrak evaluasi tidak valid')
    print(json.dumps(out,indent=2,allow_nan=False));return 0 if out['evaluated_photo_count'] else 2


if __name__=='__main__':raise SystemExit(main())
