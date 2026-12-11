"""Positive-only shadow ranking audit. No images, coordinates or identities exported."""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from autodocscanner.core.pr10_candidate_selection import rank_candidates


def _runtime(row):
    # Explicit allowlist: no annotation, oracle, errors or reference controls.
    a,b=row['reconciliation'],row['spatial_verification']
    def common(parent):
        return dict(groups=[dict(group_id=g['group_id'],members=list(g['members'])) for g in parent['groups']],
                    **{k:parent[k] for k in ('auto_select','auto_crop_allowed','requires_manual_confirmation')})
    keys=('candidate_id','family','group_id')
    r=dict(**common(a),candidates=[dict(**{k:c[k] for k in keys},sides=[{k:s[k] for k in ('state','center_coverage')} for s in c['sides']]) for c in a['candidates']])
    fields=keys+('spatial_structure_supported','spatial_joint_supported','occupied_tiles','occupied_quadrants','hull_union_fraction','axis_spans','measured_neighbor_pairs','surface_neighbor_agreement')
    s=dict(**common(b),candidates=[{k:c[k] for k in fields} for c in b['candidates']])
    return r,s


def evaluate_evidence(row, *, ranker=rank_candidates):
    if row['status']!='evaluated': return row
    r,s=_runtime(row); result=ranker(r,s)
    if result.get('auto_select','missing') is not None or result.get('auto_crop_allowed') is not False or result.get('requires_manual_confirmation') is not True:
        raise ValueError('unsafe ranking contract')
    prior=row['spatial_verification']['candidates']; candidates=result['candidates']
    if len(candidates)!=len(prior): raise ValueError('candidate count changed')
    for c,old in zip(candidates,prior,strict=True):
        if any(c[k]!=old[k] for k in ('candidate_id','group_id','family')): raise ValueError('candidate alignment changed')
        c['error']=dict(old['error'])
    rank=result['ranked_groups']; groups={g['group_id']:{i+1 for i in g['members']} for g in s['groups']}
    if len(rank)!=len(groups) or {g['group_id'] for g in rank}!=set(groups): raise ValueError('ranked groups changed')
    for g in rank:
        if set(g['member_ids'])!=groups[g['group_id']] or g['representative_id'] not in groups[g['group_id']]: raise ValueError('ranked membership changed')
    ids=[g['representative_id'] for g in rank]
    proposed=result['review_candidate_id']
    if proposed is not None and (not ids or proposed!=ids[0] or result['review_reasons']): raise ValueError('invalid review proposal')
    errors=[candidates[i-1]['error'] for i in ids]
    best=min((c['error']['mean'] for c in candidates),default=None)
    result['evaluation']=dict(oracle_mean=best,top1_error=errors[0] if errors else None,
        top3_best_mean=min((e['mean'] for e in errors[:3]),default=None),
        top1_oracle_gap=errors[0]['mean']-best if errors else None,
        first_accurate_rank=next((i+1 for i,e in enumerate(errors) if e['mean']<=.02),None),
        review_error=candidates[proposed-1]['error'] if proposed is not None else None)
    row['candidate_selection']=result
    return row


def evaluate_photo(image, annotation, *, detectors=None,parent=None,ranker=rank_candidates):
    if parent is None:
        from autodocscanner.tools.pr913_validation import evaluate_photo as parent
    return evaluate_evidence(parent(image,annotation,detectors=detectors),ranker=ranker)


def metrics(rows):
    pos=[r for r in rows if r['status']=='evaluated']; results=[r['candidate_selection'] for r in pos]; ev=[r['evaluation'] for r in results]
    def stats(v):
        return dict(mean=float(np.mean(v)),median=float(np.median(v)),p90=float(np.percentile(v,90)),max=float(max(v))) if v else dict.fromkeys(('mean','median','p90','max'))
    top=[e['top1_error'] for e in ev if e['top1_error'] is not None]; review=[e['review_error'] for e in ev if e['review_error'] is not None]
    oracle=[e['oracle_mean'] for e in ev if e['oracle_mean'] is not None]
    stable_pairs=[]
    for p,e in zip(pos,ev):
        stable=p.get('baselines',{}).get('stable',{}).get('error')
        if stable is not None and e['top1_error'] is not None: stable_pairs.append((stable['mean'],e['top1_error']['mean']))
    return dict(evaluated_photos=len(pos),candidate_count=sum(len(r['candidates']) for r in results),geometry_group_count=sum(len(r['ranked_groups']) for r in results),
        oracle_photos_within_2pct=sum(x<=.02 for x in oracle),oracle_error=stats(oracle),
        top1_measured=len(top),top1_within_2pct=sum(e['mean']<=.02 for e in top),top1_severe=sum(e['mean']>.10 for e in top),
        top1_error=stats([e['mean'] for e in top]),top1_worst_corner_error=stats([e['max'] for e in top]),
        top3_within_2pct=sum(e['top3_best_mean'] is not None and e['top3_best_mean']<=.02 for e in ev),
        top3_oracle_error=stats([e['top3_best_mean'] for e in ev if e['top3_best_mean'] is not None]),
        top1_oracle_gap=stats([e['top1_oracle_gap'] for e in ev if e['top1_oracle_gap'] is not None]),
        photos_with_accurate_representative=sum(e['first_accurate_rank'] is not None for e in ev),
        review_proposals=len(review),review_accurate=sum(e['mean']<=.02 for e in review),review_wrong=sum(e['mean']>.02 for e in review),review_severe=sum(e['mean']>.10 for e in review),
        manual_review_required=len(pos)-len(review),review_error=stats([e['mean'] for e in review]),
        review_reasons=dict(Counter(reason for r in results for reason in r['review_reasons'])),
        paired_stable_count=len(stable_pairs),paired_stable_error=stats([a for a,b in stable_pairs]),paired_top1_error=stats([b for a,b in stable_pairs]),
        paired_top1_improved=sum(b<a for a,b in stable_pairs),paired_top1_regressed=sum(b>a for a,b in stable_pairs))


def evaluate_folder(folder,annotations,role,*,evaluator=evaluate_photo):
    from autodocscanner.tools.pr913_validation import evaluate_folder as prior
    out=prior(folder,annotations,role,evaluator=evaluator)
    out['candidate_selection_metrics']=metrics(out['photos'])
    out['mode']='positive_only_shadow_candidate_ranking_audit'
    out['note']='One representative per geometry group; all hypotheses retained. Top-k and oracle are retrospective. Heuristic scores are not calibrated confidence. Review proposals only, no automatic selection or crop.'
    return out


def main(argv=None):
    p=argparse.ArgumentParser(description='PR10 positive-only shadow ranking audit')
    p.add_argument('folder',type=Path);p.add_argument('--annotations',type=Path,required=True)
    p.add_argument('--dataset-role',choices=('development','holdout'),required=True);a=p.parse_args(argv)
    try:out=evaluate_folder(a.folder,json.loads(a.annotations.read_text(encoding='utf-8-sig')),a.dataset_role)
    except (OSError,ValueError,TypeError,cv2.error):p.error('Dataset atau kontrak evaluasi tidak valid')
    print(json.dumps(out,indent=2,allow_nan=False));return 0 if out['evaluated_photo_count'] else 2


if __name__=='__main__':raise SystemExit(main())
