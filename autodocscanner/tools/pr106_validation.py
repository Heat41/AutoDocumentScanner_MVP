"""PR10.6 local shadow edge authenticity audit; reference used only after ranking."""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
import cv2
from autodocscanner.core.pr106_edge_authenticity import rank_authenticity, SAFETY, _safe


def evaluate_photo(image,annotation,*,detectors=None,parent=None,baseline_ranker=None,ranker=rank_authenticity):
    if parent is None:
        from autodocscanner.tools.pr105_validation import evaluate_photo as parent
    if baseline_ranker is None:
        from autodocscanner.core.pr105_document_completeness import rank_completeness as baseline_ranker
    captured=[]
    def capture(im,raw,seeds,rec,base,ep,edges):
        old=baseline_ranker(im,raw,seeds,rec,base,ep,edges);_safe(old);_safe(rec)
        # Explicit runtime allowlist; reference labels, error, and annotations
        # are not passed to the new stage, even through nested evidence.
        fields=('candidate_id','family','group_id','spatial_supported','joint_supported','centered_sides','displaced_sides','frame_limited_sides','heuristic_score','structure_score','boundary_score','surface_score')
        gf=('group_id','representative_id','member_ids','any_joint_supported')
        rf=('candidate_id','family','group_id','enclosed_seed_ids','crossing_seed_ids','outside_seed_ids')
        clean=dict(candidates=[{k:c[k] for k in fields} for c in old['candidates']],ranked_groups=[{k:g[k] for k in gf} for g in old['ranked_groups']],review_candidate_id=old['review_candidate_id'],review_reasons=list(old['review_reasons']),**SAFETY)
        runtime=dict(candidates=[{k:c[k] for k in rf} for c in rec['candidates']],**SAFETY)
        prior=[{k:e[k] for k in ('preferred','alternative')} for e in [*edges,*old['completeness_edges']]]
        result=ranker(im.copy(),[{k:c[k] for k in ('corners','family')} for c in raw],runtime,clean,prior)
        captured.append(result);return old
    row=parent(image,annotation,detectors=detectors,ranker=capture)
    if row['status']!='evaluated':return row
    if len(captured)!=1:raise ValueError('expected one candidate capture')
    result=captured[0];old=row['completeness_selection'];_safe(old);_safe(result)
    original={g['group_id']:g for g in old['ranked_groups']};rank=result['ranked_groups'];ids=[g['representative_id'] for g in rank]
    if len(rank)!=len(original) or {g['group_id'] for g in rank}!=set(original) or any(g!=original[g['group_id']] for g in rank):raise ValueError('geometry changed')
    proposed=result['review_candidate_id']
    if proposed is not None and (not ids or proposed!=ids[0] or result['review_reasons'] or proposed!=old['review_candidate_id']):raise ValueError('review gate relaxed')
    cs=result['candidates'];prev=old['candidates']
    if len(cs)!=len(prev):raise ValueError('candidate count changed')
    for c,p in zip(cs,prev,strict=True):
        if any(c[k]!=v for k,v in p.items() if k!='error'):raise ValueError('candidate evidence changed')
        c['error']=dict(p['error'])
    es=[cs[i-1]['error'] for i in ids];oracle=min((c['error']['mean'] for c in cs),default=None)
    result['evaluation']=dict(oracle_mean=oracle,top1_error=es[0] if es else None,top3_best_mean=min((e['mean'] for e in es[:3]),default=None),top1_oracle_gap=es[0]['mean']-oracle if es else None,first_accurate_rank=next((i+1 for i,e in enumerate(es) if e['mean']<=.02),None),review_error=cs[proposed-1]['error'] if proposed is not None else None)
    row['authenticity_selection']=result;return row


def metrics(rows):
    from autodocscanner.tools.pr10_validation import metrics as ranking_metrics
    pos=[r for r in rows if r['status']=='evaluated'];res=[r['authenticity_selection'] for r in pos]
    m=ranking_metrics([dict(r,candidate_selection=r['authenticity_selection']) for r in pos]);pairs=[(r['completeness_selection']['evaluation']['top1_error'],s['evaluation']['top1_error']) for r,s in zip(pos,res,strict=True)];pairs=[(a['mean'],b['mean']) for a,b in pairs if a is not None and b is not None]
    edges=[(s['candidates'][e['preferred']-1]['error']['mean'],s['candidates'][e['alternative']-1]['error']['mean']) for s in res for e in s['authenticity_edges']]
    vetoes=[r['completeness_selection']['evaluation']['review_error']['mean'] for r,s in zip(pos,res,strict=True) if r['completeness_selection']['review_candidate_id'] is not None and s['review_candidate_id'] is None]
    m.update(paired_pr105_count=len(pairs),top1_improved=sum(b<a for a,b in pairs),top1_regressed=sum(b>a for a,b in pairs),top1_unchanged=sum(b==a for a,b in pairs),top2_within_2pct=sum(s['evaluation']['first_accurate_rank'] in (1,2) for s in res),authenticity_edge_count=len(edges),edge_preferred_lower_error=sum(a<b for a,b in edges),edge_preferred_higher_error=sum(a>b for a,b in edges),edge_equal_error=sum(a==b for a,b in edges),side_states=dict(Counter(side['state'] for s in res for a in s['edge_audits'] for side in a['sides'])),decision_statuses=dict(Counter(d['status'] for s in res for d in s['authenticity_decisions'])),review_vetoes=len(vetoes),review_vetoes_accurate=sum(x<=.02 for x in vetoes),review_vetoes_wrong=sum(x>.02 for x in vetoes),cycle_fallback_photos=sum(s['cycle_fallback'] for s in res))
    return m


def evaluate_folder(folder,annotations,role,*,evaluator=evaluate_photo):
    from autodocscanner.tools.pr105_validation import evaluate_folder as prior
    out=prior(folder,annotations,role,evaluator=evaluator);out['authenticity_metrics']=metrics(out['photos']);out['mode']='positive_only_shadow_edge_authenticity_audit';out['note']='Near/far surface evidence is advisory, not identity or calibrated confidence. Prior candidates retained; no new review permission or automatic crop.';return out


def main(argv=None):
    p=argparse.ArgumentParser(description='PR10.6 local edge authenticity audit');p.add_argument('folder',type=Path);p.add_argument('--annotations',type=Path,required=True);p.add_argument('--dataset-role',choices=('development','holdout'),required=True);a=p.parse_args(argv)
    try:out=evaluate_folder(a.folder,json.loads(a.annotations.read_text(encoding='utf-8-sig')),a.dataset_role)
    except (OSError,ValueError,TypeError,cv2.error):p.error('Dataset atau kontrak evaluasi tidak valid')
    print(json.dumps(out,indent=2,allow_nan=False));return 0 if out['evaluated_photo_count'] else 2

if __name__=='__main__':raise SystemExit(main())
