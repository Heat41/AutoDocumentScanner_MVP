"""PR10.5 positive-only shadow completeness audit; private images stay local."""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
import cv2
from autodocscanner.core.pr105_document_completeness import rank_completeness, SAFETY
from autodocscanner.core.pr103_local_continuity import rank_local
from autodocscanner.tools import pr104_validation as prior


def evaluate_evidence(image,row,raw,seeds,rec,*,ranker=rank_completeness):
    if row['status']!='evaluated':return row
    base,ep,_,edges=prior._runtime(row);old=row['fusion_selection']
    if any(old.get(k,'missing') is not v for k,v in SAFETY.items()):raise ValueError('unsafe fusion parent')
    original={g['group_id']:g for g in base['ranked_groups']}
    if len(old['ranked_groups'])!=len(original) or {g['group_id'] for g in old['ranked_groups']}!=set(original) or any(g!=original[g['group_id']] for g in old['ranked_groups']):raise ValueError('parent geometry changed')
    if len(base['candidates'])!=len(old['candidates']) or any(any(c[k]!=p[k] for k in c) for c,p in zip(base['candidates'],old['candidates'],strict=True)):raise ValueError('parent evidence changed')
    base.update(ranked_groups=[dict(g,member_ids=list(g['member_ids'])) for g in old['ranked_groups']],review_candidate_id=old['review_candidate_id'],review_reasons=list(old['review_reasons']))
    edges.extend({k:e[k] for k in ('preferred','alternative')} for e in old['fusion_edges'])
    # Explicit runtime allowlist; annotations, error and reference data are never supplied to the ranker.
    if any(rec.get(k,'missing') is not v for k,v in SAFETY.items()):raise ValueError('unsafe reconciliation')
    rec=dict(candidates=[{k:c[k] for k in ('candidate_id','group_id','family','enclosed_seed_ids','crossing_seed_ids','outside_seed_ids')} for c in rec['candidates']],**SAFETY)
    result=ranker(image.copy(),[{k:c[k] for k in ('corners','family')} for c in raw],[{k:s[k] for k in ('seed_id','points')} for s in seeds],rec,base,ep,edges)
    if any(result.get(k,'missing') is not v for k,v in SAFETY.items()):raise ValueError('unsafe completeness')
    rank=result['ranked_groups'];ids=[g['representative_id'] for g in rank]
    if len(rank)!=len(original) or {g['group_id'] for g in rank}!=set(original) or any(g!=original[g['group_id']] for g in rank):raise ValueError('geometry changed')
    proposed=result['review_candidate_id']
    if proposed is not None and (not ids or proposed!=ids[0] or result['review_reasons'] or proposed!=old['review_candidate_id']):raise ValueError('review gate relaxed')
    cs=result['candidates'];prev=old['candidates']
    if len(cs)!=len(prev):raise ValueError('candidate count changed')
    for c,p in zip(cs,prev,strict=True):
        if any(c[k]!=p[k] for k in ('candidate_id','group_id','family')):raise ValueError('alignment changed')
        c['error']=dict(p['error'])
    es=[cs[i-1]['error'] for i in ids];oracle=min((c['error']['mean'] for c in cs),default=None)
    result['evaluation']=dict(oracle_mean=oracle,top1_error=es[0] if es else None,top3_best_mean=min((e['mean'] for e in es[:3]),default=None),top1_oracle_gap=es[0]['mean']-oracle if es else None,first_accurate_rank=next((i+1 for i,e in enumerate(es) if e['mean']<=.02),None),review_error=cs[proposed-1]['error'] if proposed is not None else None)
    row['completeness_selection']=result;return row


def evaluate_photo(image,annotation,*,detectors=None,parent=prior.prior.evaluate_photo,ranker=rank_completeness):
    captured=[]
    def capture(im,raw,seeds,rec,base):
        captured.append((raw,seeds,rec));return rank_local(im,raw,seeds,rec,base)
    row=parent(image,annotation,detectors=detectors,ranker=capture)
    if row['status']!='evaluated':return row
    if len(captured)!=1:raise ValueError('expected exactly one candidate capture')
    return evaluate_evidence(image,prior.evaluate_evidence(row),*captured[0],ranker=ranker)


def metrics(rows):
    from autodocscanner.tools.pr10_validation import metrics as ranking_metrics
    pos=[r for r in rows if r['status']=='evaluated'];res=[r['completeness_selection'] for r in pos]
    m=ranking_metrics([dict(r,candidate_selection=r['completeness_selection']) for r in pos]);pairs=[(r['fusion_selection']['evaluation']['top1_error'],s['evaluation']['top1_error']) for r,s in zip(pos,res,strict=True)];pairs=[(a['mean'],b['mean']) for a,b in pairs if a is not None and b is not None]
    edges=[(s['candidates'][e['preferred']-1]['error']['mean'],s['candidates'][e['alternative']-1]['error']['mean']) for s in res for e in s['completeness_edges']]
    m.update(paired_pr104_count=len(pairs),top1_improved=sum(b<a for a,b in pairs),top1_regressed=sum(b>a for a,b in pairs),top1_unchanged=sum(b==a for a,b in pairs),top2_within_2pct=sum(s['evaluation']['first_accurate_rank'] in (1,2) for s in res),completeness_edge_count=len(edges),edge_preferred_lower_error=sum(a<b for a,b in edges),edge_preferred_higher_error=sum(a>b for a,b in edges),edge_equal_error=sum(a==b for a,b in edges),decision_statuses=dict(Counter(d['status'] for s in res for d in s['completeness_decisions'])),cycle_fallback_photos=sum(s['cycle_fallback'] for s in res))
    return m


def evaluate_folder(folder,annotations,role,*,evaluator=evaluate_photo):
    out=prior.evaluate_folder(folder,annotations,role,evaluator=evaluator);out['completeness_metrics']=metrics(out['photos']);out['mode']='positive_only_shadow_document_completeness_audit';out['note']='Recovered structure and matched observable boundary portions. All prior hypotheses retained. Review gate cannot be relaxed; no automatic crop.';return out


def main(argv=None):
    p=argparse.ArgumentParser(description='PR10.5 document completeness audit');p.add_argument('folder',type=Path);p.add_argument('--annotations',type=Path,required=True);p.add_argument('--dataset-role',choices=('development','holdout'),required=True);a=p.parse_args(argv)
    try:out=evaluate_folder(a.folder,json.loads(a.annotations.read_text(encoding='utf-8-sig')),a.dataset_role)
    except (OSError,ValueError,TypeError,cv2.error):p.error('Dataset atau kontrak evaluasi tidak valid')
    print(json.dumps(out,indent=2,allow_nan=False));return 0 if out['evaluated_photo_count'] else 2

if __name__=='__main__':raise SystemExit(main())
