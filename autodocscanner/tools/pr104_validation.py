"""PR10.4 positive-only evidence fusion; supports label-isolated report replay."""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
import cv2
from autodocscanner.core.pr104_evidence_fusion import rank_fusion, SAFETY
from autodocscanner.tools import pr103_validation as prior


def _runtime(row):
    old=row['local_continuity_selection'];ext=row['exterior_ownership_selection']
    for k in ('candidate_selection','comparative_selection','surface_ownership_selection','exterior_ownership_selection','local_continuity_selection'):
        p=row[k]
        if any(p.get(a,'missing') is not b for a,b in SAFETY.items()):raise ValueError('unsafe parent')
    base=dict(candidates=[{k:c[k] for k in ('candidate_id','family','group_id','spatial_supported','joint_supported','centered_sides','displaced_sides','frame_limited_sides','heuristic_score','structure_score','boundary_score','surface_score')} for c in old['candidates']],ranked_groups=[{k:g[k] for k in ('group_id','representative_id','member_ids','any_joint_supported')} for g in old['ranked_groups']],review_candidate_id=old['review_candidate_id'],review_reasons=list(old['review_reasons']),**SAFETY)
    ep=[];lp=[]
    for p in ext['ownership_pairs']:
        q={k:p[k] for k in ('a','b','state')}
        if q['state']=='measured':
            q.update({k:p[k] for k in ('core_tiles','exterior_tiles','core_separation','exterior_separation','shared_core_seed_ids')})
            for k in ('a_only','b_only'):q[k]={i:p[k][i] for i in ('tiles','core_fraction','exterior_fraction','state','area_relative_to_shared','core_seed_ids')}
        ep.append(q)
    for p in old['local_pairs']:
        q={k:p[k] for k in ('a','b','state')}
        if q['state']=='measured':
            q.update({k:p[k] for k in ('a_fraction','b_fraction','shared_sites')});q['scales']=[]
            for s in p['scales']:
                z={'tile':s['tile']}
                for k in ('a','b'):z[k]={'inner':{i:s[k]['inner'][i] for i in ('links','continuous','separated')},'sites':{i:s[k]['sites'][i] for i in ('total','core','exterior','unknown')}}
                q['scales'].append(z)
        lp.append(q)
    edges=[{k:e[k] for k in ('preferred','alternative')} for parent,key in ((row['comparative_selection'],'comparative_edges'),(row['surface_ownership_selection'],'ownership_edges'),(ext,'ownership_edges'),(old,'local_edges')) for e in parent[key]]
    return base,ep,lp,edges


def evaluate_evidence(row,*,ranker=rank_fusion):
    if row['status']!='evaluated':return row
    base,ep,lp,edges=_runtime(row);old=row['local_continuity_selection'];r=ranker(base,ep,lp,edges)
    if any(r.get(k,'missing') is not v for k,v in SAFETY.items()):raise ValueError('unsafe fusion')
    orig={g['group_id']:g for g in old['ranked_groups']};rank=r['ranked_groups'];ids=[g['representative_id'] for g in rank]
    if len(rank)!=len(orig) or set(g['group_id'] for g in rank)!=set(orig) or any(g!=orig[g['group_id']] for g in rank):raise ValueError('geometry changed')
    proposed=r['review_candidate_id']
    if proposed is not None and (not ids or proposed!=ids[0] or r['review_reasons'] or any(proposed!=row[k]['review_candidate_id'] for k in ('candidate_selection','comparative_selection','surface_ownership_selection','exterior_ownership_selection','local_continuity_selection'))):raise ValueError('review gate relaxed')
    cs=r['candidates'];prev=old['candidates']
    if len(cs)!=len(prev):raise ValueError('candidate count changed')
    for c,p in zip(cs,prev,strict=True):
        if any(c[k]!=p[k] for k in ('candidate_id','group_id','family')):raise ValueError('alignment changed')
        c['error']=dict(p['error'])
    es=[cs[i-1]['error'] for i in ids];oracle=min((c['error']['mean'] for c in cs),default=None)
    r['evaluation']=dict(oracle_mean=oracle,top1_error=es[0] if es else None,top3_best_mean=min((e['mean'] for e in es[:3]),default=None),top1_oracle_gap=es[0]['mean']-oracle if es else None,first_accurate_rank=next((i+1 for i,e in enumerate(es) if e['mean']<=.02),None),review_error=cs[proposed-1]['error'] if proposed is not None else None)
    row['fusion_selection']=r;return row


def evaluate_photo(image,annotation,*,detectors=None,parent=prior.evaluate_photo,ranker=rank_fusion):
    return evaluate_evidence(parent(image,annotation,detectors=detectors),ranker=ranker)


def metrics(rows):
    from autodocscanner.tools.pr10_validation import metrics as ranking_metrics
    pos=[r for r in rows if r['status']=='evaluated'];res=[r['fusion_selection'] for r in pos]
    m=ranking_metrics([dict(r,candidate_selection=r['fusion_selection']) for r in pos]);pairs=[(r['local_continuity_selection']['evaluation']['top1_error'],s['evaluation']['top1_error']) for r,s in zip(pos,res,strict=True)];pairs=[(a['mean'],b['mean']) for a,b in pairs if a is not None and b is not None]
    edges=[(s['candidates'][e['preferred']-1]['error']['mean'],s['candidates'][e['alternative']-1]['error']['mean']) for s in res for e in s['fusion_edges']]
    m.update(paired_pr103_count=len(pairs),top1_improved=sum(b<a for a,b in pairs),top1_regressed=sum(b>a for a,b in pairs),top1_unchanged=sum(b==a for a,b in pairs),top2_within_2pct=sum(s['evaluation']['first_accurate_rank'] in (1,2) for s in res),fusion_edge_count=len(edges),edge_preferred_lower_error=sum(a<b for a,b in edges),edge_preferred_higher_error=sum(a>b for a,b in edges),edge_equal_error=sum(a==b for a,b in edges),decision_statuses=dict(Counter(d['status'] for s in res for d in s['fusion_decisions'])),cycle_fallback_photos=sum(s['cycle_fallback'] for s in res))
    return m


def evaluate_folder(folder,annotations,role,*,evaluator=evaluate_photo):
    out=prior.evaluate_folder(folder,annotations,role,evaluator=evaluator);out['fusion_metrics']=metrics(out['photos']);out['mode']='positive_only_shadow_evidence_fusion_audit';out['note']='Existing observations fused without reference labels. Review gate cannot be relaxed; no automatic crop.';return out


def main(argv=None):
    p=argparse.ArgumentParser(description='PR10.4 evidence fusion audit');p.add_argument('folder',type=Path);p.add_argument('--annotations',type=Path,required=True);p.add_argument('--dataset-role',choices=('development','holdout'),required=True);a=p.parse_args(argv)
    try:out=evaluate_folder(a.folder,json.loads(a.annotations.read_text(encoding='utf-8-sig')),a.dataset_role)
    except (OSError,ValueError,TypeError,cv2.error):p.error('Dataset atau kontrak evaluasi tidak valid')
    print(json.dumps(out,indent=2,allow_nan=False));return 0 if out['evaluated_photo_count'] else 2

if __name__=='__main__':raise SystemExit(main())
