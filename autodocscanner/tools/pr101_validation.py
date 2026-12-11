"""Positive-only comparative ranking audit; preserves the PR10 report."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import cv2
from autodocscanner.core.pr101_comparative_ranking import rank_comparative
from autodocscanner.tools import pr10_validation as prior


def evaluate_evidence(row,*,ranker=rank_comparative):
    if row['status']!='evaluated':return row
    if 'candidate_selection' not in row:prior.evaluate_evidence(row)
    # Keep the old ranking as a distinct result. Reuse PR10's evaluation checks.
    old=row['candidate_selection']; source=row['reconciliation']
    def compare(a,b):
        for c,s in zip(a['candidates'],source['candidates'],strict=True):
            for k in ('enclosed_seed_ids','crossing_seed_ids','outside_seed_ids'):
                c[k]=list(s[k])
        a['nested_relations']=[{k:r[k] for k in ('a','b','kind','inner_candidate_id')} for r in source['nested_relations']]
        return ranker(a,b)
    working=dict(row)
    prior.evaluate_evidence(working,ranker=compare)
    result=working['candidate_selection']
    if result['review_candidate_id'] is not None and result['review_candidate_id']!=old['review_candidate_id']:
        raise ValueError('review gate relaxed')
    row['comparative_selection']=result
    return row


def evaluate_photo(image,annotation,*,detectors=None,parent=None,ranker=rank_comparative):
    if parent is None:parent=prior.evaluate_photo
    return evaluate_evidence(parent(image,annotation,detectors=detectors),ranker=ranker)


def metrics(rows):
    pos=[r for r in rows if r['status']=='evaluated']
    result=prior.metrics([dict(r,candidate_selection=r['comparative_selection']) for r in pos])
    pairs=[(r['candidate_selection']['evaluation']['top1_error'],r['comparative_selection']['evaluation']['top1_error']) for r in pos]
    pairs=[(a['mean'],b['mean']) for a,b in pairs if a is not None and b is not None]
    result.update(paired_pr10_count=len(pairs),top1_improved=sum(b<a for a,b in pairs),top1_regressed=sum(b>a for a,b in pairs),
                  top1_unchanged=sum(a==b for a,b in pairs),comparative_edge_count=sum(len(r['comparative_selection']['comparative_edges']) for r in pos),
                  photos_with_comparison=sum(bool(r['comparative_selection']['comparative_edges']) for r in pos),
                  top1_id_changed=sum(r['comparative_selection']['baseline_top_id']!=(r['comparative_selection']['ranked_groups'][0]['representative_id'] if r['comparative_selection']['ranked_groups'] else None) for r in pos))
    return result


def evaluate_folder(folder,annotations,role,*,evaluator=evaluate_photo):
    out=prior.evaluate_folder(folder,annotations,role,evaluator=evaluator)
    out['comparative_selection_metrics']=metrics(out['photos'])
    out['mode']='positive_only_shadow_comparative_ranking_audit'
    out['note']='PR10 retained. Comparative partial order over shared seed enclosure and observed side evidence. Available alternatives use PR10 priority. No relaxed review gate, automatic selection or crop.'
    return out


def main(argv=None):
    p=argparse.ArgumentParser(description='PR10.1 positive-only comparative audit')
    p.add_argument('folder',type=Path);p.add_argument('--annotations',type=Path,required=True);p.add_argument('--dataset-role',choices=('development','holdout'),required=True);a=p.parse_args(argv)
    try:out=evaluate_folder(a.folder,json.loads(a.annotations.read_text(encoding='utf-8-sig')),a.dataset_role)
    except (OSError,ValueError,TypeError,cv2.error):p.error('Dataset atau kontrak evaluasi tidak valid')
    print(json.dumps(out,indent=2,allow_nan=False));return 0 if out['evaluated_photo_count'] else 2


if __name__=='__main__':raise SystemExit(main())
