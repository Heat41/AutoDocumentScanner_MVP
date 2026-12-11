"""Synthetic evidence fixtures, no personal data or reference-driven ranking."""
import copy
import json
import pytest
from autodocscanner.core.pr10_candidate_selection import rank_candidates, SAFETY
from autodocscanner.tools.pr10_validation import evaluate_evidence, evaluate_photo, metrics


def scene(specs):
    a=[]; b=[]; groups={}
    for i,s in enumerate(specs):
        gid=s.get('group',i+1); n=s.get('centered',4); spatial=s.get('spatial',True)
        full=s.get('joint',spatial and n==4); family=s.get('family','synthetic')
        common=dict(candidate_id=i+1,group_id=gid,family=family)
        states=['centered_transition']*n+['unresolved']*(4-n)
        if s.get('frame'):states[-1]='frame_limited'
        a.append(dict(**common,sides=[dict(state=st,center_coverage=s.get('coverage',.9) if st=='centered_transition' else .2) for st in states]))
        b.append(dict(**common,spatial_structure_supported=spatial,spatial_joint_supported=full,
            occupied_tiles=s.get('tiles',13 if spatial else 3),occupied_quadrants=4 if spatial else 1,
            hull_union_fraction=s.get('hull',.5 if spatial else .03),axis_spans=[.7,.8] if spatial else [.1,.2],
            measured_neighbor_pairs=s.get('pairs',24),surface_neighbor_agreement=s.get('agreement',.9)))
        groups.setdefault(gid,[]).append(i)
    g=[dict(group_id=k,members=v) for k,v in groups.items()]
    return dict(candidates=a,groups=copy.deepcopy(g),**SAFETY),dict(candidates=b,groups=copy.deepcopy(g),**SAFETY)


def ranking(specs):return rank_candidates(*scene(specs))


def test_spatial_document_over_strong_competing_boundary():
    r=ranking([{'spatial':False},{'group':2}]);assert r['ranked_groups'][0]['representative_id']==2
    assert r['review_candidate_id']==2 and r['review_status']=='shadow_review_proposal'
    assert all(r[k] is v for k,v in SAFETY.items())


def test_duplicate_count_not_votes():
    a={'group':1,'centered':1}; b={'group':2}; r=ranking([a,b]); d=ranking([a,b]+[a]*20)
    assert [g['group_id'] for g in r['ranked_groups']]==[2,1]==[g['group_id'] for g in d['ranked_groups']]
    assert r['score_margin']==d['score_margin'] and len(d['candidates'])==22


def test_best_member_not_average():
    r=ranking([{'group':1,'spatial':False},{'group':1},{'group':2,'spatial':False}]);assert r['ranked_groups'][0]['representative_id']==2
    assert r['ranked_groups'][0]['member_ids']==[1,2]


def test_competing_complete_groups_veto():
    r=ranking([{}, {'tiles':6,'coverage':.6,'hull':.15}]);assert r['review_candidate_id'] is None
    assert 'competing_joint_group' in r['review_reasons']


def test_competing_joint_member_not_representative_veto():
    r=ranking([{}, {'group':2,'joint':True,'tiles':6,'hull':.13,'coverage':.6}, {'group':2,'joint':False,'tiles':16,'hull':.9,'coverage':1.}]);assert r['ranked_groups'][1]['any_joint_supported']
    assert r['review_candidate_id'] is None


def test_partial_and_frame_fallback():
    r=ranking([{'centered':2,'frame':True,'joint':False}]);assert r['review_candidate_id'] is None
    assert set(r['review_reasons'])=={'incomplete_joint_evidence','frame_limited'}


def test_small_margin():
    r=ranking([{}, {'joint':False,'coverage':.89}]);assert r['review_candidate_id'] is None
    assert 'insufficient_score_margin' in r['review_reasons']


def test_exact_tie_deterministic_and_safe():
    r=ranking([{},{}]);assert r['ranked_groups'][0]['representative_id']==1 and r['score_margin']==0
    assert r['review_candidate_id'] is None


def test_empty():
    r=ranking([]);assert r['review_reasons']==['no_candidates'] and r['review_candidate_id'] is None
    assert metrics([])['top1_error']['mean'] is None


def test_no_spatial():
    r=ranking([{'spatial':False}]);assert r['review_candidate_id'] is None


def test_missing_surface_is_neutral():
    r=ranking([{'pairs':0,'agreement':None}]);assert r['candidates'][0]['surface_score']==.5


@pytest.mark.parametrize('mutation',['unsafe','alignment','group','nan','bad_count','inconsistent_joint','bad_state','missing_surface'])
def test_invalid_contract(mutation):
    a,b=scene([{}])
    if mutation=='unsafe':b['auto_crop_allowed']=True
    elif mutation=='alignment':b['candidates'][0]['family']='wrong'
    elif mutation=='group':b['groups'][0]['members']=[0,0]
    elif mutation=='nan':b['candidates'][0]['hull_union_fraction']=float('nan')
    elif mutation=='bad_count':b['candidates'][0]['occupied_tiles']=17
    elif mutation=='inconsistent_joint':b['candidates'][0]['spatial_structure_supported']=False
    elif mutation=='bad_state':a['candidates'][0]['sides'][0]['state']='unknown'
    elif mutation=='missing_surface':b['candidates'][0]['surface_neighbor_agreement']=None
    with pytest.raises(ValueError):rank_candidates(a,b)


def report(errors):
    a,b=scene([{'group':1},{'group':1,'coverage':.8},{'group':2,'spatial':False},{'group':3,'centered':1}])
    for r in (a,b):
        r['reference_control']={'secret':'reference'}
        for c,e in zip(r['candidates'],errors):c['error']={'mean':e,'max':e*1.2}
    return dict(status='evaluated',reconciliation=a,spatial_verification=b,baselines={'stable':{'error':{'mean':.05,'max':.06}}})


def test_annotation_independence_and_metrics():
    calls=[]
    def ranker(a,b):
        raw=json.dumps([a,b]);assert 'error' not in raw and 'reference' not in raw
        calls.append(raw);return rank_candidates(a,b)
    a=evaluate_evidence(report([.03,.01,.2,.015]),ranker=ranker)
    b=evaluate_evidence(report([.01,.03,.2,.04]),ranker=ranker)
    assert calls[0]==calls[1]
    assert a['candidate_selection']['evaluation']['top1_error']['mean']==.03
    assert a['candidate_selection']['evaluation']['top3_best_mean']==.015
    assert a['candidate_selection']['evaluation']['oracle_mean']==.01
    m=metrics([a,b]);assert m['top1_within_2pct']==1 and m['top3_within_2pct']==2 and m['candidate_count']==8
    assert m['paired_top1_improved']==2


def test_runner_parent_contract_and_skipped():
    a=evaluate_photo(None,None,parent=lambda i,r,detectors:report([.01,.02,.2,.04]));assert a['candidate_selection']['evaluation']['top1_error']['mean']==.01
    assert evaluate_photo(None,None,parent=lambda i,r,detectors:{'status':'skipped'})=={'status':'skipped'}


def test_unsafe_ranker_and_changed_groups():
    with pytest.raises(ValueError):evaluate_evidence(report([.01]*4),ranker=lambda a,b:{**rank_candidates(a,b),'auto_select':1})
    with pytest.raises(ValueError):evaluate_evidence(report([.01]*4),ranker=lambda a,b:{**rank_candidates(a,b),'ranked_groups':[]})
