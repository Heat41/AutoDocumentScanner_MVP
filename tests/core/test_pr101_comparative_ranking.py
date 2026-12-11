"""Synthetic comparative evidence; no real images or annotations."""
import json
import pytest
from test_pr10_candidate_selection import scene, report
from autodocscanner.core.pr101_comparative_ranking import rank_comparative
from autodocscanner.core.pr10_candidate_selection import rank_candidates,SAFETY
from autodocscanner.tools.pr101_validation import evaluate_evidence, evaluate_photo, metrics


def evidence(specs,membership,nested=()):
    a,b=scene(specs)
    all_ids=set().union(*(set(i)|set(c) for i,c in membership))
    for row,(i,c) in zip(a['candidates'],membership,strict=True):
        row.update(enclosed_seed_ids=list(i),crossing_seed_ids=list(c),outside_seed_ids=sorted(all_ids-set(i)-set(c)))
    a['nested_relations']=[dict(a=x,b=y,inner_candidate_id=z,kind='nested') for x,y,z in nested]
    return a,b


def order(r):return [g['representative_id'] for g in r['ranked_groups']]


def test_recovered_crossing_beats_slight_score_advantage():
    a,b=evidence([{'centered':1,'agreement':1.},{'centered':1,'agreement':.8}], [([1,2],[3]),([1,2,3],[])])
    assert order(rank_candidates(a,b))==[1,2]
    r=rank_comparative(a,b);assert order(r)==[2,1] and r['comparative_edges']==[dict(preferred=2,alternative=1)]
    assert r['review_candidate_id'] is None


@pytest.mark.parametrize('membership,nested',[
    ([([1,2],[]),([1,2,3],[])],()), # new unrelated outside seed
    ([([1,2],[3]),([1,2],[])],()), # crossing removed by exclusion
    ([([1,2],[3]),([1,2,3],[])],((1,2,1),)), # larger nested region only
    ([([1,2],[]),([3,4],[])],()), # disjoint objects
    ([([1,2],[3]),([2,3],[])],()), # loss of previously enclosed
])
def test_incomparable_retains_baseline(membership,nested):
    a,b=evidence([{'centered':1},{'centered':1}],membership,nested)
    r=rank_comparative(a,b);assert not r['comparative_edges'];assert order(r)==order(rank_candidates(a,b))


def test_nested_with_additional_boundary_support():
    a,b=evidence([{'centered':1},{'centered':2}], [([1,2],[3]),([1,2,3],[])],[(1,2,1)])
    assert rank_comparative(a,b)['comparative_edges']==[dict(preferred=2,alternative=1)]


def test_missing_not_resolved_contradiction():
    a,b=evidence([{'centered':1},{'centered':1}], [([1,2],[])]*2)
    a['candidates'][0]['sides'][1]['state']='displaced_transition'
    assert not rank_comparative(a,b)['comparative_edges']
    a['candidates'][1]['sides'][1]['state']='centered_transition'
    assert rank_comparative(a,b)['comparative_edges']==[dict(preferred=2,alternative=1)]


def test_loss_of_centered_evidence_prevents_promotion():
    a,b=evidence([{'centered':2},{'centered':1}], [([1,2],[3]),([1,2,3],[])])
    assert not rank_comparative(a,b)['comparative_edges']


def test_frame_limit_not_rewarded():
    a,b=evidence([{'centered':1},{'centered':1,'frame':True}], [([1,2],[3]),([1,2,3],[])])
    assert not rank_comparative(a,b)['comparative_edges']


def test_duplicates_keep_group_count_and_no_votes():
    specs=[{'group':1,'centered':1,'agreement':1.},{'group':2,'centered':1,'agreement':.8}]
    mem=[([1,2],[3]),([1,2,3],[])]
    a,b=evidence(specs,mem);r=rank_comparative(a,b)
    c,d=evidence(specs+[specs[0]]*10,mem+[mem[0]]*10);s=rank_comparative(c,d)
    assert [g['group_id'] for g in r['ranked_groups']]==[g['group_id'] for g in s['ranked_groups']]==[2,1]
    assert len(s['candidates'])==12


def test_intragroup_alternative_retained():
    a,b=evidence([{'group':1,'centered':1,'agreement':1.},{'group':1,'centered':1,'agreement':.8}], [([1,2],[3]),([1,2,3],[])])
    r=rank_comparative(a,b);assert order(r)==[2];assert r['ranked_groups'][0]['member_ids']==[1,2]


def test_approved_gate_unchanged_and_no_auto():
    a,b=evidence([{}, {'spatial':False}], [([1,2],[]),([],[])])
    r=rank_comparative(a,b);assert r['review_candidate_id']==rank_candidates(a,b)['review_candidate_id']==1
    assert all(r[k] is v for k,v in SAFETY.items())


def test_never_change_approved_id():
    a,b=evidence([{'group':1,'agreement':1.},{'group':1,'agreement':.8}], [([1,2],[3]),([1,2,3],[])])
    assert rank_candidates(a,b)['review_candidate_id']==1
    r=rank_comparative(a,b);assert order(r)==[2];assert r['review_candidate_id'] is None
    assert 'comparative_top_changed' in r['review_reasons']


@pytest.mark.parametrize('mutation',['duplicate','overlap','unknown','relation','unsafe'])
def test_invalid_evidence(mutation):
    a,b=evidence([{},{}],[([1,2],[3]),([1,2,3],[])])
    if mutation=='duplicate':a['candidates'][0]['enclosed_seed_ids']=[1,1]
    elif mutation=='overlap':a['candidates'][0]['crossing_seed_ids']=[1,3]
    elif mutation=='unknown':a['candidates'][0]['outside_seed_ids']=[9]
    elif mutation=='relation':a['nested_relations']=[dict(a=1,b=4,inner_candidate_id=1,kind='nested')]
    elif mutation=='unsafe':b['auto_crop_allowed']=True
    with pytest.raises(ValueError):rank_comparative(a,b)


def fixture(errors):
    r=report(errors);a=r['reconciliation'];a['nested_relations']=[]
    for c in a['candidates']:c.update(enclosed_seed_ids=[1,2],crossing_seed_ids=[],outside_seed_ids=[])
    return r


def test_runner_annotation_independence_preserves_parent():
    calls=[]
    def ranker(a,b):
        s=json.dumps([a,b]);assert 'error' not in s and 'reference' not in s;calls.append(s);return rank_comparative(a,b)
    a=evaluate_evidence(fixture([.03,.01,.2,.015]),ranker=ranker)
    b=evaluate_evidence(fixture([.01,.03,.2,.04]),ranker=ranker)
    assert calls[0]==calls[1];assert a['candidate_selection']['evaluation']==a['comparative_selection']['evaluation']
    m=metrics([a,b]);assert m['paired_pr10_count']==2 and m['top1_unchanged']==2
    assert m['candidate_count']==8 and m['top1_within_2pct']==1


def test_runner_parent_skipped_and_empty():
    r=evaluate_photo(None,None,parent=lambda i,a,detectors:fixture([.01]*4));assert r['comparative_selection']['evaluation']['top1_error']['mean']==.01
    assert evaluate_photo(None,None,parent=lambda i,a,detectors:{'status':'skipped'})=={'status':'skipped'}
    assert metrics([])['top1_measured']==0
    a,b=evidence([],[]);assert rank_comparative(a,b)['review_reasons']==['no_candidates']


def test_runner_rejects_relaxed_gate():
    r=fixture([.01]*4)
    # Both members of group one lack joint evidence.
    for i in (0,1):
        r['reconciliation']['candidates'][i]['sides'][0]['state']='frame_limited'
        r['spatial_verification']['candidates'][i]['spatial_joint_supported']=False
    def bad(a,b):
        s=rank_comparative(a,b);s['review_candidate_id']=s['ranked_groups'][0]['representative_id'];s['review_reasons']=[];return s
    with pytest.raises(ValueError):evaluate_evidence(r,ranker=bad)
