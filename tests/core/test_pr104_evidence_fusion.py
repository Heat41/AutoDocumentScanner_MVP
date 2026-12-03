"""Synthetic observations exercise fusion and its fail-closed boundary."""
import copy
import json
import pytest
from autodocscanner.core.pr104_evidence_fusion import rank_fusion, SAFETY
from autodocscanner.tools import pr104_validation as runner


def fixture():
    cs=[dict(candidate_id=i,group_id=i,family='synthetic',spatial_supported=True,joint_supported=False,centered_sides=0,displaced_sides=0,frame_limited_sides=0,heuristic_score=.5,structure_score=.8,boundary_score=.2,surface_score=.7) for i in (1,2)]
    base=dict(candidates=cs,ranked_groups=[dict(group_id=i,representative_id=i,member_ids=[i],any_joint_supported=False) for i in (1,2)],review_candidate_id=None,review_reasons=['manual'],**SAFETY)
    big=dict(tiles=30,core_fraction=.02,exterior_fraction=.94,state='exterior_like',area_relative_to_shared=.4,core_seed_ids=[])
    small=dict(tiles=0,core_fraction=None,exterior_fraction=None,state='unmeasured',area_relative_to_shared=.01,core_seed_ids=[])
    ep=[dict(a=1,b=2,state='measured',core_tiles=30,exterior_tiles=40,core_separation=.9,exterior_separation=.85,shared_core_seed_ids=[1],a_only=big,b_only=small)]
    def scale(t,sep):
        return dict(tile=t,a=dict(inner=dict(links=15,continuous=.1,separated=sep),sites=dict(total=20,core=0,exterior=2,unknown=18)),b=dict(inner=dict(links=0,continuous=None,separated=None),sites=dict(total=1,core=1,exterior=0,unknown=0)))
    lp=[dict(a=1,b=2,state='measured',a_fraction=.4,b_fraction=.01,shared_sites=30,scales=[scale(5,.6),scale(10,.8)])]
    return base,ep,lp,[]


def top(r):return r['ranked_groups'][0]['representative_id']


def test_unknown_does_not_veto_corroborated_exclusion():
    args=fixture();old=copy.deepcopy(args);r=rank_fusion(*args)
    assert top(r)==2 and len(r['fusion_edges'])==1 and r['review_candidate_id'] is None
    assert args==old and all(r[k] is v for k,v in SAFETY.items())


@pytest.mark.parametrize('change',['core_site','core_seed','weak_global','weak_local','boundary','tier','group_tier','small_tradeoff','no_shared','unmeasured','one_scale','prior_conflict'])
def test_abstain(change):
    b,e,l,p=fixture()
    if change=='core_site':l[0]['scales'][0]['a']['sites'].update(core=1,unknown=17)
    elif change=='core_seed':e[0]['a_only']['core_seed_ids']=[3]
    elif change=='weak_global':e[0]['a_only']['exterior_fraction']=.7
    elif change=='weak_local':l[0]['scales'][0]['a']['inner']['separated']=.4
    elif change=='boundary':b['candidates'][0]['centered_sides']=1
    elif change=='tier':b['candidates'][0]['joint_supported']=True
    elif change=='group_tier':b['ranked_groups'][0]['any_joint_supported']=True
    elif change=='small_tradeoff':e[0]['b_only']['area_relative_to_shared']=l[0]['b_fraction']=.06
    elif change=='no_shared':l[0]['shared_sites']=0
    elif change=='unmeasured':e[0]['state']='unresolved_surfaces'
    elif change=='one_scale':l[0]['scales'].pop()
    elif change=='prior_conflict':p.append(dict(preferred=1,alternative=2))
    r=rank_fusion(b,e,l,p);assert top(r)==1 and not r['fusion_edges']


def test_reversed_pair_orientation():
    b,e,l,p=fixture();q=l[0];q['a'],q['b']=q['b'],q['a'];q['a_fraction'],q['b_fraction']=q['b_fraction'],q['a_fraction']
    for s in q['scales']:s['a'],s['b']=s['b'],s['a']
    assert top(rank_fusion(b,e,l,p))==2


def test_duplicate_member_not_vote():
    b,e,l,p=fixture();b['candidates'].append(dict(b['candidates'][0],candidate_id=3));b['ranked_groups'][0]['member_ids'].append(3);p.append(dict(preferred=3,alternative=2))
    r=rank_fusion(b,e,l,p);assert top(r)==2 and r['nonrepresentative_prior_edges']==1 and len(r['candidates'])==3


def test_cycle_fallback_and_review_veto():
    b,e,l,p=fixture();b['candidates'].append(dict(b['candidates'][0],candidate_id=3,group_id=3));b['ranked_groups'].append(dict(group_id=3,representative_id=3,member_ids=[3],any_joint_supported=False));p.extend([dict(preferred=1,alternative=3),dict(preferred=3,alternative=2)])
    b.update(review_candidate_id=1,review_reasons=[]);r=rank_fusion(b,e,l,p);assert r['cycle_fallback'] and top(r)==1 and r['review_candidate_id'] is None


def test_review_veto():
    b,e,l,p=fixture();b.update(review_candidate_id=1,review_reasons=[]);r=rank_fusion(b,e,l,p);assert top(r)==2 and r['review_candidate_id'] is None


@pytest.mark.parametrize('change',['unsafe','duplicate','bad_count','area_mismatch','invalid_edge'])
def test_invalid(change):
    b,e,l,p=fixture()
    if change=='unsafe':b['auto_crop_allowed']=True
    elif change=='duplicate':e.append(e[0])
    elif change=='bad_count':l[0]['scales'][0]['a']['sites']['unknown']=17
    elif change=='area_mismatch':l[0]['a_fraction']=.5
    elif change=='invalid_edge':p.append(dict(preferred=3,alternative=2))
    with pytest.raises(ValueError):rank_fusion(b,e,l,p)


def make_row(errors):
    b,e,l,p=fixture()
    for c,v in zip(b['candidates'],errors):c['error']=dict(mean=v,max=v*1.2)
    b['reference_control']={'sentinel':'label'}
    row={k:copy.deepcopy(b) for k in ('candidate_selection','comparative_selection','surface_ownership_selection','exterior_ownership_selection','local_continuity_selection')};row['status']='evaluated'
    row['comparative_selection']['comparative_edges']=p;row['surface_ownership_selection']['ownership_edges']=[];row['exterior_ownership_selection'].update(ownership_pairs=e,ownership_edges=[]);row['local_continuity_selection'].update(local_pairs=l,local_edges=[])
    return row


def test_runner_label_isolation_and_parent_preserved():
    calls=[]
    def ranker(*a):
        s=json.dumps(a,sort_keys=True);assert 'error' not in s and 'reference' not in s;calls.append(s);return rank_fusion(*a)
    for errors in ((.12,.01),(.01,.12)):
        row=make_row(errors);before=copy.deepcopy(row);runner.evaluate_photo(None,None,parent=lambda *a,**k:row,ranker=ranker);assert all(row[k]==v for k,v in before.items());assert row['fusion_selection']['evaluation']['top1_error']['mean']==errors[1]
    assert calls[0]==calls[1]


def test_runner_no_new_review():
    with pytest.raises(ValueError):runner.evaluate_evidence(make_row((.1,.01)),ranker=lambda *a:{**rank_fusion(*a),'review_candidate_id':2,'review_reasons':[]})
    assert runner.evaluate_evidence({'status':'skipped'})=={'status':'skipped'}
