"""Positive synthetic cards, competing physical edges and fail-closed integration."""
import copy
import json
import cv2
import numpy as np
import pytest
from test_pr102_exterior_ownership import scene, report
from autodocscanner.core.pr102_exterior_ownership import rank_ownership, SAFETY
from autodocscanner.core.pr105_document_completeness import rank_completeness, _paired_edges, _edge_vote
from autodocscanner.tools import pr105_validation as runner
from autodocscanner.tools import pr104_validation as fusion
from autodocscanner.tools import pr103_validation as local
from autodocscanner.tools import pr102_exterior_validation as exterior


def fixture():
    a=scene('undersize');return (*a,rank_ownership(*a)['ownership_pairs'],[])


def top(r):return r['ranked_groups'][0]['representative_id']


@pytest.mark.parametrize('angle,scale,perspective',[(0,1,False),(17,1,False),(-32,1,False),(90,1,False),(0,2,False),(0,.8,False),(0,1,True)])
def test_recovered_card(angle,scale,perspective):
    a=scene('undersize',angle,scale,perspective);before=a[0].copy();r=rank_completeness(*a,rank_ownership(*a)['ownership_pairs'],[])
    assert top(r)==2 and r['completeness_edges']==[dict(preferred=2,alternative=1,reason='supported_extension')]
    assert np.array_equal(a[0],before) and all(r[k] is v for k,v in SAFETY.items()) and r['review_candidate_id'] is None


def test_mixed_surface_with_positive_support():
    a=fixture();a[5][0]['b_only'].update(core_fraction=.45,exterior_fraction=.1,state='mixed_or_unknown');assert top(rank_completeness(*a))==2


def test_ambiguous_surface_without_distinct_edge():
    a=fixture();a[0][:]=128;assert not rank_completeness(*a)['completeness_edges']


def test_external_fringe_not_promoted():
    a=scene('oversize');r=rank_completeness(*a,rank_ownership(*a)['ownership_pairs'],[]);assert not r['completeness_edges']


def test_smaller_physical_edge_veto():
    a=fixture();a[0][:,400:]=a[0][:,0:1];r=rank_completeness(*a);assert top(r)==1 and not r['completeness_edges']


def test_partial_observation_supported():
    # Top portion is hidden by the photo border; the common right-side portion remains visible.
    a=fixture();cut=185;q=[c['corners'].copy()-np.array([0,cut]) for c in a[1]]
    lab=cv2.cvtColor(a[0][cut:],cv2.COLOR_BGR2LAB).astype(np.float32)
    sides=_paired_edges(lab,q[1],q[0]);assert _edge_vote(sides)=='supported_extension'
    assert max(v['observed'] for s in sides for v in s.get('scales',[]))<32


def test_unobservable_edge_does_not_vote():
    a=fixture();q=[c['corners'].copy() for c in a[1]];q[0][1:3,0]=620;q[1][1:3,0]=639
    lab=cv2.cvtColor(a[0],cv2.COLOR_BGR2LAB).astype(np.float32);assert _edge_vote(_paired_edges(lab,q[1],q[0]))=='unresolved_edge'


@pytest.mark.parametrize('change',['tier','group_tier','boundary','displaced','weak_surface','unmeasured','no_shared','prior_conflict','no_crossing','lost_group'])
def test_abstain(change):
    a=fixture();rec,b,e,p=a[3:];own=e[0]['b_only']
    if change=='tier':b['candidates'][0]['joint_supported']=True
    elif change=='group_tier':b['ranked_groups'][0]['any_joint_supported']=True
    elif change=='boundary':b['candidates'][0]['centered_sides']=2
    elif change=='displaced':b['candidates'][1]['displaced_sides']=1
    elif change=='weak_surface':own.update(core_fraction=.4,exterior_fraction=.3,state='mixed_or_unknown')
    elif change=='unmeasured':e[0]['state']='unresolved_surfaces'
    elif change=='no_shared':e[0]['shared_core_seed_ids']=[]
    elif change=='prior_conflict':p.append(dict(preferred=1,alternative=2))
    elif change=='no_crossing':r=rec['candidates'][0];r['outside_seed_ids']+=r['crossing_seed_ids'];r['crossing_seed_ids']=[]
    elif change=='lost_group':r=rec['candidates'][1];r['enclosed_seed_ids'].remove(3);r['outside_seed_ids'].append(3)
    r=rank_completeness(*a);assert top(r)==1 and not r['completeness_edges']


def test_duplicate_points_no_extra_votes():
    a=fixture();r=rank_completeness(*a);a[2][0]['points']=np.repeat(a[2][0]['points'],5,axis=0);assert rank_completeness(*a)['completeness_decisions']==r['completeness_decisions']


def test_reversed_pair():
    a=fixture();p=a[5][0];p['a'],p['b']=p['b'],p['a'];p['a_only'],p['b_only']=p['b_only'],p['a_only'];assert top(rank_completeness(*a))==2


def test_review_conflict():
    a=fixture();a[4].update(review_candidate_id=1,review_reasons=[]);r=rank_completeness(*a);assert top(r)==2 and r['review_candidate_id'] is None


@pytest.mark.parametrize('change',['unsafe','bad_group','bad_member','duplicate_pair','area_disagree','bad_quad'])
def test_invalid(change):
    a=fixture()
    if change=='unsafe':a[4]['auto_crop_allowed']=True
    elif change=='bad_group':a[4]['ranked_groups'][0]['member_ids']=[1,2]
    elif change=='bad_member':a[3]['candidates'][0]['outside_seed_ids'].append(1)
    elif change=='duplicate_pair':a[5].append(a[5][0])
    elif change=='area_disagree':a[5][0]['b_only']['area_relative_to_shared']+=.01
    elif change=='bad_quad':a[1][0]['corners'][:]=0
    with pytest.raises(ValueError):rank_completeness(*a)


def test_runner_isolation():
    calls=[]
    def ranker(image,raw,seeds,rec,base,ep,edges):
        s=json.dumps([rec,base,ep,edges],sort_keys=True);assert 'error' not in s and 'reference' not in s;calls.append(s);return rank_completeness(image,raw,seeds,rec,base,ep,edges)
    for err in ((.12,.01),(.01,.12)):
        im,row,raw,seeds=report(err)
        row['surface_ownership_selection']['ownership_edges']=[];row['comparative_selection']['comparative_edges']=[];row['candidate_selection']=copy.deepcopy(row['comparative_selection'])
        rec,_=exterior._runtime(row);exterior.evaluate_evidence(im,row,raw,seeds);local.evaluate_evidence(im,row,raw,seeds);fusion.evaluate_evidence(row);before=copy.deepcopy(row)
        runner.evaluate_evidence(im,row,raw,seeds,rec,ranker=ranker);assert all(row[k]==v for k,v in before.items());assert row['completeness_selection']['evaluation']['top1_error']['mean']==err[1]
    assert calls[0]==calls[1]


def test_skip():
    assert runner.evaluate_photo(None,None,parent=lambda *a,**k:{'status':'skipped'})=={'status':'skipped'}


@pytest.mark.parametrize('delta',[30,45,60])
def test_heterogeneous_card_new_evidence(delta):
    a=scene('undersize');im=a[0]
    # A colored internal print panel on the recovered portion, with a visible physical edge.
    im[140:235,405:475]=np.clip(im[140:235,405:475].astype(np.int16)+np.array([-delta,0,delta]),0,255).astype(np.uint8)
    e=rank_ownership(*a);assert e['ownership_pairs'][0]['b_only']['state']=='mixed_or_unknown' and not e['ownership_edges']
    assert top(rank_completeness(*a,e['ownership_pairs'],[]))==2


def test_actual_local_capture_wrapper():
    im,row,raw,seeds=report();row['surface_ownership_selection']['ownership_edges']=[];row['comparative_selection']['comparative_edges']=[];row['candidate_selection']=copy.deepcopy(row['comparative_selection']);calls=[]
    def parent(image,annotation,*,detectors,ranker):
        calls.append('local');return local.evaluate_photo(image,annotation,detectors=detectors,parent=lambda *_:(row,raw,seeds),ranker=ranker)
    result=runner.evaluate_photo(im,None,parent=parent)
    assert calls==['local'] and result['fusion_selection']['evaluation']['top1_error']==result['completeness_selection']['evaluation']['top1_error']
    assert all(result['completeness_selection'][k] is v for k,v in SAFETY.items())


def test_previous_order_preserved_on_unresolved_evidence():
    a=fixture();a[0][:]=128;a[4]['ranked_groups'].reverse();a[6].append(dict(preferred=2,alternative=1));r=rank_completeness(*a)
    assert top(r)==2 and not r['completeness_edges']


def test_prior_cycle_fails_closed():
    a=fixture();raw,rec,b=a[1],a[3],a[4];raw.append(copy.deepcopy(raw[0]));rec['candidates'].append(dict(rec['candidates'][0],candidate_id=3,group_id=3));b['candidates'].append(dict(b['candidates'][0],candidate_id=3,group_id=3));b['ranked_groups'].append(dict(group_id=3,representative_id=3,member_ids=[3],any_joint_supported=False))
    a[6].extend([dict(preferred=1,alternative=3),dict(preferred=3,alternative=2)]);b.update(review_candidate_id=1,review_reasons=[])
    r=rank_completeness(*a);assert r['cycle_fallback'] and top(r)==1 and r['review_candidate_id'] is None
