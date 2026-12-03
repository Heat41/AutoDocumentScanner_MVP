"""Synthetic geometry, local surfaces, safety and evaluation isolation."""
import copy
import json
import numpy as np
import pytest
from test_pr102_exterior_ownership import scene, report, rectangle
from autodocscanner.core.pr103_local_continuity import rank_local, SAFETY, _sites
from autodocscanner.tools import pr103_validation as runner
from autodocscanner.tools.pr102_exterior_validation import evaluate_evidence as exterior


def top(r):return r['ranked_groups'][0]['representative_id']


@pytest.mark.parametrize('angle,scale,perspective',[(0,1,False),(17,1,False),(-32,1,False),(90,1,False),(0,2,False),(0,.8,False),(0,1,True)])
def test_remove_exterior(angle,scale,perspective):
    args=scene('oversize',angle,scale,perspective);before=args[0].copy();r=rank_local(*args)
    assert top(r)==2 and r['local_edges'][0]['reason']=='locally_exterior_fringe'
    assert np.array_equal(before,args[0]) and all(r[k] is v for k,v in SAFETY.items())
    assert r['review_candidate_id'] is None


def test_recover_connected_structure():
    r=rank_local(*scene('undersize',scale=2));assert top(r)==2 and r['local_edges'][0]['reason']=='locally_connected_recovery'


def test_conflicting_scales_stay_unknown():
    r=rank_local(*scene('undersize'));assert top(r)==1 and not r['local_edges']


def test_flat_unknown():
    a=scene();a[0][:]=128;assert top(rank_local(*a))==1


def test_seed_groups_mixed_across_boundary():
    a=scene();a[2][1]['points']=np.vstack([a[2][1]['points'],a[2][2]['points']]);a[3]['candidates'][1]['outside_seed_ids'].remove(2);a[3]['candidates'][1]['crossing_seed_ids'].append(2)
    assert top(rank_local(*a))==2


def test_deduplicate_sites():
    a=scene();r=rank_local(*a);a[2][0]['points']=np.repeat(a[2][0]['points'],10,axis=0);assert rank_local(*a)['local_pairs']==r['local_pairs']


def test_no_recovery_without_crossing():
    a=scene('undersize',scale=2);r=a[3]['candidates'][0];r['outside_seed_ids']+=r['crossing_seed_ids'];r['crossing_seed_ids']=[]
    assert top(rank_local(*a))==1


def test_preserve_joint_and_centered():
    a=scene();a[4]['candidates'][0]['joint_supported']=True;assert top(rank_local(*a))==1
    a=scene();a[4]['candidates'][0]['centered_sides']=2;assert top(rank_local(*a))==1


def test_no_new_displacement():
    a=scene();a[4]['candidates'][1]['displaced_sides']=1;assert top(rank_local(*a))==1


def test_review_veto():
    a=scene();a[4]['review_candidate_id']=1;a[4]['review_reasons']=[];r=rank_local(*a);assert top(r)==2 and r['review_candidate_id'] is None


def test_no_observed_exterior():
    a=scene();a[1][0]['corners']=rectangle(0,0,639,479);assert not rank_local(*a)['local_edges']


@pytest.mark.parametrize('mutation',['unsafe','membership','alignment','group','seed','quad'])
def test_invalid_contract(mutation):
    a=scene()
    if mutation=='unsafe':a[4]['auto_crop_allowed']=True
    elif mutation=='membership':a[3]['candidates'][0]['outside_seed_ids'].append(1)
    elif mutation=='alignment':a[1][0]['family']='wrong'
    elif mutation=='group':a[4]['ranked_groups'][0]['member_ids']=[1,2]
    elif mutation=='seed':a[2][0]['points'][0,0]=np.nan
    elif mutation=='quad':a[1][0]['corners'][:]=0
    with pytest.raises(ValueError):rank_local(*a)


def test_runner_preserves_prior_and_strips_labels():
    calls=[]
    def ranker(image,raw,seeds,a,b):
        calls.append(json.dumps([a,b],sort_keys=True));assert 'error' not in calls[-1] and 'reference' not in calls[-1]
        return rank_local(image,raw,seeds,a,b)
    for errs in ((.12,.01),(.01,.12)):
        im,row,raw,seeds=report(errs);exterior(im,row,raw,seeds)
        old=copy.deepcopy(row['exterior_ownership_selection']);runner.evaluate_evidence(im,row,raw,seeds,ranker=ranker)
        assert row['exterior_ownership_selection']==old
        result=row['local_continuity_selection'];assert result['evaluation']['top1_error']['mean']==errs[1]
        assert 'corners' not in json.dumps(result) and 'points' not in json.dumps(result)
    assert calls[0]==calls[1]


def test_skip_and_unsafe_runner():
    assert runner.evaluate_photo(None,None,parent=lambda *_:({'status':'skipped'},[],[]))=={'status':'skipped'}
    im,row,raw,seeds=report();exterior(im,row,raw,seeds)
    with pytest.raises(ValueError):runner.evaluate_evidence(im,row,raw,seeds,ranker=lambda *a:{**rank_local(*a),'auto_select':2})
