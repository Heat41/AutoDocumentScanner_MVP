"""Synthetic positive scenes and safety failures; no real identity data."""
import copy
import json
import cv2
import numpy as np
import pytest
from autodocscanner.core.pr102_exterior_ownership import rank_ownership, SAFETY, _order
from autodocscanner.tools.pr102_exterior_validation import evaluate_evidence, evaluate_photo, _runtime


def rectangle(x,y,w,h):return np.float32([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])


def scene(mode='oversize', angle=0, scale=1, perspective=False):
    im=np.full((480,640,3),(75,105,145),np.uint8)
    # Repeated printed-like shapes on two surfaces, not actual text.
    for y in range(8,480,20):
        for x in range(8,640,24):cv2.rectangle(im,(x,y),(x+5,y+3),(50,75,105),-1)
    card=rectangle(160,135,320,210)
    cv2.fillConvexPoly(im,card.astype(int),(215,195,170))
    for y in range(155,330,20):
        for x in range(180,465,25):cv2.rectangle(im,(x,y),(x+7,y+3),(90,80,75),-1)
    if mode=='oversize':a=rectangle(110,85,420,310);b=card
    elif mode=='undersize':a=rectangle(160,135,240,210);b=card
    else:raise ValueError(mode)
    points=np.float32([[x,y] for y in (180,220,260,300) for x in (380,405,430,455)])
    env=np.float32([[x,y] for y in (101,113,125) for x in (130,150,170,190)])
    common=np.float32([[x,y] for y in (180,220,260,300) for x in (200,225,250,275)])
    seeds=[dict(seed_id=1,points=points),dict(seed_id=2,points=env),dict(seed_id=3,points=common)]
    transform=np.eye(3,dtype=np.float32)
    if perspective:
        transform=cv2.getPerspectiveTransform(rectangle(0,0,639,479),np.float32([[40,20],[610,60],[635,460],[15,425]]))
    rot=np.vstack([cv2.getRotationMatrix2D((320,240),angle,1),[0,0,1]])
    transform=(rot@transform).astype(np.float32)
    if angle or perspective:
        im=cv2.warpPerspective(im,transform,(640,480),borderMode=cv2.BORDER_REFLECT)
        a,b=[cv2.perspectiveTransform(q[None],transform)[0] for q in (a,b)]
        for s in seeds:s['points']=cv2.perspectiveTransform(s['points'][None],transform)[0]
    if scale!=1:
        im=cv2.resize(im,None,fx=scale,fy=scale);a=(a+.5)*scale-.5;b=(b+.5)*scale-.5
        for s in seeds:s['points']=(s['points']+.5)*scale-.5
    raw=[dict(corners=q,family='synthetic') for q in (a,b)]
    rec=[];rows=[];groups=[]
    for i,q in enumerate((a,b),1):
        common=dict(candidate_id=i,group_id=i,family='synthetic')
        membership={k:[] for k in ('enclosed_seed_ids','crossing_seed_ids','outside_seed_ids')}
        for s in seeds:
            frac=np.mean([cv2.pointPolygonTest(q,tuple(p),False)>=0 for p in s['points']])
            membership['enclosed_seed_ids' if frac>=.9 else 'crossing_seed_ids' if frac>=.15 else 'outside_seed_ids'].append(s['seed_id'])
        rec.append(dict(**common,**membership))
        rows.append(dict(**common,spatial_supported=True,joint_supported=False,centered_sides=1,displaced_sides=0,frame_limited_sides=i-1,heuristic_score=.8-i*.1,structure_score=.8,boundary_score=.2,surface_score=.9))
        groups.append(dict(group_id=i,representative_id=i,member_ids=[i],any_joint_supported=False))
    return im,raw,seeds,dict(candidates=rec,**SAFETY),dict(candidates=rows,ranked_groups=groups,review_candidate_id=None,review_reasons=['incomplete_joint_evidence'],**SAFETY)


@pytest.mark.parametrize('mode',['oversize','undersize'])
@pytest.mark.parametrize('angle,scale,perspective',[(0,1,False),(17,1,False),(-32,1,False),(90,1,False),(0,2,False),(0,.8,False),(0,1,True)])
def test_correct_region_promoted(mode,angle,scale,perspective):
    args=scene(mode,angle,scale,perspective);r=rank_ownership(*args)
    assert r['ranked_groups'][0]['representative_id']==2, r['ownership_pairs']
    assert r['ownership_edges'][0]['reason']==('excludes_exterior_surface' if mode=='oversize' else 'recovers_core_structure')
    assert r['review_candidate_id'] is None and len(r['candidates'])==2
    assert all(r[k] is v for k,v in SAFETY.items())


def test_indistinguishable_surface_unknown():
    args=list(scene());args[0][:]=128
    r=rank_ownership(*args);assert not r['ownership_edges'] and r['ownership_pairs'][0]['state']=='unresolved_surfaces'
    assert r['ranked_groups'][0]['representative_id']==1


def test_expansion_requires_recovered_seed():
    im,raw,seeds,a,b=scene('undersize');seeds=seeds[1:]
    for c in a['candidates']:
        for k in ('enclosed_seed_ids','crossing_seed_ids','outside_seed_ids'):c[k]=[i for i in c[k] if i!=1]
    assert not rank_ownership(im,raw,seeds,a,b)['ownership_edges']


def test_no_joint_downgrade():
    im,raw,seeds,a,b=scene();b['candidates'][0]['joint_supported']=True
    b['candidates'][0]['centered_sides']=4
    assert not rank_ownership(im,raw,seeds,a,b)['ownership_edges']


def test_new_displaced_veto():
    im,raw,seeds,a,b=scene();b['candidates'][1]['displaced_sides']=1
    assert not rank_ownership(im,raw,seeds,a,b)['ownership_edges']


def test_review_never_relaxed_and_conflict_revokes():
    im,raw,seeds,a,b=scene();b['review_candidate_id']=1;b['review_reasons']=[]
    # Contrived advisory input: verify a changed leader cannot inherit approval.
    r=rank_ownership(im,raw,seeds,a,b);assert r['review_candidate_id'] is None and 'ownership_conflict' in r['review_reasons']


def test_missing_exterior_neutral():
    im,raw,seeds,a,b=scene();raw[0]['corners']=rectangle(0,0,639,479)
    # Too much extra region or no nearby exterior must not establish a preference.
    r=rank_ownership(im,raw,seeds,a,b);assert not r['ownership_edges']


def test_cycle_fallback():assert _order([3,1,2],[(1,2),(2,1)])==([3,1,2],True)


@pytest.mark.parametrize('mutation',['unsafe','invalid_quad','bad_seed','bad_membership','bad_group','bad_alignment'])
def test_invalid_contract(mutation):
    im,raw,seeds,a,b=scene()
    if mutation=='unsafe':b['auto_crop_allowed']=True
    elif mutation=='invalid_quad':raw[0]['corners']=np.zeros((4,2))
    elif mutation=='bad_seed':seeds[0]['points'][0,0]=np.nan
    elif mutation=='bad_membership':a['candidates'][0]['outside_seed_ids'].append(1)
    elif mutation=='bad_group':b['ranked_groups'][1]['member_ids']=[1]
    elif mutation=='bad_alignment':raw[0]['family']='wrong'
    with pytest.raises(ValueError):rank_ownership(im,raw,seeds,a,b)


def report(errors=(.12,.01)):
    im,raw,seeds,a,b=scene()
    for parent in (a,b):
        parent['reference_control']={'secret':'evaluation'}
        for c,e in zip(parent['candidates'],errors):c['error']=dict(mean=e,max=e*1.4)
    row=dict(status='evaluated',reconciliation=a,comparative_selection=b,surface_ownership_selection=copy.deepcopy(b))
    return im,row,raw,seeds


def test_runner_annotation_independence_and_privacy():
    seen=[]
    def ranker(im,raw,seeds,a,b):
        raw_json=json.dumps([a,b]);assert 'error' not in raw_json and 'reference' not in raw_json
        seen.append(raw_json);return rank_ownership(im,raw,seeds,a,b)
    a=evaluate_evidence(*report(),ranker=ranker);b=evaluate_evidence(*report((.01,.2)),ranker=ranker)
    assert seen[0]==seen[1]
    assert a['exterior_ownership_selection']['evaluation']['top1_error']['mean']==.01
    assert b['exterior_ownership_selection']['evaluation']['top1_error']['mean']==.2
    out=json.dumps(a['exterior_ownership_selection']);assert 'corners' not in out and 'points' not in out
    assert a['comparative_selection']['ranked_groups'][0]['representative_id']==1


def test_runner_skipped_and_parent():
    assert evaluate_photo(None,None,parent=lambda *a:({'status':'skipped'},[],[]))=={'status':'skipped'}
    im,row,raw,seeds=report();r=evaluate_photo(im,None,parent=lambda *a:(row,raw,seeds));assert r['exterior_ownership_selection']['evaluation']['first_accurate_rank']==1


def test_runner_rejects_relaxed_gate():
    def ranker(*args):return {**rank_ownership(*args),'review_candidate_id':2,'review_reasons':[]}
    with pytest.raises(ValueError):evaluate_evidence(*report(),ranker=ranker)


def test_duplicate_does_not_vote():
    im,raw,seeds,a,b=scene();baseline=rank_ownership(im,raw,seeds,a,b)
    raw.append(copy.deepcopy(raw[0]));a['candidates'].append({**a['candidates'][0],'candidate_id':3});b['candidates'].append({**b['candidates'][0],'candidate_id':3})
    b['ranked_groups'][0]['member_ids'].append(3)
    r=rank_ownership(im,raw,seeds,a,b)
    assert r['ownership_edges']==baseline['ownership_edges'] and len(r['candidates'])==3
    assert r['ranked_groups'][1]['member_ids']==[1,3]


def test_previous_review_unchanged_when_no_conflict():
    im,raw,seeds,a,b=scene();im[:]=128
    b['review_candidate_id']=1;b['review_reasons']=[]
    r=rank_ownership(im,raw,seeds,a,b)
    assert r['review_candidate_id']==1 and r['review_status']=='shadow_review_proposal'


def test_empty_candidates():
    im,_,_,_,_=scene()
    r=rank_ownership(im,[],[],dict(candidates=[],**SAFETY),dict(candidates=[],ranked_groups=[],review_candidate_id=None,review_reasons=['no_candidates'],**SAFETY))
    assert r['ranked_groups']==[] and r['review_candidate_id'] is None


def test_capture_parent_wiring(monkeypatch):
    # Actual wrapper signatures with substitute upstream module.
    import sys
    import types
    from autodocscanner import tools
    from autodocscanner.tools.pr102_exterior_validation import _capture_parent
    im,row,raw,seeds=report();calls=[]
    def capture(i,ref,d):calls.append('capture');return row,raw,seeds
    def prior(i,ref,*,detectors,parent):
        calls.append('102');r,rr,ss=parent(i,ref,detectors);assert rr is raw and ss is seeds;return r
    name='pr102_validation';module=types.ModuleType('autodocscanner.tools.'+name)
    module._capture=capture;module.evaluate_photo=prior
    monkeypatch.setitem(sys.modules,module.__name__,module);monkeypatch.setattr(tools,name,module,raising=False)
    assert _capture_parent(im,None,None)==(row,raw,seeds)
    assert calls==['capture','102']


def test_shared_seed_required():
    im,raw,seeds,a,b=scene();seeds=seeds[:2]
    # Seed 1 is still shared in oversize; remove it as well.
    seeds=seeds[1:]
    for c in a['candidates']:
        for k in ('enclosed_seed_ids','crossing_seed_ids','outside_seed_ids'):c[k]=[i for i in c[k] if i==2]
    assert not rank_ownership(im,raw,seeds,a,b)['ownership_edges']


def test_unknown_lost_seed_blocks_shrink():
    im,raw,seeds,a,b=scene();seeds[1]['points']=seeds[1]['points'][:1]
    assert not rank_ownership(im,raw,seeds,a,b)['ownership_edges']


def test_prior_surface_veto_retained():
    im,row,raw,seeds=report();im[:]=128
    row['comparative_selection']['review_candidate_id']=1;row['comparative_selection']['review_reasons']=[]
    r=evaluate_evidence(im,row,raw,seeds)['exterior_ownership_selection']
    assert r['review_candidate_id'] is None and 'prior_surface_review_veto' in r['review_reasons']
