"""Pixel-based synthetic tests; no real KTP data or annotations in ranking."""
import copy
import json
import cv2
import numpy as np
import pytest
from autodocscanner.core.pr102_surface_ownership import audit_ownership, SAFETY, _order
from autodocscanner.tools.pr102_validation import evaluate_photo


def rect(x,y,X,Y):return np.float32([[x,y],[X,y],[X,Y],[x,Y]])


def scene(kind='shrink',rotation=0,scale=1):
    image=np.full((480,640,3),(60,100,160),np.uint8)
    card=(185,210,215)
    cv2.rectangle(image,(100,100),(480,350),card,-1)
    for y in range(125,340,30):
        for x in range(120,460,24):cv2.rectangle(image,(x,y),(x+7,y+3),(40,50,60),-1)
    common=np.float32([[140,150],[170,150],[200,150],[140,180],[170,180],[200,180]])
    extra=np.float32([[510,150],[535,150],[550,150],[510,180],[535,180],[550,180]])
    if kind=='expand':
        q=[rect(100,100,410,350),rect(100,100,480,350)]
        extra=np.float32([[390,150],[420,150],[450,150],[390,180],[420,180],[450,180]])
        membership=[([1],[2],[]),([1,2],[],[])]
    else:
        q=[rect(100,100,570,350),rect(100,100,480,350)]
        membership=[([1,2],[],[]),([1],[],[2])]
        if kind=='same':cv2.rectangle(image,(481,100),(570,350),card,-1)
        if kind=='mixed':cv2.rectangle(image,(100,100),(285,350),(25,30,35),-1)
        if kind=='unknown':extra=extra[:1]
    points=[common,extra]
    for _ in range(rotation):
        w=image.shape[1]
        def turn(p):return np.column_stack((p[:,1],w-1-p[:,0])).astype(np.float32)
        image=np.rot90(image).copy();q=[turn(p) for p in q];points=[turn(p) for p in points]
    if scale!=1:
        image=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        q=[(p+.5)*scale-.5 for p in q];points=[(p+.5)*scale-.5 for p in points]
    seeds=[dict(seed_id=i+1,points=p) for i,p in enumerate(points)]
    raw=[];old=[];base=[];groups=[]
    for i,(corners,(inside,cross,outside)) in enumerate(zip(q,membership),1):
        keys=dict(candidate_id=i,group_id=i,family='synthetic')
        raw.append(dict(corners=corners,family='synthetic'))
        old.append(dict(**keys,enclosed_seed_ids=inside,crossing_seed_ids=cross,outside_seed_ids=outside,sides=[dict(state='unresolved') for _ in range(4)]))
        base.append(dict(**keys,spatial_supported=True,joint_supported=False))
        groups.append(dict(group_id=i,representative_id=i,member_ids=[i],any_joint_supported=False))
    return image,raw,seeds,dict(candidates=old,**SAFETY),dict(candidates=base,ranked_groups=groups,review_candidate_id=None,review_reasons=['incomplete_joint_evidence'],**SAFETY)


def run(s):return audit_ownership(*s)
def top(r):return r['ranked_groups'][0]['representative_id']


@pytest.mark.parametrize('rotation',range(4))
@pytest.mark.parametrize('scale',[.75,1.,1.5])
def test_foreign_surface_removed(rotation,scale):
    s=scene(rotation=rotation,scale=scale);before=s[0].copy();r=run(s)
    assert top(r)==2 and r['pair_evidence'][0]['status']=='foreign_fringe_removed'
    assert r['review_candidate_id'] is None and all(r[k] is v for k,v in SAFETY.items())
    assert np.array_equal(before,s[0])


@pytest.mark.parametrize('rotation',range(4))
def test_compatible_crossing_recovered_with_unknown_side(rotation):
    s=scene('expand',rotation);s[3]['candidates'][1]['sides'][0]['state']='frame_limited'
    r=run(s);assert top(r)==2 and r['pair_evidence'][0]['status']=='compatible_crossing_recovered'
    assert r['review_candidate_id'] is None


@pytest.mark.parametrize('kind',['same','mixed','unknown'])
def test_ambiguous_surface_stays_baseline(kind):
    r=run(scene(kind));assert top(r)==1 and not r['ownership_edges']


def test_preserve_observed_boundary():
    s=scene();s[3]['candidates'][0]['sides'][0]['state']='centered_transition'
    assert top(run(s))==1


def test_do_not_gain_unrelated_seeds():
    s=scene('expand');a=s[3]['candidates'][0];a['crossing_seed_ids']=[];a['outside_seed_ids']=[2]
    assert top(run(s))==1


def test_separate_regions_not_compared():
    s=scene();s[1][1]['corners']=rect(5,5,60,60)
    assert run(s)['pair_evidence']==[]


def test_no_review_relaxation_and_veto():
    s=scene();s[4]['review_candidate_id']=1;s[4]['review_reasons']=[]
    r=run(s);assert top(r)==2 and r['review_candidate_id'] is None and 'surface_ownership_conflict' in r['review_reasons']
    s=scene('same');s[4]['review_candidate_id']=1;s[4]['review_reasons']=[]
    assert run(s)['review_candidate_id']==1


def test_cycle_fallback():assert _order([1,2,3],[(1,2),(2,3),(3,1)])==([1,2,3],True)


@pytest.mark.parametrize('bad',['unsafe','alignment','membership','group','seed','side','image'])
def test_invalid_contract(bad):
    s=list(scene())
    if bad=='unsafe':s[4]['auto_crop_allowed']=True
    elif bad=='alignment':s[1][0]['family']='different'
    elif bad=='membership':s[3]['candidates'][0]['outside_seed_ids']=[1]
    elif bad=='group':s[4]['ranked_groups'][1]['member_ids']=[1,2]
    elif bad=='seed':s[2][0]['points'][0,0]=np.nan
    elif bad=='side':s[3]['candidates'][0]['sides'][0]['state']='bogus'
    elif bad=='image':s[0]=s[0].astype(float)
    with pytest.raises(ValueError):run(s)


def test_perspective_and_corner_order():
    s=list(scene());src=rect(0,0,639,479);dst=np.float32([[30,25],[600,2],[635,470],[5,455]])
    t=cv2.getPerspectiveTransform(src,dst);s[0]=cv2.warpPerspective(s[0],t,(640,480))
    for c in s[1]:c['corners']=cv2.perspectiveTransform(c['corners'][None],t)[0][[2,0,3,1]]
    for seed in s[2]:seed['points']=cv2.perspectiveTransform(seed['points'][None],t)[0]
    assert top(run(s))==2


def test_empty_and_duplicate_group_no_extra_votes():
    im,raw,seeds,a,b=scene();empty=run((im,[],seeds,dict(candidates=[],**SAFETY),dict(candidates=[],ranked_groups=[],review_candidate_id=None,review_reasons=['no_candidates'],**SAFETY)))
    assert empty['ranked_groups']==[] and empty['review_candidate_id'] is None
    raw.append(copy.deepcopy(raw[0]));a['candidates'].append(dict(a['candidates'][0],candidate_id=3));b['candidates'].append(dict(b['candidates'][0],candidate_id=3));b['ranked_groups'][0]['member_ids'].append(3)
    r=run((im,raw,seeds,a,b));assert top(r)==2 and len(r['pair_evidence'])==1 and len(r['ranked_groups'][1]['member_ids'])==2


def test_runner_privacy_and_independence():
    im,raw,seeds,a,b=scene();calls=[]
    def audit(image,r,s,old,base):
        serial=json.dumps([old,base]);assert 'error' not in serial and 'reference' not in serial
        assert all(set(x)=={'seed_id','points'} for x in s)
        calls.append(serial);return audit_ownership(image,r,s,old,base)
    def parent(errors):
        aa,bb=copy.deepcopy(a),copy.deepcopy(b)
        for c,e in zip(bb['candidates'],errors):c['error']={'mean':e,'max':e*1.2}
        aa['reference_control']={'private':True};bb['evaluation']={'oracle_mean':min(errors)}
        return lambda image,annotation,detectors:(dict(status='evaluated',reconciliation=aa,comparative_selection=bb),raw,seeds)
    x=evaluate_photo(im,None,parent=parent([.15,.01]),audit=audit)
    y=evaluate_photo(im,None,parent=parent([.01,.15]),audit=audit)
    assert calls[0]==calls[1]
    z=x['surface_ownership_selection'];assert z['evaluation']['top1_error']['mean']==.01
    assert y['surface_ownership_selection']['evaluation']['top1_error']['mean']==.15
    assert 'corners' not in json.dumps(z) and 'points' not in json.dumps(z)
    assert x['comparative_selection']['ranked_groups'][0]['representative_id']==1
    with pytest.raises(ValueError):evaluate_photo(im,None,parent=parent([.15,.01]),audit=lambda *v:{**audit_ownership(*v),'auto_select':2})
    assert evaluate_photo(None,None,parent=lambda *v:({'status':'skipped'},[],[]))=={'status':'skipped'}


def test_common_compatible_seed_required():
    s=scene();s[2][0]['points']=s[2][0]['points'][:1]
    assert top(run(s))==1


def test_no_drop_compatible_crossing():
    s=scene();s[2].append(dict(seed_id=3,points=np.float32([[150,210],[180,210],[210,210]])))
    s[3]['candidates'][0]['crossing_seed_ids']=[3];s[3]['candidates'][1]['outside_seed_ids'].append(3)
    assert top(run(s))==1


def test_capture_passes_raw_once(monkeypatch):
    # Test the integration hook without claiming a full detector execution.
    import sys
    from types import ModuleType
    from autodocscanner.tools.pr102_validation import _capture
    im,raw,seeds,a,b=scene();calls=[]
    def install(name,key,fn):
        m=ModuleType(name);setattr(m,key,fn);monkeypatch.setitem(sys.modules,name,m)
    def verify(image,r,s,prior):
        calls.append('spatial');assert r is raw and s is seeds;return {'synthetic':True}
    def spatial(image,annotation,*,detectors,audit):
        assert audit(image,raw,seeds,a)=={'synthetic':True};return {'status':'evaluated'}
    def ten(row):calls.append('rank10');return dict(row,ten=True)
    def tenone(row):calls.append('rank101');assert row['ten'];return dict(row,tenone=True)
    install('autodocscanner.core.pr913_spatial_verification','verify_spatial',verify)
    install('autodocscanner.tools.pr913_validation','evaluate_photo',spatial)
    install('autodocscanner.tools.pr10_validation','evaluate_evidence',ten)
    install('autodocscanner.tools.pr101_validation','evaluate_evidence',tenone)
    row,r,s=_capture(im,None,None);assert calls==['spatial','rank10','rank101'] and row['tenone'] and r is raw and s is seeds
