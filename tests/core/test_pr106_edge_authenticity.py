import copy
import cv2
import numpy as np
import pytest
from autodocscanner.core.pr106_edge_authenticity import (SAFETY,rank_authenticity,_scene,_quad,_audit,_paired,_order)
from autodocscanner.tools.pr106_validation import evaluate_photo


def fixture(kind='stripe',review=None):
    im=np.full((400,600,3),(80,100,160),np.uint8);im[90:310,100:500]=(180,195,130)
    a=np.array([[100,90],[499,90],[499,309],[100,309]],float);b=a.copy();b[[0,3],0]=140
    if kind=='stripe':im[90:310,139:142]=(40,40,40)
    elif kind=='gray':im[:]=(90,90,90);im[90:310,100:500]=(180,180,180)
    elif kind=='shadow':im[90:310,100:140]=(100,100,100);im[90:310,140:500]=(175,175,175)
    elif kind=='flat':im[:]=(130,130,130)
    elif kind=='border':a[[0,3],0]=0;im[:,:100]=(180,195,130);im[90:310,139:142]=(40,40,40)
    raw=[dict(family='synthetic',corners=q.tolist()) for q in (b,a)]
    rec=dict(candidates=[dict(candidate_id=i,group_id=i,family='synthetic',enclosed_seed_ids=[1,2],crossing_seed_ids=[],outside_seed_ids=[3]) for i in (1,2)],**SAFETY)
    base=dict(candidates=[dict(candidate_id=i,group_id=i,family='synthetic',spatial_supported=True,joint_supported=False,centered_sides=0,displaced_sides=0,frame_limited_sides=0,heuristic_score=.5,structure_score=.5,boundary_score=.5,surface_score=.5) for i in (1,2)],ranked_groups=[dict(group_id=i,representative_id=i,member_ids=[i],any_joint_supported=False) for i in (1,2)],review_candidate_id=review,review_reasons=[] if review else ['prior_uncertainty'],**SAFETY)
    return im,raw,rec,base


def rank(f,edges=()):return rank_authenticity(*f,edges)
def ids(r):return [g['representative_id'] for g in r['ranked_groups']]


@pytest.mark.parametrize('transform',['plain','rotate90','rotate180','rotate270','scale2','scale_half','perspective','rotation'])
def test_replace_ridge(transform):
    im,raw,rec,base=fixture();h,w=im.shape[:2]
    if transform=='rotate90':M=np.array([[0,-1,h-1],[1,0,0],[0,0,1]],float);size=(h,w)
    elif transform=='rotate180':M=np.array([[-1,0,w-1],[0,-1,h-1],[0,0,1]],float);size=(w,h)
    elif transform=='rotate270':M=np.array([[0,1,0],[-1,0,w-1],[0,0,1]],float);size=(h,w)
    elif transform=='scale2':M=np.diag([2.,2.,1.]);size=(2*w,2*h)
    elif transform=='scale_half':M=np.diag([.5,.5,1.]);size=(w//2,h//2)
    elif transform=='perspective':M=cv2.getPerspectiveTransform(np.float32([[0,0],[599,0],[599,399],[0,399]]),np.float32([[20,10],[565,20],[590,370],[10,390]]));size=(w,h)
    elif transform=='rotation':M=np.vstack([cv2.getRotationMatrix2D((300,200),17,1),[0,0,1]]);size=(w,h)
    else:M=np.eye(3);size=(w,h)
    im=cv2.warpPerspective(im,M,size)
    for r in raw:r['corners']=cv2.perspectiveTransform(np.array([r['corners']],np.float32),M)[0].tolist()
    r=rank((im,raw,rec,base));assert ids(r)==[2,1];assert len(r['authenticity_edges'])==1;assert r['review_candidate_id'] is None;assert all(r[k] is v for k,v in SAFETY.items())


@pytest.mark.parametrize('kind',['gray','shadow','flat','border','no_stripe'])
def test_abstain(kind):
    r=rank(fixture(kind));assert ids(r)==[1,2];assert not r['authenticity_edges']


def test_gray_is_ambiguous():
    im,raw,*_=fixture('gray');lab,s=_scene(im);assert {x['state'] for x in _audit(lab,_quad(raw[1]['corners'],s))}=={'illumination_ambiguous'}


def test_real_edge_all_sides():
    im,raw,*_=fixture();lab,s=_scene(im);assert {x['state'] for x in _audit(lab,_quad(raw[1]['corners'],s))}=={'persistent_chromatic_step'}


def test_thin_ridge():
    im,raw,*_=fixture();lab,s=_scene(im);assert sum(x['state']=='returning_ridge' for x in _audit(lab,_quad(raw[0]['corners'],s)))==1


def test_old_review_vetoed():
    r=rank(fixture(review=1));assert r['review_candidate_id'] is None;assert 'unverified_external_surface' in r['review_reasons']


def test_review_never_created():
    im,raw,rec,base=fixture();base['ranked_groups'].reverse();r=rank((im,raw,rec,base));assert r['review_candidate_id'] is None


def test_existing_review_retained_if_verified():
    im,raw,rec,base=fixture(review=2);base['ranked_groups'].reverse();r=rank((im,raw,rec,base));assert r['review_candidate_id']==2


def test_prior_edge_protected():
    r=rank(fixture(),[dict(preferred=1,alternative=2)]);assert ids(r)==[1,2];assert not r['authenticity_edges'];assert any(d['status']=='prior_conflict' for d in r['authenticity_decisions'])


@pytest.mark.parametrize('condition',['lost_seed','new_crossing','joint','group_joint','spatial'])
def test_protected_evidence(condition):
    im,raw,rec,base=fixture()
    if condition=='lost_seed':rec['candidates'][1]['enclosed_seed_ids']=[1];rec['candidates'][1]['outside_seed_ids']=[2,3]
    elif condition=='new_crossing':rec['candidates'][1]['crossing_seed_ids']=[3];rec['candidates'][1]['outside_seed_ids']=[]
    elif condition=='joint':base['candidates'][0]['joint_supported']=True
    elif condition=='group_joint':base['ranked_groups'][0]['any_joint_supported']=True
    else:base['candidates'][1]['spatial_supported']=False
    r=rank((im,raw,rec,base));assert ids(r)==[1,2];assert not r['authenticity_edges']


@pytest.mark.parametrize('condition',['unsafe','wrong_id','bad_group','bad_seed','universe','bad_prior','nan','bad_image'])
def test_invalid_contract(condition):
    im,raw,rec,base=fixture();edges=[]
    if condition=='unsafe':base['auto_crop_allowed']=True
    elif condition=='wrong_id':rec['candidates'][0]['candidate_id']=2
    elif condition=='bad_group':base['ranked_groups'][1]['member_ids']=[1]
    elif condition=='bad_seed':rec['candidates'][0]['outside_seed_ids']=[1,3]
    elif condition=='universe':rec['candidates'][0]['outside_seed_ids']=[]
    elif condition=='bad_prior':edges=[dict(preferred=3,alternative=1)]
    elif condition=='nan':raw[0]['corners'][0][0]=float('nan')
    else:im=im[:,:,0]
    with pytest.raises(ValueError):rank((im,raw,rec,base),edges)


def test_cycle_fallback():assert _order([1,2],{(1,2),(2,1)})==([1,2],True)


def test_tiny_projected_quad_unobservable():
    im=np.zeros((1200,1200,3),np.uint8);lab,s=_scene(im);q=_quad([[10,10],[12,10],[12,12],[10,12]],s);assert all(x['state']=='unobservable' for x in _audit(lab,q))


def test_no_mutation():
    f=fixture();im,raw,rec,base=f;old=copy.deepcopy((raw,rec,base));orig=im.copy();r=rank(f);assert (raw,rec,base)==old;assert np.array_equal(im,orig);assert sorted(r['ranked_groups'],key=lambda x:x['group_id'])==base['ranked_groups']


def test_runner_capture_and_label_isolation():
    im,raw,rec,base=fixture();old=copy.deepcopy(base);old['completeness_edges']=[];reference=object()
    def baseline(*args):return copy.deepcopy(old)
    def parent(image,annotation,*,detectors,ranker):
        assert annotation is reference
        r=ranker(image,raw,[],rec,base,[],[])
        for c in r['candidates']:c['error']={'mean':.03 if c['candidate_id']==1 else .01,'max':.04}
        return dict(status='evaluated',completeness_selection=r)
    def guarded(im,raw,rec,base,edges):
        assert 'error' not in str(base) and 'reference' not in str(rec);return rank_authenticity(im,raw,rec,base,edges)
    row=evaluate_photo(im,reference,parent=parent,baseline_ranker=baseline,ranker=guarded)
    assert row['authenticity_selection']['evaluation']['top1_error']['mean']==.01
    assert row['completeness_selection']['ranked_groups'][0]['representative_id']==1


def test_runner_rejects_new_review():
    im,raw,rec,base=fixture();old=copy.deepcopy(base);old['completeness_edges']=[]
    def parent(im,ann,*,detectors,ranker):
        r=ranker(im,raw,[],rec,base,[],[])
        for c in r['candidates']:c['error']={'mean':.01,'max':.02}
        return dict(status='evaluated',completeness_selection=r)
    def invalid(*args):
        r=rank_authenticity(*args);r['review_candidate_id']=2;r['review_reasons']=[];return r
    with pytest.raises(ValueError,match='review gate relaxed'):evaluate_photo(im,None,parent=parent,baseline_ranker=lambda *a:copy.deepcopy(old),ranker=invalid)


def test_preserve_nonrepresentative():
    im,raw,rec,base=fixture();raw.append(copy.deepcopy(raw[0]));r=copy.deepcopy(rec['candidates'][0]);r['candidate_id']=3;rec['candidates'].append(r);c=copy.deepcopy(base['candidates'][0]);c['candidate_id']=3;base['candidates'].append(c);base['ranked_groups'][0]['member_ids'].append(3)
    result=rank((im,raw,rec,base));assert ids(result)==[2,1];assert len(result['candidates'])==3;assert result['ranked_groups'][1]['member_ids']==[1,3]


def test_duplicate_seed_within_list_rejected():
    im,raw,rec,base=fixture();rec['candidates'][0]['enclosed_seed_ids'].append(1)
    with pytest.raises(ValueError,match='seed membership'):rank((im,raw,rec,base))


def test_runner_skipped_photo():
    row=evaluate_photo(None,None,parent=lambda *a,**kw:dict(status='invalid_annotation'),baseline_ranker=lambda *a:None)
    assert row==dict(status='invalid_annotation')


def test_gray_review_veto_even_when_inherited():
    im,raw,rec,base=fixture('gray',review=2);base['ranked_groups'].reverse();r=rank((im,raw,rec,base));assert ids(r)==[2,1];assert r['review_candidate_id'] is None


def test_two_persistent_edges_are_not_rank_evidence():
    im,raw,rec,base=fixture('no_stripe');im[90:310,140:500]=(110,180,210)
    r=rank((im,raw,rec,base));assert ids(r)==[1,2];assert not r['authenticity_edges']
