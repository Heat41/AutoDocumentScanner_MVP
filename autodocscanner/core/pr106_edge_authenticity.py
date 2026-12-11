"""Shadow audit of surface transitions, not a proof of document identity.

Compare near/far Lab strips on the original image plane. A narrow returning
ridge can be contradicted by a persistent chromatic step on a matched rival
edge. Luminance-only transitions (including possible shadows), clipped samples
and other unknowns do not vote. Never create geometry or grant review access.
"""
from __future__ import annotations
from itertools import combinations
import cv2
import numpy as np

SAFETY = dict(auto_select=None, auto_crop_allowed=False, requires_manual_confirmation=True)


def _safe(row):
    if any(row.get(k, 'missing') is not v for k, v in SAFETY.items()):
        raise ValueError('unsafe parent')


def _scene(image):
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or min(image.shape[:2]) < 2:
        raise ValueError('invalid image')
    h,w=image.shape[:2]; scale=min(1.,1200/max(h,w)); nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
    work=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_AREA) if (nw,nh)!=(w,h) else image
    return cv2.cvtColor(work.astype(np.float32)/255.,cv2.COLOR_BGR2Lab),np.array([nw/w,nh/h])


def _quad(points, scale):
    q=np.asarray(points,dtype=np.float64)
    if q.shape!=(4,2) or not np.isfinite(q).all():raise ValueError('invalid quadrilateral')
    q=(q+.5)*scale-.5; center=q.mean(axis=0); q=q[np.argsort(np.arctan2(q[:,1]-center[1],q[:,0]-center[0]))]
    if not cv2.isContourConvex(q.astype(np.float32)) or np.min(np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1))<1e-5:raise ValueError('invalid quadrilateral')
    return q


def _axes(q,i):
    v=q[(i+1)%4]-q[i]; length=float(np.linalg.norm(v)); u=v/length; n=np.array([-u[1],u[0]])
    if np.dot(n,q.mean(axis=0)-q[i])<0:n=-n
    return u,n,length


def _unit(q):return float(np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1).min())


def _profile(lab,points,u,n,width):
    # Fixed sample count, widths relative to short projected edge. Require
    # every sample to be in-frame, including farther control strips.
    depths=np.array([-3.,-2.5,-.9,-.6,0.,.6,.9,2.5,3.]); tangents=np.array([-.5,0.,.5])
    xy=points[:,None,None,:]+width*(depths[None,:,None,None]*n+tangents[None,None,:,None]*u)
    h,w=lab.shape[:2]; visible=np.all((xy[...,0]>=0)&(xy[...,0]<=w-1)&(xy[...,1]>=0)&(xy[...,1]<=h-1),axis=(1,2))
    maps=xy.reshape(len(points),-1,2).astype(np.float32)
    values=cv2.remap(lab,maps[:,:,0],maps[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).reshape(len(points),9,3,3)
    x=np.median(values,axis=2)
    outer,inner=x[:,:2].mean(axis=1),x[:,7:].mean(axis=1)
    a,b=x[:,2:4].mean(axis=1),x[:,5:7].mean(axis=1)
    near=b-a;far=inner-outer; gn=np.linalg.norm(near,axis=1);gf=np.linalg.norm(far,axis=1)
    chroma=np.linalg.norm(far[:,1:],axis=1); nc=np.linalg.norm(near[:,1:],axis=1)
    agree=np.sum(near*far,axis=1)/np.maximum(gn*gf,1e-9)
    drift=np.maximum(np.linalg.norm(a-outer,axis=1),np.linalg.norm(b-inner,axis=1))
    step=(gn>=5)&(gf>=5)&(chroma>=3)&(nc>=3)&(agree>=.8)&(drift<=np.maximum(3.,.45*gf))
    # Far strips return to a similar surface, but the center/near strip is
    # different from both: evidence of a stripe, not just weak contrast.
    mid=x[:,2:7]; excursion=np.max(np.minimum(np.linalg.norm(mid-outer[:,None,:],axis=2),np.linalg.norm(mid-inner[:,None,:],axis=2)),axis=1)
    ridge=(gf<=3)&(excursion>=7)
    light=(gn>=5)&(gf>=5)&(chroma<3)&(agree>=.8)&(drift<=np.maximum(3.,.45*gf))
    return visible,step&visible,ridge&visible,light&visible


def _samples(lab,points,u,n,d):
    a=_profile(lab,points,u,n,d);b=_profile(lab,points,u,n,1.6*d)
    return tuple(x&y for x,y in zip(a,b,strict=True))


def _distributed(mask,observed):
    return int(observed.sum())>=16 and int(mask.sum())>=.60*int(observed.sum()) and sum(bool(v.any()) for v in np.array_split(mask,4))>=3


def _summary(m):
    visible,step,ridge,light=m
    state='unobservable' if visible.sum()<16 else 'persistent_chromatic_step' if _distributed(step,visible) else 'returning_ridge' if _distributed(ridge,visible) else 'illumination_ambiguous' if _distributed(light,visible) else 'unresolved'
    return dict(state=state,observed=int(visible.sum()),step_samples=int(step.sum()),ridge_samples=int(ridge.sum()),illumination_samples=int(light.sum()))


def _audit(lab,q):
    if _unit(q)<12:return [dict(state='unobservable',observed=0,step_samples=0,ridge_samples=0,illumination_samples=0) for _ in range(4)]
    d=max(1.5,.008*_unit(q));ts=np.linspace(.1,.9,32);out=[]
    for i in range(4):
        u,n,length=_axes(q,i);out.append(_summary(_samples(lab,q[i]+ts[:,None]*length*u,u,n,d)))
    return out


def _paired(lab,a,b):
    # Same tangential locations, aligned cyclically; never compare a strong
    # edge on one end with an unrelated edge on the other end.
    b=min((np.roll(b,i,axis=0) for i in range(4)),key=lambda q:float(np.sum((a-q)**2)))
    incumbent=_audit(lab,b);unit=min(_unit(a),_unit(b));d=max(1.5,.008*unit);ts=np.linspace(.1,.9,32);out=[]
    for i in range(4):
        u,n,length=_axes(a,i);v,m,l2=_axes(b,i);x=a[i]+ts[:,None]*length*u
        protected=incumbent[i]['state']=='persistent_chromatic_step'
        if np.dot(u,v)<.96 or np.dot(n,m)<.96:
            out.append(dict(state='unverified_incumbent_side' if protected else 'unmatched'));continue
        shift=((b[i]-x)@m)/np.dot(n,m);y=x+shift[:,None]*n;along=((y-b[i])@v)/l2
        eligible=(along>=.05)&(along<=.95)&(abs(shift)>=3.2*d)&(abs(shift)<=.25*unit)
        same=(along>=.05)&(along<=.95)&(abs(shift)<=d)
        if same.sum()>=.8*len(ts):out.append(dict(state='same_edge'));continue
        if not eligible.any():out.append(dict(state='unverified_incumbent_side' if protected else 'unmatched'));continue
        av,ast,ar,_=_samples(lab,x,u,n,d);bv,bst,br,_=_samples(lab,y,v,m,d);common=eligible&av&bv
        win=common&ast&br;loss=common&bst&ar
        # Preserve any positively observed persistent incumbent edge; absence
        # of support on a rival is not itself proof of a wrong edge.
        conflict=common&bst&~ast
        state='unobservable' if common.sum()<16 else 'contrary' if _distributed(loss,common) or _distributed(conflict,common) else 'corroborated_replacement' if _distributed(win,common) else 'unresolved'
        if protected and not _distributed(common&ast&bst,common):state='unverified_incumbent_side'
        out.append(dict(state=state,observed=int(common.sum()),replacement_samples=int(win.sum()),contrary_samples=int(loss.sum()),incumbent_only_steps=int(conflict.sum())))
    return out


def _order(ids,edges):
    remaining=set(ids);out=[]
    while remaining:
        blocked={b for a,b in edges if a in remaining and b in remaining}
        ready=next((i for i in ids if i in remaining and i not in blocked),None)
        if ready is None:return list(ids),True
        out.append(ready);remaining.remove(ready)
    return out,False


def rank_authenticity(image,raw,rec,base,prior_edges=()):
    _safe(rec);_safe(base);lab,scale=_scene(image);rows=base['candidates'];old=rec['candidates'];groups=base['ranked_groups'];ids=[g['representative_id'] for g in groups];gs=dict(zip(ids,groups,strict=True));n=len(rows)
    if len(raw)!=n or len(old)!=n or len(gs)!=len(groups):raise ValueError('candidate alignment')
    if sorted(i for g in groups for i in g['member_ids'])!=list(range(1,n+1)) or len({g['group_id'] for g in groups})!=len(groups):raise ValueError('invalid group partition')
    quads={};members={};audits={}
    for i,(r,c,b) in enumerate(zip(raw,old,rows,strict=True),1):
        if c['candidate_id']!=i or any(c[k]!=b[k] for k in ('candidate_id','family','group_id')) or r['family']!=c['family']:raise ValueError('candidate alignment')
        if any(type(b[k]) is not bool for k in ('spatial_supported','joint_supported')):raise ValueError('invalid support')
        raw_members=[c[k] for k in ('enclosed_seed_ids','crossing_seed_ids','outside_seed_ids')];m=[set(v) for v in raw_members]
        if sum(map(len,raw_members))!=len(set.union(*m)):raise ValueError('invalid seed membership')
        members[i]=m;quads[i]=_quad(r['corners'],scale)
    if members and len({frozenset(set.union(*m)) for m in members.values()})!=1:raise ValueError('different seed universe')
    for i,g in gs.items():
        if i not in g['member_ids'] or any(rows[j-1]['group_id']!=g['group_id'] for j in g['member_ids']) or type(g['any_joint_supported']) is not bool:raise ValueError('invalid group')
        audits[i]=_audit(lab,quads[i])
    prior=set()
    for e in prior_edges:
        a,b=e['preferred'],e['alternative']
        if a==b or not {a,b}<=set(range(1,n+1)):raise ValueError('invalid prior edge')
        if {a,b}<=set(ids):prior.add((a,b))
    decisions=[];edges=[]
    for a,b in combinations(ids,2):
        for keep,drop in ((a,b),(b,a)):
            x,y=rows[keep-1],rows[drop-1];ka,da=audits[keep],audits[drop];status='ineligible';detail={}
            if x['spatial_supported'] and y['spatial_supported'] and x['joint_supported']==y['joint_supported'] and gs[keep]['any_joint_supported']==gs[drop]['any_joint_supported']:
                ki,kc,_=members[keep];di,dc,_=members[drop]
                if not di or not di<=ki or not kc<=dc:status='structure_tradeoff'
                elif not any(s['state']=='returning_ridge' for s in da) or not any(s['state']=='persistent_chromatic_step' for s in ka):status='no_positive_contradiction'
                else:
                    q,r=quads[keep].astype(np.float32),quads[drop].astype(np.float32);qa,ra=cv2.contourArea(q),cv2.contourArea(r);inter,_=cv2.intersectConvexConvex(q,r)
                    if inter/max(qa+ra-inter,1e-9)<.65 or min(qa,ra)/max(qa,ra)<.70:status='geometry_tradeoff'
                    else:
                        sides=_paired(lab,quads[keep],quads[drop]);detail['sides']=sides
                        # Do not trade away a verified side or promote based on
                        # an unobserved side. This is deliberately restrictive.
                        status='paired_contradiction' if any(s['state']=='corroborated_replacement' for s in sides) and not any(s['state'] in ('contrary','unverified_incumbent_side') for s in sides) and sum(s['state']=='persistent_chromatic_step' for s in ka)>=sum(s['state']=='persistent_chromatic_step' for s in da) else 'unresolved_pair'
                        if status=='paired_contradiction' and (drop,keep) in prior:status='prior_conflict'
                        if status=='paired_contradiction' and (keep,drop) not in prior:edges.append(dict(preferred=keep,alternative=drop,reason=status))
            decisions.append(dict(preferred=keep,alternative=drop,status=status,**detail))
    # If the inherited order already conflicts with its own constraints,
    # do not use a new edge to silently repair unrelated previous decisions.
    pos={i:j for j,i in enumerate(ids)}
    if edges and any(pos[a]>=pos[b] for a,b in prior):order,cycle=list(ids),True
    else:order,cycle=_order(ids,prior|{(e['preferred'],e['alternative']) for e in edges}) if edges else (ids,False)
    # New evidence only vetoes old review permission. Unknown chroma does not
    # prove a wrong candidate, but is not enough for this experimental gate.
    proposed=base['review_candidate_id'];reasons=list(base['review_reasons'])
    if proposed is not None:
        if not ids or proposed!=ids[0] or reasons:raise ValueError('invalid prior review')
        if cycle or order[0]!=proposed or any(e['alternative']==proposed for e in edges):reasons.append('authenticity_ranking_conflict')
        if any(s['state']!='persistent_chromatic_step' for s in audits[proposed]):reasons.append('unverified_external_surface')
        if reasons:proposed=None
    return dict(candidates=[dict(c) for c in rows],ranked_groups=[dict(gs[i],member_ids=list(gs[i]['member_ids'])) for i in order],edge_audits=[dict(candidate_id=i,sides=audits[i]) for i in ids],authenticity_decisions=decisions,authenticity_edges=edges,cycle_fallback=cycle,review_candidate_id=proposed,review_reasons=reasons,review_status='shadow_review_proposal' if proposed is not None else 'manual_review_required',**SAFETY)
