"""Shadow completeness ranking: positive recovered structure plus paired visible edges.

No new corners, no template, no labels, no automatic review permission. Compare
only near-contained rival regions and the same observable side portions.
"""
from __future__ import annotations
from itertools import combinations
import cv2
import numpy as np
from autodocscanner.core.pr102_exterior_ownership import SAFETY, _safe, _quad, _mask, _order
from autodocscanner.core.pr103_local_continuity import _scene, _sites
from autodocscanner.core.pr104_evidence_fusion import _index, _side, _fraction, _count


def _matched(a,b):
    # Cyclic correspondence in original working-image coordinates.
    return min((np.roll(b,i,axis=0) for i in range(4)),key=lambda q:float(np.sum((a-q)**2)))


def _normal(p,q,center):
    v=q-p;length=float(np.linalg.norm(v));u=v/length
    n=np.array([-u[1],u[0]])
    if np.dot(n,center-(p+q)/2)<0:n=-n
    return u,n,length


def _bands(lab,points,u,n,d):
    # Two parallel strips on each side plus farther control strips. No padding
    # or clipped samples contribute to the comparison.
    h,w=lab.shape[:2];offset=np.array([-.7,0,.7]);depth=np.array([.6,1.,1.4,1.6,2.,2.4])
    xy=points[:,None,None,None,:]+d*(offset[None,None,:,None]*u[None,None,None,:]+(np.array([-1,1])[:,None,None]*depth[None,:,None])[None,:,:,:,None]*n)
    # (samples, sign, depth, tangent, xy)
    visible=np.all((xy[...,0]>=0)&(xy[...,0]<=w-1)&(xy[...,1]>=0)&(xy[...,1]<=h-1),axis=(1,2,3))
    maps=xy.reshape(len(points),-1,2).astype(np.float32)
    values=cv2.remap(lab,maps[:,:,0],maps[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).reshape(len(points),2,6,3,3)
    near=np.median(values[:,:,:3],axis=(2,3));far=np.median(values[:,:,3:],axis=(2,3))
    gap=np.linalg.norm(near[:,0]-near[:,1],axis=1)
    drift=np.max(np.linalg.norm(near-far,axis=2),axis=1)
    strong=(gap>=7)&(gap>=1.5*np.maximum(drift,3.))
    return visible,strong


def _paired_edges(lab,large,small):
    small=_matched(large,small);unit=min(np.linalg.norm(np.roll(large,-1,axis=0)-large,axis=1).min(),np.linalg.norm(np.roll(small,-1,axis=0)-small,axis=1).min())
    d=max(1.5,float(unit)*.008);ts=np.linspace(.10,.90,32);out=[]
    for i in range(4):
        j=(i+1)%4;u,n,_=_normal(large[i],large[j],large.mean(axis=0));v,m,_=_normal(small[i],small[j],small.mean(axis=0))
        x=large[i]+ts[:,None]*(large[j]-large[i])
        if np.dot(u,v)<.95:
            out.append(dict(state='unmatched_orientation'));continue
        # Require displaced parallel portions, not a vote for the same edge.
        shift=((small[i]-x)@m)/np.dot(n,m)
        y=x+shift[:,None]*n
        along=((y-small[i])@v)/np.linalg.norm(small[j]-small[i])
        eligible=(shift>=3*d)&(along>=.05)&(along<=.95)
        if not eligible.any():out.append(dict(state='no_observed_extension'));continue
        scales=[];common=eligible.copy();votes=[]
        for width in (d,1.6*d):
            a,sa=_bands(lab,x,u,n,width);b,sb=_bands(lab,y,v,m,width)
            common&=a&b;votes.append((sa,sb))
        for sa,sb in votes:
            nobs=int(common.sum());win=common&sa&~sb;loss=common&sb&~sa
            scales.append(dict(observed=nobs,large_only=int(win.sum()),small_only=int(loss.sum()),large_supported=int((common&sa).sum()),small_supported=int((common&sb).sum()),large_bands=sum(bool(x.any()) for x in np.array_split(win,4)),small_bands=sum(bool(x.any()) for x in np.array_split(loss,4))))
        out.append(dict(state='measured' if common.any() else 'unobservable',scales=scales))
    return out


def _edge_vote(sides):
    def wins(s,key):
        return s.get('state')=='measured' and all(v['observed']>=12 and v[key+'_only']>=.5*v['observed'] and v[key+'_bands']>=3 for v in s['scales'])
    # Any observed contrary side prevents promotion. Missing sides are unknown.
    if any(wins(s,'small') for s in sides):return 'contrary_edge'
    if any(wins(s,'large') for s in sides):return 'supported_extension'
    return 'unresolved_edge'


def rank_completeness(image,raw,seeds,rec,base,exterior_pairs,prior_edges):
    _safe(rec);_safe(base);size,scale,lab,_=_scene(image);sites,universe=_sites(seeds,scale,size)
    rows=base['candidates'];old=rec['candidates'];groups=base['ranked_groups'];ids=[g['representative_id'] for g in groups];gs={g['representative_id']:g for g in groups}
    if len(raw)!=len(rows) or len(old)!=len(rows) or len(gs)!=len(groups):raise ValueError('candidate count changed')
    quads=[]
    for i,(r,c,b) in enumerate(zip(raw,old,rows,strict=True),1):
        if c['candidate_id']!=i or any(c[k]!=b[k] for k in ('candidate_id','group_id','family')) or r['family']!=c['family']:raise ValueError('alignment changed')
        flat=[j for k in ('enclosed_seed_ids','crossing_seed_ids','outside_seed_ids') for j in c[k]]
        if len(flat)!=len(set(flat)) or set(flat)!=universe:raise ValueError('invalid seed membership')
        if any(type(b[k]) is not bool for k in ('spatial_supported','joint_supported')) or any(_count(b[k])>4 for k in ('centered_sides','displaced_sides','frame_limited_sides')):raise ValueError('invalid candidate evidence')
        quads.append(_quad(r['corners']))
    if sorted(i for g in groups for i in g['member_ids'])!=list(range(1,len(rows)+1)) or len({g['group_id'] for g in groups})!=len(groups) or any(g['representative_id'] not in g['member_ids'] or any(rows[i-1]['group_id']!=g['group_id'] for i in g['member_ids']) for g in groups):raise ValueError('invalid groups')
    ep=_index(exterior_pairs,set(ids));prior=set()
    for e in prior_edges:
        a,b=e['preferred'],e['alternative']
        if a==b or not {a,b}<=set(range(1,len(rows)+1)):raise ValueError('invalid previous edge')
        if {a,b}<=set(ids):prior.add((a,b))
    masks={i:_mask(quads[i-1],size,scale) for i in ids if rows[i-1]['spatial_supported']};edges=[];decisions=[]
    def compare(a,b):
        x,y=rows[a-1],rows[b-1];ra,rb=old[a-1],old[b-1];ma,mb=masks[a],masks[b];shared=ma&mb;na,nb=ma&~mb,mb&~ma;n=int(shared.sum())
        if x['joint_supported']!=y['joint_supported'] or gs[a]['any_joint_supported']!=gs[b]['any_joint_supported']:return 'protected_tier',{}
        if x['centered_sides']<y['centered_sides'] or x['displaced_sides']>y['displaced_sides']:return 'boundary_conflict',{}
        if not n or nb.sum()/n>.02 or not .03<=na.sum()/n<=.5:return 'geometry_tradeoff',{}
        ai,bi=set(ra['enclosed_seed_ids']),set(rb['enclosed_seed_ids']);ac,bc=set(ra['crossing_seed_ids']),set(rb['crossing_seed_ids']);ao,bo=set(ra['outside_seed_ids']),set(rb['outside_seed_ids'])
        if not bi<=ai or not (ai-bi)&bc or not ac<=bc or not ao<=bo:return 'no_unambiguous_recovery',{}
        e=ep.get(frozenset((a,b)))
        if not e or e['state']!='measured':return 'unmeasured_surface',{}
        own=e[_side(e,a)+'_only'];other=e[_side(e,b)+'_only']
        if abs(own['area_relative_to_shared']-na.sum()/n)>1e-9 or abs(other['area_relative_to_shared']-nb.sum()/n)>1e-9:raise ValueError('area disagreement')
        if min(_fraction(e['core_separation']),_fraction(e['exterior_separation']))<.75 or _count(own['tiles'])<6:return 'unmeasured_surface',{}
        c,f=_fraction(own['core_fraction']),_fraction(own['exterior_fraction'])
        if c+f>1+1e-9:raise ValueError('invalid surface fractions')
        if own['state']=='exterior_like' or c<=2*f or c*own['tiles']<6:return 'exterior_conflict',{}
        if not ai&bi&set(e['shared_core_seed_ids']):return 'weak_shared_structure',{}
        # Count unique observed sites, not seed-group multiplicity.
        xx,yy=sites.T;gained=int(na[yy,xx].sum());lost=int(nb[yy,xx].sum());common=int(shared[yy,xx].sum())
        rp,_=_sites([s for s in seeds if s['seed_id'] in (ai-bi)&bc],scale,size);rx,ry=rp.T;recovered=int(na[ry,rx].sum())
        detail=dict(recovered_groups=len(ai-bi),recovered_crossing_sites=recovered,gained_sites=gained,lost_sites=lost,shared_sites=common)
        if recovered<6 or common<6 or lost>.1*gained:return 'weak_recovery',detail
        # Positive surface evidence plus a physical-looking transition on a
        # displaced edge; unknown texture or missing boundaries never vote.
        sides=_paired_edges(lab,(quads[a-1]+.5)*scale-.5,(quads[b-1]+.5)*scale-.5);detail['sides']=sides
        vote=_edge_vote(sides)
        if vote=='supported_extension' and nb.any():
            reverse=_paired_edges(lab,(quads[b-1]+.5)*scale-.5,(quads[a-1]+.5)*scale-.5);detail['reverse_sides']=reverse
            if _edge_vote(reverse)=='supported_extension':vote='contrary_edge'
        return vote,detail
    for a,b in combinations(masks,2):
        for keep,drop in ((a,b),(b,a)):
            status,detail=compare(keep,drop)
            if status=='supported_extension' and (drop,keep) in prior:status='prior_conflict'
            decisions.append(dict(preferred=keep,alternative=drop,status=status,**detail))
            if status=='supported_extension' and (keep,drop) not in prior:edges.append(dict(preferred=keep,alternative=drop,reason=status))
    order,cycle=_order(ids,sorted(prior|{(e['preferred'],e['alternative']) for e in edges})) if edges else (ids,False)
    proposed=base['review_candidate_id'];reasons=list(base['review_reasons'])
    if proposed is not None and (not ids or proposed!=ids[0] or reasons):raise ValueError('invalid prior review')
    if proposed is not None and (cycle or order[0]!=proposed or any(e['alternative']==proposed for e in edges)):
        proposed=None;reasons.append('completeness_conflict')
    return dict(candidates=[dict(c) for c in rows],ranked_groups=[dict(gs[i],member_ids=list(gs[i]['member_ids'])) for i in order],completeness_decisions=decisions,completeness_edges=edges,cycle_fallback=cycle,review_candidate_id=proposed,review_reasons=reasons,review_status='shadow_review_proposal' if proposed is not None else 'manual_review_required',**SAFETY)
