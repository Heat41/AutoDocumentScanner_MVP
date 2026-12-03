"""PR10.3 shadow ranking: local competing interfaces and deduplicated ink sites.

Two observed tile scales, no inferred pixels, labels, or new geometry. A local
appearance transition is advisory, not proof of a physical document edge.
"""
from __future__ import annotations
from itertools import combinations
import cv2
import numpy as np
from autodocscanner.core.pr102_exterior_ownership import SAFETY, _safe, _quad, _mask, _order


def _scene(im):
    if not isinstance(im,np.ndarray) or im.dtype!=np.uint8 or im.ndim!=3 or im.shape[2]!=3 or min(im.shape[:2])<32:raise ValueError('invalid image')
    h,w=im.shape[:2];s=min(1.,960/max(h,w));size=(max(1,round(w*s)),max(1,round(h*s)))
    lab=cv2.cvtColor(cv2.resize(im,size,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2LAB).astype(np.float32)
    l=lab[:,:,0];tex=np.abs(l-cv2.GaussianBlur(l,(0,0),1.2))
    return size,np.array([size[0]/w,size[1]/h]),lab,tex


def _blocks(a,t):
    h,w=a.shape[:2];ny,nx=h//t,w//t
    return a[:ny*t,:nx*t].reshape(ny,t,nx,t,*a.shape[2:]).swapaxes(1,2).reshape(ny,nx,t*t,*a.shape[2:])


def _features(lab,tex,t):
    return np.concatenate((np.median(_blocks(lab,t),axis=2)/[16.,10.,10.],np.quantile(_blocks(tex,t),.75,axis=2)[...,None]/6.),axis=2)


def _regions(a,b,t):
    masks=(a&b,a&~b,b&~a,~(a|b))
    out=np.zeros((a.shape[0]//t,a.shape[1]//t),np.int8)
    for i,m in enumerate(masks,1):out[_blocks(m,t).mean(axis=2)>=.85]=i
    return out


def _links(reg,f,u,v):
    # Only adjacent tiles, or one mixed tile between observed pure tiles.
    # Count each fringe tile once, avoiding orientation/duplicate vote bias.
    vals={}
    for dy,dx in ((0,1),(1,0),(0,-1),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)):
        y,x=np.where(reg==u)
        for step in (1,2):
            yy,xx=y+dy*step,x+dx*step;ok=(yy>=0)&(yy<reg.shape[0])&(xx>=0)&(xx<reg.shape[1]);i=np.flatnonzero(ok)
            if step==2:i=i[reg[y[i]+dy,x[i]+dx]==0]
            i=i[reg[yy[i],xx[i]]==v]
            d=np.linalg.norm(f[y[i],x[i]]-f[yy[i],xx[i]],axis=1)
            for k,z in zip(i,d):vals.setdefault((int(y[k]),int(x[k])),[]).append(float(z))
    ds=np.array([np.median(v) for v in vals.values()]);n=len(ds)
    return dict(links=n,continuous=float(np.mean(ds<=1.0)) if n else None,separated=float(np.mean(ds>=2.0)) if n else None)


def _local_sites(reg,f,sites,t,fringe):
    """At unique observed ink sites, compare nearby shared/exterior substrate.
    Unknown stays unknown; never vote using duplicate seed group memberships.
    """
    # sites are original working-image x,y coordinates; partial edge tiles excluded.
    if not len(sites):return dict(total=0,core=0,exterior=0,unknown=0)
    x,y=(sites//t).T;valid=(x>=0)&(x<reg.shape[1])&(y>=0)&(y<reg.shape[0]);x,y=x[valid],y[valid]
    pure=reg[y,x]==fringe;x,y=x[pure],y[pure]
    count=dict(total=len(sites),core=0,exterior=0,unknown=len(sites))
    for tile,n in zip(*np.unique(np.column_stack((y,x)),axis=0,return_counts=True)):
        Y,X=map(int,tile);loy,hiy=max(0,Y-8),min(reg.shape[0],Y+9);lox,hix=max(0,X-8),min(reg.shape[1],X+9)
        rr=reg[loy:hiy,lox:hix];ff=f[loy:hiy,lox:hix];dist=[]
        for label in (1,4):
            pts=np.argwhere(rr==label);d=np.sum((pts+[loy-Y,lox-X])**2,axis=1);idx=np.argsort(d,kind='stable')[:3]
            if len(idx)<3 or d[idx[-1]]>64:break
            p=pts[idx];dist.append(float(np.median(np.linalg.norm(ff[p[:,0],p[:,1]]-f[Y,X],axis=1))))
        if len(dist)!=2:continue
        c,e=dist
        label='core' if c<=1.5 and e-c>=.6 else 'exterior' if e<=1.5 and c-e>=.6 else None
        if label:count[label]+=int(n);count['unknown']-=int(n)
    return count


def _sites(seeds,scale,size):
    pts=[];seen=set()
    for s in seeds:
        sid=s['seed_id'];p=np.asarray(s['points'],np.float64)
        if type(sid)is not int or sid<=0 or sid in seen or p.ndim!=2 or p.shape[1]!=2 or not len(p) or not np.isfinite(p).all():raise ValueError('invalid seed')
        seen.add(sid);xy=np.rint((p+.5)*scale-.5).astype(np.int64);ok=(xy[:,0]>=0)&(xy[:,0]<size[0])&(xy[:,1]>=0)&(xy[:,1]<size[1]);pts.extend(xy[ok].tolist())
    return np.unique(np.array(pts,dtype=int).reshape(-1,2),axis=0),seen


def _interface(ev,kind):
    return ev['links']>=6 and ev[kind]>=.65


def _site_support(s,kind):
    return s['total']>=3 and s[kind]>=.65*s['total'] and s['core' if kind=='exterior' else 'exterior']<=.10*s['total']


def _pair(a,b,fs,sites):
    shared=a&b;aa,bb=int(a.sum()),int(b.sum());n=int(shared.sum())
    if not min(aa,bb) or n/min(aa,bb)<.70 or max(aa,bb)>2.5*min(aa,bb):return dict(state='incomparable_geometry')
    xa,xb=a&~b,b&~a;regions=[]
    x,y=sites.T;sa,sb=sites[xa[y,x]],sites[xb[y,x]]
    for t,f in fs:
        r=_regions(a,b,t);ev={}
        for key,label,p in (('a',2,sa),('b',3,sb)):
            ev[key]=dict(tiles=int(np.sum(r==label)),inner=_links(r,f,label,1),outer=_links(r,f,label,4),sites=_local_sites(r,f,p,t,label))
        regions.append(dict(tile=t,**ev))
    return dict(state='measured',a_fraction=float(xa.sum()/n),b_fraction=float(xb.sum()/n),shared_sites=int(np.sum(shared[y,x])),scales=regions)


def _prefer(a,b,ev,side,ra,rb):
    if ev['state']!='measured' or not a['spatial_supported'] or not b['spatial_supported'] or a['joint_supported']!=b['joint_supported']:return None
    if a['centered_sides']<b['centered_sides'] or a['displaced_sides']>b['displaced_sides'] or ev['shared_sites']<6:return None
    other='b' if side=='a' else 'a'
    # Ignore only a very small competing sliver, not substantial tradeoffs.
    if ev[side+'_fraction']<=.02 and ev[other+'_fraction']>=.03 and all(s[side]['sites']['total']==0 for s in ev['scales']):
        if all(_interface(s[other]['inner'],'separated') and _interface(s[other]['outer'],'continuous') and _site_support(s[other]['sites'],'exterior') for s in ev['scales']):return 'locally_exterior_fringe'
    if ev[other+'_fraction']<=.02 and ev[side+'_fraction']>=.03 and all(s[other]['sites']['total']==0 for s in ev['scales']):
        # Need actual recovered ink from a previously crossing group, not just area.
        if set(ra['enclosed_seed_ids'])&set(rb['crossing_seed_ids']) and all(_interface(s[side]['inner'],'continuous') and _interface(s[side]['outer'],'separated') and _site_support(s[side]['sites'],'core') for s in ev['scales']):return 'locally_connected_recovery'
    return None


def rank_local(image,raw,seeds,rec,base):
    _safe(rec);_safe(base);size,scale,lab,tex=_scene(image);sites,universe=_sites(seeds,scale,size)
    rows=base['candidates'];old=rec['candidates'];groups=base['ranked_groups'];ids=[g['representative_id'] for g in groups]
    if len(raw)!=len(rows) or len(old)!=len(rows):raise ValueError('candidate count changed')
    quads=[]
    for i,(r,c,b) in enumerate(zip(raw,old,rows,strict=True),1):
        if c['candidate_id']!=i or any(c[k]!=b[k] for k in ('candidate_id','group_id','family')) or r['family']!=c['family']:raise ValueError('alignment changed')
        flat=[j for k in ('enclosed_seed_ids','crossing_seed_ids','outside_seed_ids') for j in c[k]]
        if len(flat)!=len(set(flat)) or set(flat)!=universe:raise ValueError('invalid seed membership')
        quads.append(_quad(r['corners']))
    members=[i for g in groups for i in g['member_ids']]
    if sorted(members)!=list(range(1,len(rows)+1)) or len(set(g['group_id'] for g in groups))!=len(groups) or any(g['representative_id'] not in g['member_ids'] or any(rows[i-1]['group_id']!=g['group_id'] for i in g['member_ids']) for g in groups):raise ValueError('invalid groups')
    t=max(4,round(min(size)/60));fs=[(z,_features(lab,tex,z)) for z in (t,2*t) if min(size)>=z]
    masks={i:_mask(quads[i-1],size,scale) for i in ids if rows[i-1]['spatial_supported']};pairs=[];edges=[]
    for a,b in combinations(masks,2):
        ev=_pair(masks[a],masks[b],fs,sites);x,y=rows[a-1],rows[b-1];ra,rb=old[a-1],old[b-1]
        ab=_prefer(x,y,ev,'a',ra,rb) if len(fs)==2 else None;ba=_prefer(y,x,ev,'b',rb,ra) if len(fs)==2 else None
        if bool(ab)!=bool(ba):edges.append(dict(preferred=a if ab else b,alternative=b if ab else a,reason=ab or ba))
        pairs.append(dict(a=a,b=b,**ev))
    ordered,cycle=_order(ids,[(e['preferred'],e['alternative']) for e in edges]);byid={g['representative_id']:g for g in groups}
    proposed=base['review_candidate_id'];reasons=list(base['review_reasons'])
    if proposed is not None and (not ids or proposed!=ids[0] or reasons):raise ValueError('invalid review')
    if proposed is not None and (cycle or ordered[0]!=proposed or any(e['alternative']==proposed for e in edges)):
        proposed=None;reasons.append('local_continuity_conflict')
    return dict(candidates=[dict(c) for c in rows],ranked_groups=[dict(byid[i]) for i in ordered],local_pairs=pairs,local_edges=edges,cycle_fallback=cycle,review_candidate_id=proposed,review_reasons=reasons,review_status='shadow_review_proposal' if proposed is not None else 'manual_review_required',**SAFETY)
