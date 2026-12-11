"""Shadow-only comparison of surface ownership in competing quadrilaterals.

Local robust color/texture statistics, no learned model or reference labels.
Unobservable or inseparable surfaces are unknown, not negative evidence.
All hypotheses and geometry groups survive; only representatives are reordered.
"""
from __future__ import annotations
from itertools import combinations
import cv2
import numpy as np

SAFETY = dict(auto_select=None, auto_crop_allowed=False, requires_manual_confirmation=True)
# Resolution-normalized sampling, not a card color or layout template.
MAX_SIDE = 960
TILE = 12
MIN_TILES = 6


def _safe(obj):
    if any(k not in obj or obj[k] is not v for k, v in SAFETY.items()):
        raise ValueError('unsafe parent contract')


def _quad(corners):
    q = np.asarray(corners, np.float32)
    if q.shape != (4, 2) or not np.isfinite(q).all():
        raise ValueError('invalid quadrilateral')
    d = q-q.mean(axis=0)
    q = q[np.argsort(np.arctan2(d[:, 1], d[:, 0]))]
    if not cv2.isContourConvex(q) or cv2.contourArea(q) <= 0:
        raise ValueError('invalid quadrilateral')
    return q


def _scene(image):
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or min(image.shape[:2]) < 32:
        raise ValueError('invalid image')
    h, w = image.shape[:2]
    scale = min(MAX_SIDE/max(h, w), 1.)
    size = (max(1, round(w*scale)), max(1, round(h*scale)))
    im = cv2.resize(image, size, interpolation=cv2.INTER_AREA) if size != (w,h) else image
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    residual = np.abs(lab[:,:,0]-cv2.GaussianBlur(lab[:,:,0], (0,0), 1.2))
    ny, nx = size[1]//TILE, size[0]//TILE
    def blocks(a):
        return a[:ny*TILE,:nx*TILE].reshape(ny,TILE,nx,TILE,*a.shape[2:]).swapaxes(1,2).reshape(ny,nx,TILE*TILE,*a.shape[2:])
    color = np.median(blocks(lab),axis=2)
    texture = np.quantile(blocks(residual), .75, axis=2)
    # Fixed units for comparability: broad illumination changes are not proof.
    features = np.concatenate((color/np.array([16.,10.,10.]), texture[:,:,None]/6.),axis=2)
    return size, np.array([size[0]/w,size[1]/h]), features


def _mask(q, size, scale):
    m = np.zeros((size[1],size[0]),np.uint8)
    mapped = (q+.5)*scale-.5
    cv2.fillConvexPoly(m,np.rint(mapped*16).astype(np.int32),1,shift=4)
    return m.astype(bool)


def _tiles(mask, shape):
    ny,nx=shape
    return mask[:ny*TILE,:nx*TILE].reshape(ny,TILE,nx,TILE).mean(axis=(1,3)) >= .90


def _dist(query, bank, exclude_self=False):
    # Bound memory and use the nearest three observations, not a single outlier.
    out=[]
    for start in range(0,len(query),128):
        x=query[start:start+128]
        d=np.linalg.norm(x[:,None,:]-bank[None,:,:],axis=2)
        if exclude_self:d[np.arange(len(x)),np.arange(start,start+len(x))]=np.inf
        out.extend(np.partition(d,2,axis=1)[:,:3].mean(axis=1))
    return np.asarray(out)


def _classify(features, core, exterior):
    """Classify only where one observed surface is distinctly closer.

    Leave-one-out checks on both banks prevent forcing a decision between
    visually indistinguishable or internally inconsistent surfaces.
    """
    c,e=features[core],features[exterior]
    # Deterministic bounded banks in spatial scan order.
    c=c[np.linspace(0,len(c)-1,min(len(c),256),dtype=int)] if len(c) else c
    e=e[np.linspace(0,len(e)-1,min(len(e),256),dtype=int)] if len(e) else e
    if min(len(c),len(e))<MIN_TILES:return None
    def label(dc,de):
        return np.where((dc+.35<de)&(dc<=1.5),1,np.where((de+.35<dc)&(de<=1.5),-1,0))
    c_ok=float(np.mean(label(_dist(c,c,True),_dist(c,e))==1))
    e_ok=float(np.mean(label(_dist(e,c),_dist(e,e,True))==-1))
    if min(c_ok,e_ok)<.75:return None
    flat=features.reshape(-1,4)
    return label(_dist(flat,c),_dist(flat,e)).reshape(core.shape),c_ok,e_ok


def _region(labels, tiles):
    vals=labels[tiles];n=len(vals)
    c=float(np.mean(vals==1)) if n else None
    e=float(np.mean(vals==-1)) if n else None
    state='unmeasured'
    if n>=MIN_TILES:
        state='core_like' if c>=.75 and e<=.15 else 'exterior_like' if e>=.75 and c<=.15 else 'mixed_or_unknown'
    return dict(tiles=n,core_fraction=c,exterior_fraction=e,state=state)


def _seed_support(seeds, exclusive, labels, scale, target):
    # Count a seed only if most of its observed exclusive points agree. A
    # single seed is supporting context, not an independent vote or identity.
    ids=[]
    observed=_tiles(exclusive,labels.shape)
    for sid,p in seeds:
        xy=np.rint((p+.5)*scale-.5).astype(int);x,y=xy.T
        valid=(x>=0)&(y>=0)&(x<exclusive.shape[1])&(y<exclusive.shape[0])
        x,y=x[valid],y[valid]
        inside=exclusive[y,x];x,y=x[inside]//TILE,y[inside]//TILE
        valid=(x<labels.shape[1])&(y<labels.shape[0]);x,y=x[valid],y[valid]
        measured=observed[y,x];x,y=x[measured],y[measured]
        if len(x)>=max(3,.25*len(p)) and np.mean(labels[y,x]==target)>=.75:ids.append(sid)
    return ids


def _pair(a,b,features,scale,seeds):
    shared=a&b; union=a|b; aa=int(a.sum());bb=int(b.sum())
    if not min(aa,bb) or shared.sum()/min(aa,bb)<.70 or max(aa,bb)>2.5*min(aa,bb):
        return dict(state='incomparable_geometry')
    shape=features.shape[:2];only_a=a&~b;only_b=b&~a
    ta,tb=_tiles(only_a,shape),_tiles(only_b,shape)
    if max(ta.sum(),tb.sum())<MIN_TILES:return dict(state='insufficient_difference')
    # Compare local exterior around both candidates, never padded pixels.
    radius=max(TILE,round(np.sqrt(union.sum())*.10))
    near=cv2.distanceTransform((~union).astype(np.uint8),cv2.DIST_L2,5)<=radius
    core,ext=_tiles(shared,shape),_tiles(near&~union,shape)
    result=_classify(features,core,ext)
    if result is None:return dict(state='unresolved_surfaces',core_tiles=int(core.sum()),exterior_tiles=int(ext.sum()))
    labels,cs,es=result
    ra,rb=_region(labels,ta),_region(labels,tb)
    for region,mask in ((ra,only_a),(rb,only_b)):
        region['area_relative_to_shared']=float(mask.sum()/shared.sum())
        region['core_seed_ids']=_seed_support(seeds,mask,labels,scale,1)
        region['exterior_seed_ids']=_seed_support(seeds,mask,labels,scale,-1)
    return dict(state='measured',core_tiles=int(core.sum()),exterior_tiles=int(ext.sum()),core_separation=cs,exterior_separation=es,shared_core_seed_ids=_seed_support(seeds,shared,labels,scale,1),a_only=ra,b_only=rb)


def _prefer(a,b,ev,ea,eb):
    if ev['state']!='measured':return None
    # Unknown frame evidence does not veto a comparison, but an actual loss
    # of centered evidence or new displaced transition does.
    if not a['spatial_supported'] or not b['spatial_supported']:return None
    if a['joint_supported']!=b['joint_supported']:return None
    if a['centered_sides']<b['centered_sides'] or a['displaced_sides']>b['displaced_sides']:return None
    own,other=ev['a_only'],ev['b_only']
    ai,bi=set(ea['enclosed_seed_ids']),set(eb['enclosed_seed_ids'])
    ac,bc=set(ea['crossing_seed_ids']),set(eb['crossing_seed_ids'])
    if not ai&bi&set(ev['shared_core_seed_ids']):return None
    # Do not trade a lost or newly crossed structure for unknown appearance.
    lost=(bi-ai)|(ac-bc)|(bc-(ai|ac))
    gained=ai-bi
    if lost-set(other['exterior_seed_ids']) or gained-set(own['core_seed_ids']):return None
    # A narrower candidate excludes confidently exterior-like extra material.
    if other['state']=='exterior_like' and not other['core_seed_ids'] and (own['area_relative_to_shared']<=.02 or own['state']=='core_like'):
        return 'excludes_exterior_surface'
    # An expansion needs surface continuity AND actual recovered structure.
    recovered=gained & bc
    if own['state']=='core_like' and other['area_relative_to_shared']<=.02 and recovered and gained<=bc and not lost:
        return 'recovers_core_structure'
    return None


def _order(ids,edges):
    pending=set(ids);out=[];incoming={i:set() for i in ids}
    for a,b in edges:incoming[b].add(a)
    while pending:
        ready=[i for i in ids if i in pending and not incoming[i]&pending]
        if not ready:return list(ids),True
        i=ready[0];pending.remove(i);out.append(i)
    return out,False


def rank_ownership(image,candidates,seeds,reconciliation,baseline):
    _safe(reconciliation);_safe(baseline)
    size,scale,features=_scene(image)
    old=baseline['candidates'];rec=reconciliation['candidates']
    if not len(candidates)==len(old)==len(rec):raise ValueError('candidate count changed')
    quads=[]
    for i,(c,o,r) in enumerate(zip(candidates,old,rec,strict=True),1):
        if o['candidate_id']!=i or any(o[k]!=r[k] for k in ('candidate_id','family','group_id')) or c['family']!=o['family']:raise ValueError('candidate alignment changed')
        quads.append(_quad(c['corners']))
    seed_points=[];seen=set()
    for s in seeds:
        sid=s['seed_id'];p=np.asarray(s['points'],np.float32)
        if type(sid) is not int or sid<=0 or sid in seen or p.ndim!=2 or p.shape[1]!=2 or not len(p) or not np.isfinite(p).all():raise ValueError('invalid seed')
        seen.add(sid);seed_points.append((sid,p))
    for r in rec:
        lists=[r[k] for k in ('enclosed_seed_ids','crossing_seed_ids','outside_seed_ids')]
        flat=[i for v in lists for i in v]
        if len(flat)!=len(set(flat)) or set(flat)!=seen:raise ValueError('seed membership mismatch')
    groups=baseline['ranked_groups'];ids=[g['representative_id'] for g in groups]
    members=[];gids=set()
    for g in groups:
        gid=g['group_id'];m=g['member_ids']
        if gid in gids or g['representative_id'] not in m or any(type(i) is not int or not 1<=i<=len(old) or old[i-1]['group_id']!=gid for i in m):raise ValueError('invalid group')
        gids.add(gid);members.extend(m)
    if sorted(members)!=list(range(1,len(old)+1)):raise ValueError('incomplete groups')
    masks={i:_mask(quads[i-1],size,scale) for i in ids if old[i-1]['spatial_supported']}
    pairs=[];edges=[]
    for a,b in combinations(masks,2):
        ev=_pair(masks[a],masks[b],features,scale,seed_points)
        x,y=old[a-1],old[b-1];rx,ry=rec[a-1],rec[b-1]
        reason=_prefer(x,y,ev,rx,ry)
        reverse=None
        if ev['state']=='measured':reverse=_prefer(y,x,{**ev,'a_only':ev['b_only'],'b_only':ev['a_only']},ry,rx)
        if reason and not reverse:edges.append(dict(preferred=a,alternative=b,reason=reason))
        elif reverse and not reason:edges.append(dict(preferred=b,alternative=a,reason=reverse))
        pairs.append(dict(a=a,b=b,**ev))
    ordered,cycle=_order(ids,[(e['preferred'],e['alternative']) for e in edges])
    by_id={g['representative_id']:g for g in groups}
    proposed=baseline['review_candidate_id'];reasons=list(baseline['review_reasons'])
    if proposed is not None and (not ids or proposed!=ids[0] or reasons):raise ValueError('invalid baseline review')
    if proposed is not None and (cycle or not ordered or ordered[0]!=proposed or any(e['alternative']==proposed for e in edges)):
        proposed=None;reasons.append('ownership_conflict')
    return dict(candidates=[dict(c) for c in old],ranked_groups=[dict(by_id[i]) for i in ordered],ownership_pairs=pairs,ownership_edges=edges,cycle_fallback=cycle,
                baseline_top_id=ids[0] if ids else None,review_candidate_id=proposed,review_reasons=reasons,
                review_status='shadow_review_proposal' if proposed is not None else 'manual_review_required',**SAFETY)
