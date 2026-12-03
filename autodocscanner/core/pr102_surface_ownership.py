"""Shadow-only comparative surface ownership, from original pixels.

Common-image tiles avoid comparing independently warped resolutions. A shared
surface is a local appearance model, not proof of document identity. Unknown
measurements never count as foreign or compatible. No new geometry or review
permission; only compare existing PR10.1 representatives.
"""
from __future__ import annotations
from itertools import combinations
import cv2
import numpy as np

SAFETY = dict(auto_select=None, auto_crop_allowed=False, requires_manual_confirmation=True)
MIN_CORE = 12
MIN_FRINGE = 6
MIN_SEED_TILES = 3
CORE_AGREEMENT = .70
FRINGE_AGREEMENT = .80


def _quad(points):
    q = np.asarray(points, np.float32)
    if q.shape != (4, 2) or not np.isfinite(q).all():
        raise ValueError('invalid quadrilateral')
    d = q-q.mean(axis=0)
    q = q[np.argsort(np.arctan2(d[:, 1], d[:, 0]))]
    if not cv2.isContourConvex(q) or cv2.contourArea(q) <= 0:
        raise ValueError('invalid quadrilateral')
    return q


def _tiles(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 32:
        raise ValueError('invalid image')
    h, w = image.shape[:2]
    scale = min(1., 1000/max(h,w))
    nw, nh = max(1,round(w*scale)), max(1,round(h*scale))
    sx, sy = nw/w, nh/h
    if min(nw,nh)<16:
        # A valid but extremely narrow image cannot support this grid.
        return np.empty((0,4)),(nh,nw),(0,0),6,np.array([sx,sy])
    lab = cv2.cvtColor(cv2.resize(image,(nw,nh),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2LAB).astype(np.float32)
    l = lab[:,:,0]
    residual = np.abs(l-cv2.GaussianBlur(l,(3,3),0))
    step = max(6,round(min(nw,nh)/40))
    ny,nx=nh//step,nw//step
    # Ignore partial edge tiles; do not replicate missing pixels.
    pixels=lab[:ny*step,:nx*step].reshape(ny,step,nx,step,3).transpose(0,2,1,3,4).reshape(ny*nx,step*step,3)
    texture=residual[:ny*step,:nx*step].reshape(ny,step,nx,step).transpose(0,2,1,3).reshape(ny*nx,step*step)
    features=np.column_stack((np.median(pixels,axis=1),np.quantile(texture,.75,axis=1)))
    return features,(nh,nw),(ny,nx),step,np.array([sx,sy])


def _coverage(q,shape,grid,step,scale):
    mask=np.zeros(shape,np.uint8)
    # pixel-center coordinate conversion, no fill beyond physical image
    p=(q+.5)*scale-.5
    cv2.fillConvexPoly(mask,np.rint(p*16).astype(np.int32),1,shift=4)
    ny,nx=grid
    return mask[:ny*step,:nx*step].reshape(ny,step,nx,step).mean(axis=(1,3)).ravel()


def _seed_tiles(seeds,grid,step,scale):
    ny,nx=grid; result={}
    for seed in seeds:
        i=seed['seed_id'];p=np.asarray(seed['points'],np.float64)
        if type(i) is not int or i<=0 or i in result or p.ndim!=2 or p.shape[1]!=2 or not len(p) or not np.isfinite(p).all():
            raise ValueError('invalid seed')
        x,y=np.floor(((p+.5)*scale-.5)/step).astype(int).T
        valid=(x>=0)&(x<nx)&(y>=0)&(y<ny)
        result[i]=np.unique(y[valid]*nx+x[valid])
    return result


def _model(features,common):
    if int(common.sum())<MIN_CORE:return None
    core=features[common]; center=np.median(core,axis=0)
    # Lab and local luminance texture have distinct units. Floors tolerate
    # ink and quantization; caps prevent heterogeneous cores from accepting
    # every possible surface. Provisional, not fitted to development photos.
    mad=np.median(np.abs(core-center),axis=0)
    limits=np.clip(3*mad,[12,7,7,3],[24,14,14,8])
    matches=np.all(np.abs(features-center)<=limits,axis=1)
    agreement=float(matches[common].mean())
    if agreement<CORE_AGREEMENT:return None
    return matches,agreement


def _fraction(matches,mask):
    return float(matches[mask].mean()) if mask.any() else None


def _ownership(matches,seed_tiles,grid):
    result={};ny,nx=grid
    for i,tiles in seed_tiles.items():
        if len(tiles)<MIN_SEED_TILES:result[i]='unknown';continue
        # Sample a deduplicated one-tile neighborhood around stroke sites.
        # The substrate around ink matters more than a single ink-heavy tile.
        yy,xx=np.divmod(tiles,nx); neighborhood=set()
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                y,x=yy+dy,xx+dx;ok=(y>=0)&(y<ny)&(x>=0)&(x<nx)
                neighborhood.update((y[ok]*nx+x[ok]).tolist())
        f=float(matches[sorted(neighborhood)].mean())
        result[i]='compatible' if f>=FRINGE_AGREEMENT else 'foreign' if f<=1-FRINGE_AGREEMENT+1e-9 else 'unknown'
    return result


def _ids(v):
    if not isinstance(v,list) or any(type(i) is not int or i<=0 for i in v) or len(set(v))!=len(v):raise ValueError('invalid membership')
    return set(v)


def _state(row,universe):
    inside,cross,outside=(_ids(row[k]) for k in ('enclosed_seed_ids','crossing_seed_ids','outside_seed_ids'))
    if inside&cross or inside&outside or cross&outside or inside|cross|outside!=universe:raise ValueError('inconsistent seed states')
    states=[s['state'] for s in row['sides']]
    if len(states)!=4 or any(s not in ('centered_transition','displaced_transition','ambiguous_transition','unresolved','frame_limited') for s in states):raise ValueError('invalid sides')
    return dict(inside=inside,cross=cross,centered=states.count('centered_transition'),displaced=states.count('displaced_transition'))


def _prefer(a,b,fa,fb,na,nb,ownership):
    """a over b: clear foreign fringe removal OR observed compatible recovery.

    Missing side evidence is not a contradiction, but positive centered
    evidence cannot be lost. Unknown lost seed ownership blocks promotion.
    Counts alone never justify expansion.
    """
    if a['centered']<b['centered'] or a['displaced']>b['displaced']:return None
    if not any(ownership[i]=='compatible' for i in a['inside']&b['inside']):return None
    lost=b['inside']-a['inside']; gained=a['inside']-b['inside']
    newly_crossed=a['cross']-b['cross']
    dropped_crossing=b['cross']-(a['inside']|a['cross'])
    if any(ownership[i]!='foreign' for i in lost|newly_crossed|dropped_crossing):return None
    if any(ownership[i]!='compatible' for i in gained):return None
    if nb>=MIN_FRINGE and fb<=1-FRINGE_AGREEMENT+1e-9 and (na==0 or (na>=MIN_FRINGE and fa>=FRINGE_AGREEMENT)):
        return 'foreign_fringe_removed'
    # Same appearance alone cannot prove a physical edge; recovery requires
    # a formerly crossing group, not merely extra background seed groups.
    if gained and gained<=b['cross'] and not lost and na>=MIN_FRINGE and fa>=FRINGE_AGREEMENT and nb==0:
        return 'compatible_crossing_recovered'
    return None


def _order(ids,edges):
    remaining=set(ids); incoming={i:set() for i in ids}
    for a,b in edges:incoming[b].add(a)
    result=[]
    while remaining:
        ready=[i for i in ids if i in remaining and not incoming[i]&remaining]
        if not ready:return list(ids),True
        i=ready[0];remaining.remove(i);result.append(i)
    return result,False


def audit_ownership(image,raw,seeds,reconciliation,baseline):
    for parent in (reconciliation,baseline):
        if any(k not in parent or parent[k] is not v for k,v in SAFETY.items()):raise ValueError('unsafe parent')
    old=reconciliation['candidates']; base=baseline['candidates']
    if len(raw)!=len(old) or len(old)!=len(base):raise ValueError('candidate count changed')
    features,shape,grid,step,scale=_tiles(image)
    seed_tiles=_seed_tiles(seeds,grid,step,scale);universe=set(seed_tiles)
    states=[];quads=[]
    for i,(c,r,b) in enumerate(zip(raw,old,base,strict=True),1):
        if r['candidate_id']!=i or b['candidate_id']!=i or c['family']!=r['family'] or any(r[k]!=b[k] for k in ('family','group_id')):raise ValueError('candidate alignment changed')
        states.append(_state(r,universe));quads.append(_quad(c['corners']))
    groups=baseline['ranked_groups'];ids=[g['representative_id'] for g in groups];seen=set();gids=set()
    for g in groups:
        members=_ids(g['member_ids']);gid=g['group_id']
        if gid in gids or g['representative_id'] not in members or seen&members or any(i>len(base) or base[i-1]['group_id']!=gid for i in members):raise ValueError('invalid group')
        seen|=members;gids.add(gid)
    if seen!=set(range(1,len(base)+1)):raise ValueError('incomplete groups')
    proposal=baseline['review_candidate_id']; reasons=list(baseline['review_reasons'])
    if proposal is not None and (not ids or proposal!=ids[0] or reasons):raise ValueError('invalid baseline review')
    masks={i:_coverage(quads[i-1],shape,grid,step,scale) for i in ids if base[i-1]['spatial_supported']}
    pairs=[];edges=[]
    for a,b in combinations(ids,2):
        if a not in masks or b not in masks or base[a-1]['joint_supported']!=base[b-1]['joint_supported']:continue
        qa,qb=quads[a-1],quads[b-1];aa,bb=cv2.contourArea(qa),cv2.contourArea(qb)
        overlap=max(0.,float(cv2.intersectConvexConvex(qa,qb)[0]))
        if overlap/min(aa,bb)<.65 or overlap/(aa+bb-overlap)<.55:continue
        ma,mb=masks[a],masks[b];common=(ma>=.9)&(mb>=.9)
        onlya=(ma>=.9)&(mb<=.1);onlyb=(mb>=.9)&(ma<=.1)
        na,nb=int(onlya.sum()),int(onlyb.sum())
        p=dict(a=a,b=b,common_tiles=int(common.sum()),a_exclusive_tiles=na,b_exclusive_tiles=nb,status='unresolved',preferred=None)
        model=_model(features,common)
        if model is not None:
            matches,agreement=model;fa,fb=_fraction(matches,onlya),_fraction(matches,onlyb)
            own=_ownership(matches,seed_tiles,grid);x,y=states[a-1],states[b-1]
            p.update(core_agreement=agreement,a_exclusive_agreement=fa,b_exclusive_agreement=fb,
                     a_enclosed_ownership={k:sum(own[i]==k for i in x['inside']) for k in ('compatible','foreign','unknown')},
                     b_enclosed_ownership={k:sum(own[i]==k for i in y['inside']) for k in ('compatible','foreign','unknown')})
            ab=_prefer(x,y,fa,fb,na,nb,own);ba=_prefer(y,x,fb,fa,nb,na,own)
            p['status']='no_clear_preference'
            if bool(ab)!=bool(ba):
                preferred,alternative,reason=(a,b,ab) if ab else (b,a,ba)
                p.update(status=reason,preferred=preferred);edges.append((preferred,alternative))
        pairs.append(p)
    ordered,cycle=_order(ids,edges);byid={g['representative_id']:g for g in groups}
    if proposal is not None and (cycle or ordered[0]!=proposal or any(b==proposal for a,b in edges)):
        proposal=None;reasons.append('surface_ownership_conflict')
    return dict(ranked_groups=[byid[i] for i in ordered],pair_evidence=pairs,ownership_edges=[dict(preferred=a,alternative=b) for a,b in edges],cycle_fallback=cycle,
                review_candidate_id=proposal,review_status='shadow_review_proposal' if proposal is not None else 'manual_review_required',review_reasons=reasons,**SAFETY)
