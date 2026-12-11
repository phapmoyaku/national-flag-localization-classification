"""Shared HOG/HSV feature extraction and candidate inference."""
from __future__ import annotations
from typing import Any
import os
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from skimage.feature import hog
from skimage.feature._hoghistogram import hog_histograms
from threadpoolctl import threadpool_limits
_CPU_WORKERS = min(os.cpu_count() or 4, 4)
_LOC_EXECUTOR = ThreadPoolExecutor(max_workers=_CPU_WORKERS)


HOG_DEFAULT_IMAGE_SIZE = (128, 96)
HSV_DEFAULT_BINS = (18, 16, 16)
HSV_DEFAULT_GRIDS = (1, 2, 4)
HSV_DEFAULT_JOINT_BINS = (8, 8)
HSV_DEFAULT_HUE_MIN_S = 30
HSV_DEFAULT_HUE_MIN_V = 32

def coarse_scores(coarse, features):
    margin = coarse['foreground'].decision_function(features) / coarse['margin_scale']
    flag = 1 / (1 + np.exp(-np.clip(margin, -20, 20)))
    coarse['quality'].n_jobs = 2 if len(features) > 128 else 1
    return .25 * flag + .75 * np.clip(coarse['quality'].predict(features), 0, 1)


def propose(image, coarse, budget=96):
    """Diverse learned windows plus color components, without a country-specific mask."""
    small, scale = _resize_for_localization(image)
    boxes = _generate_localization_windows(small)
    scores = coarse_scores(coarse, _window_feature_matrix(small, boxes))
    chosen = []
    for i in np.argsort(-scores, kind='stable'):
        if not chosen or _bbox_iou_many(boxes[i], chosen).max() < .65:
            chosen.append(boxes[i])
        if len(chosen) >= budget:
            break
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    masks = [((hsv[:,:,1]>55)&(hsv[:,:,2]>40)).astype(np.uint8)]
    for center in range(0,180,22):
        distance = np.abs(hsv[:,:,0].astype(float)-center)
        masks.append(((np.minimum(distance,180-distance)<18)&(hsv[:,:,1]>60)&(hsv[:,:,2]>40)).astype(np.uint8))
    h,w = small.shape[:2]
    for mask in masks:
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours,key=cv2.contourArea,reverse=True)[:2]:
            x,y,bw,bh=cv2.boundingRect(contour)
            if min(bw,bh)<8 or bw*bh<.001*h*w or not .25<bw/bh<5:
                continue
            for pad in (0.,.12,.3):
                chosen.append(_clip_box((x-pad*bw,y-pad*bh,x+(1+pad)*bw,y+(1+pad)*bh),w,h))
    chosen.append((0,0,w,h))
    original=list(dict.fromkeys(_clip_box(np.array(b)*np.array([*scale,*scale]),image.shape[1],image.shape[0]) for b in chosen))
    return original


def candidate_features(image, boxes, config):
    config=config or {}
    if len(boxes)==0:return np.empty((0,11988),np.float32)
    supported=(tuple(config.get('image_size',(128,96)))==(128,96)
        and _normalize_hog_cfg(config.get('hog_config'),HOG_DEFAULT_CONFIG)==HOG_DEFAULT_CONFIG
        and _normalize_hog_cfg(config.get('hog_coarse_config'),HOG_DEFAULT_COARSE_CONFIG)==HOG_DEFAULT_COARSE_CONFIG
        and tuple(config.get('hsv_bins',(18,16,16)))==(18,16,16)
        and tuple(config.get('hsv_grids',(1,2,4)))==(1,2,4)
        and tuple(config.get('joint_bins',(8,8)))==(8,8)
        and config.get('hue_min_s',30)==30 and config.get('hue_min_v',32)==32)
    if len(boxes)<8 or not supported:
        return np.stack([extract_hog_hsv_features(image[y1:y2,x1:x2],config) for x1,y1,x2,y2 in boxes])
    return _batch_candidate_features(image,boxes)


def _batch_candidate_features(image,boxes):
    """Vectorize the same HOG/HSV formula; preserve the scalar feature layout."""
    n=len(boxes)
    bgr=np.stack([cv2.resize(image[y1:y2,x1:x2],(128,96),interpolation=cv2.INTER_AREA)
                  for x1,y1,x2,y2 in boxes])
    gray=cv2.cvtColor(bgr.reshape(n*96,128,3),cv2.COLOR_BGR2GRAY).reshape(n,96,128).astype(np.float64)
    np.sqrt(gray,out=gray)
    grow=np.zeros_like(gray);gcol=np.zeros_like(gray)
    grow[:,1:-1,:]=gray[:,2:,:]-gray[:,:-2,:]
    gcol[:,:,1:-1]=gray[:,:,2:]-gray[:,:,:-2]
    def batch_hog(cell):
        rows,cols=96//cell,128//cell
        histogram=np.zeros((n*rows,cols,9),np.float64)
        hog_histograms(gcol.reshape(n*96,128),grow.reshape(n*96,128),cell,cell,
                       128,n*96,cols,n*rows,9,histogram)
        cells=histogram.reshape(n,rows,cols,9)
        blocks=np.concatenate([cells[:,:-1,:-1],cells[:,:-1,1:],cells[:,1:,:-1],cells[:,1:,1:]],axis=3)
        norm=np.sqrt(np.sum(blocks*blocks,axis=3,keepdims=True)+1e-10)
        values=np.minimum(blocks/norm,.2)
        values/=np.sqrt(np.sum(values*values,axis=3,keepdims=True)+1e-10)
        return values.reshape(n,-1).astype(np.float32)
    fine=batch_hog(8);coarse=batch_hog(16)
    hsv=cv2.cvtColor(bgr.reshape(n*96,128,3),cv2.COLOR_BGR2HSV).reshape(n,96,128,3)
    hue=(hsv[:,:,:,0]//10).astype(np.int32)
    saturation=(hsv[:,:,:,1]>>4).astype(np.int32);value=(hsv[:,:,:,2]>>4).astype(np.int32)
    joint_hs=(hsv[:,:,:,0].astype(np.int32)*8//180)*8+(hsv[:,:,:,1]>>5)
    joint_sv=(hsv[:,:,:,1].astype(np.int32)>>5)*8+(hsv[:,:,:,2]>>5)
    valid=(hsv[:,:,:,1]>=30)&(hsv[:,:,:,2]>=32)
    base=[];enhanced=[]
    def counts(a,bins,r0,r1,c0,c1,mask=None):
        indices=a[:,r0:r1,c0:c1].reshape(n,-1)+np.arange(n,dtype=np.int32)[:,None]*bins
        weights=mask[:,r0:r1,c0:c1].reshape(-1) if mask is not None else None
        return np.bincount(indices.ravel(),weights=weights,minlength=n*bins).reshape(n,bins).astype(np.float32)
    def normalize(a):return a/np.maximum(a.sum(axis=1,keepdims=True),1.)
    for grid in (1,2,4):
        for row in range(grid):
            for col in range(grid):
                r0,r1=row*96//grid,(row+1)*96//grid;c0,c1=col*128//grid,(col+1)*128//grid
                h=counts(hue,18,r0,r1,c0,c1);s=counts(saturation,16,r0,r1,c0,c1);v=counts(value,16,r0,r1,c0,c1)
                base.extend([normalize(h),normalize(s),normalize(v)])
                mh=counts(hue,18,r0,r1,c0,c1,valid)
                hs=counts(joint_hs,64,r0,r1,c0,c1);sv=counts(joint_sv,64,r0,r1,c0,c1)
                enhanced.extend([np.sqrt(normalize(a))/grid for a in (mh,s,v,hs,sv)])
    return np.concatenate([fine,np.concatenate(base,axis=1),coarse,np.concatenate(enhanced,axis=1)],axis=1)


def candidate_coarse_scores(image,boxes,coarse):
    small,scale=_resize_for_localization(image)
    mapped=[_clip_box(np.array(b)/np.array([*scale,*scale]),small.shape[1],small.shape[0]) for b in boxes]
    return coarse_scores(coarse,_window_feature_matrix(small,mapped))


def ranking_scores(margin,quality,coarse,weight,kind):
    primary=1/(1+np.exp(-np.clip(margin,-30,30))) if kind=='foreground' else quality
    return (1-weight)*primary+weight*coarse


def expanded_boundary(image,box):
    small,scale=_resize_for_localization(image)
    mapped=_clip_box(np.array(box)/np.array([*scale,*scale]),small.shape[1],small.shape[0])
    expanded=complete_boundary(small,mapped)
    return _clip_box(np.array(expanded)*np.array([*scale,*scale]),image.shape[1],image.shape[0])


class BaseFlagLocalizer:
    def __init__(self, bundle):
        self.bundle=bundle
        self.training_summary=bundle.get('training_summary',{})

    def score_features(self, features):
        return self.bundle['verifier'].decision_function(features)

    def detect(self, image, return_candidates=False):
        with threadpool_limits(limits=4):
            return self._detect(image,return_candidates)

    def _detect(self, image, return_candidates=False):
        b=self.bundle
        boxes=propose(image,b['coarse'],b.get('proposal_budget',96))
        features=candidate_features(image,boxes,b['feature_config'])
        embedded=b['embedding'].transform(features)
        margin=b['verifier'].decision_function(embedded)
        quality=np.clip(b['box_quality'].predict(embedded),0,1) if b.get('box_quality') is not None else 1/(1+np.exp(-margin))
        eligible=np.flatnonzero(margin>=b.get('min_margin',0.))
        # IoU quality ranks only proposals accepted by the flag/background SVM.
        weight=b.get('coarse_weight',0.)
        low=candidate_coarse_scores(image,boxes,b['coarse']) if weight else np.zeros(len(boxes))
        ranking=ranking_scores(margin,quality,low,weight,b.get('rank','quality'))
        best=int(eligible[np.argmax(ranking[eligible])]) if len(eligible) else int(np.argmax(margin))
        box=boxes[best];final_margin=float(margin[best]);final_quality=float(quality[best]);final_score=float(ranking[best]);completed=False
        if len(eligible) and b.get('complete_boundary',False):
            expanded=expanded_boundary(image,box)
            if expanded!=box:
                f=candidate_features(image,[expanded],b['feature_config']);e=b['embedding'].transform(f)
                em=float(b['verifier'].decision_function(e)[0]);eq=float(np.clip(b['box_quality'].predict(e)[0],0,1))
                if em>=b.get('min_margin',0.) and eq>=final_quality-b.get('completion_tolerance',.4):
                    ec=float(candidate_coarse_scores(image,[expanded],b['coarse'])[0]) if weight else 0.
                    final_score=float(ranking_scores(np.array([em]),np.array([eq]),np.array([ec]),weight,b.get('rank','quality'))[0])
                    box=expanded;final_margin=em;final_quality=eq;completed=True
        result=dict(bbox=list(box),localization_score=final_score,box_quality=final_quality,
                    detected=bool(len(eligible)),foreground_margin=final_margin,boundary_completed=completed)
        if not len(eligible):
            result['rejection_reason']='SVM cờ/nền chưa chấp nhận vùng ứng viên nào; không ép phân loại nền thành quốc gia.'
        if return_candidates:
            result.update(candidate_boxes=[list(x) for x in boxes],candidate_margins=margin.tolist(),candidate_quality=quality.tolist())
        return result

HOG_DEFAULT_CONFIG: dict[str, Any] = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
    "transform_sqrt": True,
}

HOG_DEFAULT_COARSE_CONFIG: dict[str, Any] = {
    **HOG_DEFAULT_CONFIG,
    "pixels_per_cell": (16, 16),
}

LOC_CONFIG: dict[str, Any] = {
    "version": "flag_localizer_v1",
    "seed": 42,
    "max_side": 480,
    "min_side": 12,
    "max_candidates": 6500,
    "per_shape": 95,
    "scales": (0.0015, 0.003, 0.006, 0.012, 0.025, 0.05, 0.10, 0.20, 0.40, 0.70),
    "ratios": (0.5, 0.75, 1.0, 1.5, 2.0, 3.0),
    "min_score": 0.40,
    "n_trees": 80,
    "hard_negative_images": 100,
}

def _bbox_iou_many(box: list[float] | tuple[float, ...], boxes: Any) -> np.ndarray:
    arr = np.asarray(boxes, np.float32).reshape(-1, 4)
    if len(arr) == 0:
        return np.zeros(0, np.float32)
    b = np.asarray(box, np.float32)
    wh = np.maximum(0, np.minimum(b[2:], arr[:, 2:]) - np.maximum(b[:2], arr[:, :2]))
    inter = wh[:, 0] * wh[:, 1]
    area = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    other = np.maximum(0, arr[:, 2] - arr[:, 0]) * np.maximum(0, arr[:, 3] - arr[:, 1])
    return inter / np.maximum(area + other - inter, 1e-8)

def _clip_box(
    box: list[float] | tuple[float, ...] | np.ndarray,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = np.rint(box).astype(int)
    x1 = int(np.clip(x1, 0, width - 1))
    y1 = int(np.clip(y1, 0, height - 1))
    x2 = int(np.clip(x2, x1 + 1, width))
    y2 = int(np.clip(y2, y1 + 1, height))
    return (x1, y1, x2, y2)

def _resize_for_localization(image: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    h, w = image.shape[:2]
    s = min(1.0, LOC_CONFIG["max_side"] / max(h, w))
    if s < 1.0:
        image = cv2.resize(
            image,
            (max(1, round(w * s)), max(1, round(h * s))),
            interpolation=cv2.INTER_AREA,
        )
    return image, (w / image.shape[1], h / image.shape[0])

def _localization_features(crop: np.ndarray) -> np.ndarray:
    a = cv2.resize(crop, (64, 48), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    h = hog(
        g,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=True,
    ).astype(np.float32)
    h /= max(float(np.linalg.norm(h)), 1e-8)

    hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    parts = []
    for grid in (1, 2):
        for row in range(grid):
            for col in range(grid):
                region = np.ascontiguousarray(
                    hsv[
                        row * 48 // grid : (row + 1) * 48 // grid,
                        col * 64 // grid : (col + 1) * 64 // grid,
                    ]
                )
                for c, bins, upper in [(0, 18, 180), (1, 8, 256), (2, 8, 256)]:
                    v = cv2.calcHist([region], [c], None, [bins], [0, upper]).ravel()
                    v = np.sqrt(v / max(float(v.sum()), 1.0))
                    parts.append(v / grid)
    color = np.concatenate(parts)
    color /= max(float(np.linalg.norm(color)), 1e-8)
    return np.concatenate([h, 2 * color]).astype(np.float32)

def _extract_loc_chunk(
    image: np.ndarray, boxes: list[tuple[int, int, int, int]]
) -> np.ndarray:
    """Trích đặc trưng định vị HOG (64x48) + HSV grid (1,2) theo batch cho một nhóm cửa sổ.

    Giữ đúng công thức toán học như `localization_features` trong notebook
    (sai khác < 1e-7), đồng thời vector hóa toàn bộ phép tính theo lô.
    """
    n = len(boxes)
    grays = np.empty((n, 48, 64), dtype=np.float64)
    hsvs = np.empty((n, 48, 64, 3), dtype=np.uint8)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        a = cv2.resize(image[y1:y2, x1:x2], (64, 48), interpolation=cv2.INTER_AREA)
        grays[i] = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        hsvs[i] = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    np.multiply(grays, 1.0 / 255.0, out=grays)
    np.sqrt(grays, out=grays)

    g_row = np.zeros_like(grays)
    g_row[:, 1:-1, :] = grays[:, 2:, :] - grays[:, :-2, :]
    g_col = np.zeros_like(grays)
    g_col[:, :, 1:-1] = grays[:, :, 2:] - grays[:, :, :-2]

    orient_hist = np.zeros((n * 6, 8, 9), dtype=np.float64)
    hog_histograms(
        g_col.reshape(n * 48, 64),
        g_row.reshape(n * 48, 64),
        8,
        8,
        64,
        n * 48,
        8,
        n * 6,
        9,
        orient_hist,
    )

    cells = orient_hist.reshape(n, 6, 8, 9)
    blocks = np.concatenate(
        [
            cells[:, :-1, :-1, :],
            cells[:, :-1, 1:, :],
            cells[:, 1:, :-1, :],
            cells[:, 1:, 1:, :],
        ],
        axis=3,
    )
    eps2 = 1e-5**2
    norm1 = np.sqrt(np.sum(blocks * blocks, axis=3, keepdims=True) + eps2)
    out = np.minimum(blocks / norm1, 0.2)
    norm2 = np.sqrt(np.sum(out * out, axis=3, keepdims=True) + eps2)
    hog_vecs = (out / norm2).reshape(n, -1).astype(np.float32)
    hog_vecs /= np.maximum(np.linalg.norm(hog_vecs, axis=1, keepdims=True), 1e-8)

    # Histogram grid=1 chính là tổng 4 góc phần tư của grid=2
    qh = (hsvs[:, :, :, 0] // 10).astype(np.int32)
    qs = (hsvs[:, :, :, 1] >> 5).astype(np.int32)
    qv = (hsvs[:, :, :, 2] >> 5).astype(np.int32)
    h_offsets = (np.arange(n, dtype=np.int32) * 18)[:, None]
    sv_offsets = (np.arange(n, dtype=np.int32) * 8)[:, None]

    quad_h, quad_s, quad_v = [], [], []
    for r0, r1 in ((0, 24), (24, 48)):
        for c0, c1 in ((0, 32), (32, 64)):
            quad_h.append(
                np.bincount(
                    (qh[:, r0:r1, c0:c1].reshape(n, -1) + h_offsets).ravel(),
                    minlength=n * 18,
                )
                .reshape(n, 18)
                .astype(np.float32)
            )
            quad_s.append(
                np.bincount(
                    (qs[:, r0:r1, c0:c1].reshape(n, -1) + sv_offsets).ravel(),
                    minlength=n * 8,
                )
                .reshape(n, 8)
                .astype(np.float32)
            )
            quad_v.append(
                np.bincount(
                    (qv[:, r0:r1, c0:c1].reshape(n, -1) + sv_offsets).ravel(),
                    minlength=n * 8,
                )
                .reshape(n, 8)
                .astype(np.float32)
            )

    def _norm_hist(arr: np.ndarray, scale: float) -> np.ndarray:
        return (
            np.sqrt(arr / np.maximum(arr.sum(axis=1, keepdims=True), 1.0)) * scale
        ).astype(np.float32)

    color_parts = [
        _norm_hist(quad_h[0] + quad_h[1] + quad_h[2] + quad_h[3], 1.0),
        _norm_hist(quad_s[0] + quad_s[1] + quad_s[2] + quad_s[3], 1.0),
        _norm_hist(quad_v[0] + quad_v[1] + quad_v[2] + quad_v[3], 1.0),
    ]
    for bh, bs, bv in zip(quad_h, quad_s, quad_v):
        color_parts.extend(
            [_norm_hist(bh, 0.5), _norm_hist(bs, 0.5), _norm_hist(bv, 0.5)]
        )

    color_vecs = np.concatenate(color_parts, axis=1)
    color_vecs /= np.maximum(np.linalg.norm(color_vecs, axis=1, keepdims=True), 1e-8)
    return np.concatenate([hog_vecs, np.float32(2.0) * color_vecs], axis=1).astype(
        np.float32
    )

def _window_feature_matrix(
    image: np.ndarray, boxes: list[tuple[int, int, int, int]]
) -> np.ndarray:
    n = len(boxes)
    if n == 0:
        return np.empty((0, 1430), dtype=np.float32)
    if n < 64:
        return _extract_loc_chunk(image, boxes)
    chunk = (n + _CPU_WORKERS - 1) // _CPU_WORKERS
    slices = [
        boxes[i * chunk : min(n, (i + 1) * chunk)]
        for i in range(_CPU_WORKERS)
        if i * chunk < n
    ]
    parts = list(_LOC_EXECUTOR.map(lambda b: _extract_loc_chunk(image, b), slices))
    return np.concatenate(parts, axis=0)

def _generate_localization_windows(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    colored = ((hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 35)).astype(np.uint8)
    edges = (cv2.Canny(image, 60, 150) > 0).astype(np.uint8)
    ci = cv2.integral(colored)
    ei = cv2.integral(edges)
    proposals: list[tuple[int, int, int, int]] = []

    def sums(integral: np.ndarray, b: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = b.T
        return integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]

    for fraction in LOC_CONFIG["scales"]:
        for ratio in LOC_CONFIG["ratios"]:
            bw = round(np.sqrt(width * height * fraction * ratio))
            bh = round(np.sqrt(width * height * fraction / ratio))
            if min(bw, bh) < LOC_CONFIG["min_side"] or bw > width or bh > height:
                continue
            xs = np.unique(np.r_[np.arange(0, width - bw + 1, max(3, bw // 3)), width - bw])
            ys = np.unique(np.r_[np.arange(0, height - bh + 1, max(3, bh // 3)), height - bh])
            xx, yy = np.meshgrid(xs, ys)
            b = np.c_[
                xx.ravel(), yy.ravel(), xx.ravel() + bw, yy.ravel() + bh
            ].astype(int)
            color = sums(ci, b) / (bw * bh)
            edge = sums(ei, b) / (bw * bh)
            cheap = np.sqrt(color) * np.minimum(edge / 0.10, 1.0)
            cap = LOC_CONFIG["per_shape"]
            if len(b) > cap:
                ranked = np.argsort(-cheap, kind="stable")[: max(1, cap - 15)]
                uniform = np.linspace(0, len(b) - 1, 15, dtype=int)
                b = b[np.unique(np.r_[ranked, uniform])]
            proposals.extend(map(tuple, b))

    red = (
        ((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 168))
        & (hsv[:, :, 1] > 65)
        & (hsv[:, :, 2] > 45)
    ).astype(np.uint8) * 255
    for mask in [red, colored * 255]:
        for kernel_size in (3, 7, 13):
            m = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, np.ones((kernel_size, kernel_size), np.uint8)
            )
            contours, _ = cv2.findContours(
                m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:45]
            for contour in contours:
                x, y, bw, bh = cv2.boundingRect(contour)
                if bw * bh < 35 or min(bw, bh) < 4:
                    continue
                for padding in (0.0, 0.15, 0.35):
                    proposals.append(
                        _clip_box(
                            (
                                x - padding * bw,
                                y - padding * bh,
                                x + bw * (1 + padding),
                                y + bh * (1 + padding),
                            ),
                            width,
                            height,
                        )
                    )
                proposals.append(_clip_box((x, y, x + bw, y + 2 * bh), width, height))
                proposals.append(_clip_box((x, y - bh, x + bw, y + bh), width, height))

    proposals.append((0, 0, width, height))
    proposals = list(dict.fromkeys(proposals))
    return proposals[: LOC_CONFIG["max_candidates"]]

def _normalize_hog_cfg(raw_cfg: dict[str, Any], default_cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(default_cfg)
    if isinstance(raw_cfg, dict):
        for k, v in raw_cfg.items():
            if k in ("pixels_per_cell", "cells_per_block") and isinstance(v, (list, tuple)):
                cfg[k] = tuple(int(x) for x in v)
            else:
                cfg[k] = v
    return cfg

def extract_spatial_hsv(
    image_bgr: np.ndarray,
    image_size: tuple[int, int] = HOG_DEFAULT_IMAGE_SIZE,
    hsv_bins: tuple[int, int, int] = HSV_DEFAULT_BINS,
    hsv_grids: tuple[int, ...] = HSV_DEFAULT_GRIDS,
    hsv: np.ndarray | None = None,
) -> np.ndarray:
    """Trích histogram HSV riêng từng kênh trên các vùng không gian."""
    if hsv is None:
        resized = cv2.resize(image_bgr, image_size, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    height, width = hsv.shape[:2]
    parts = []
    for grid in hsv_grids:
        for row in range(grid):
            for col in range(grid):
                region = np.ascontiguousarray(
                    hsv[
                        row * height // grid : (row + 1) * height // grid,
                        col * width // grid : (col + 1) * width // grid,
                    ]
                )
                for channel, bins, upper in zip(range(3), hsv_bins, (180, 256, 256)):
                    histogram = cv2.calcHist(
                        [region], [channel], None, [bins], [0, upper]
                    ).ravel()
                    histogram /= max(float(histogram.sum()), 1.0)
                    parts.append(histogram)
    return np.concatenate(parts).astype(np.float32)

def extract_enhanced_hsv(
    hsv: np.ndarray,
    hsv_bins: tuple[int, int, int] = HSV_DEFAULT_BINS,
    hsv_grids: tuple[int, ...] = HSV_DEFAULT_GRIDS,
    joint_bins: tuple[int, int] = HSV_DEFAULT_JOINT_BINS,
    hue_min_s: int = HSV_DEFAULT_HUE_MIN_S,
    hue_min_v: int = HSV_DEFAULT_HUE_MIN_V,
) -> np.ndarray:
    """Trích histogram HSV mở rộng (mask Hue + 2D H-S, S-V + căn bậc hai)."""
    height, width = hsv.shape[:2]
    parts = []
    for grid in hsv_grids:
        for row in range(grid):
            for col in range(grid):
                region = np.ascontiguousarray(
                    hsv[
                        row * height // grid : (row + 1) * height // grid,
                        col * width // grid : (col + 1) * width // grid,
                    ]
                )
                hue_mask = (
                    (region[:, :, 1] >= hue_min_s) & (region[:, :, 2] >= hue_min_v)
                ).astype(np.uint8) * 255
                histograms = []
                for channel, bins, upper in zip(range(3), hsv_bins, (180, 256, 256)):
                    mask = hue_mask if channel == 0 else None
                    histograms.append(
                        cv2.calcHist([region], [channel], mask, [bins], [0, upper]).ravel()
                    )
                histograms.append(
                    cv2.calcHist(
                        [region], [0, 1], None, list(joint_bins), [0, 180, 0, 256]
                    ).ravel()
                )
                histograms.append(
                    cv2.calcHist(
                        [region], [1, 2], None, list(joint_bins), [0, 256, 0, 256]
                    ).ravel()
                )
                for histogram in histograms:
                    histogram /= max(float(histogram.sum()), 1.0)
                    parts.append(np.sqrt(histogram) / grid)
    return np.concatenate(parts).astype(np.float32)

def extract_hog_hsv_features(
    image_bgr: np.ndarray,
    feature_config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Trích vector đặc trưng 11988 chiều (hog_fine, hsv_baseline, hog_coarse, hsv_enhanced)."""
    cfg = feature_config if isinstance(feature_config, dict) else {}
    raw_size = cfg.get("image_size", HOG_DEFAULT_IMAGE_SIZE)
    image_size = (int(raw_size[0]), int(raw_size[1]))
    hog_cfg = _normalize_hog_cfg(cfg.get("hog_config"), HOG_DEFAULT_CONFIG)
    hog_coarse_cfg = _normalize_hog_cfg(
        cfg.get("hog_coarse_config"), HOG_DEFAULT_COARSE_CONFIG
    )
    hsv_bins = tuple(int(x) for x in cfg.get("hsv_bins", HSV_DEFAULT_BINS))
    hsv_grids = tuple(int(x) for x in cfg.get("hsv_grids", HSV_DEFAULT_GRIDS))
    joint_bins = tuple(int(x) for x in cfg.get("joint_bins", HSV_DEFAULT_JOINT_BINS))
    hue_min_s = int(cfg.get("hue_min_s", HSV_DEFAULT_HUE_MIN_S))
    hue_min_v = int(cfg.get("hue_min_v", HSV_DEFAULT_HUE_MIN_V))

    resized = cv2.resize(image_bgr, image_size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    return np.concatenate(
        [
            hog(gray, **hog_cfg, feature_vector=True, visualize=False),
            extract_spatial_hsv(image_bgr, image_size, hsv_bins, hsv_grids, hsv=hsv),
            hog(gray, **hog_coarse_cfg, feature_vector=True, visualize=False),
            extract_enhanced_hsv(
                hsv, hsv_bins, hsv_grids, joint_bins, hue_min_s, hue_min_v
            ),
        ]
    ).astype(np.float32)


def _complete_color_boundary(
    image: np.ndarray, box: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1
    rx1, ry1, rx2, ry2 = _clip_box(
        (x1 - 0.65 * bw, y1 - 0.65 * bh, x2 + 0.65 * bw, y2 + 0.65 * bh),
        width,
        height,
    )
    roi = image[ry1:ry2, rx1:rx2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 40)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, components, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    best: tuple[int, tuple[int, int, int, int]] | None = None
    for label in range(1, count):
        cx, cy, cw, ch, area = stats[label]
        if area < 0.10 * bw * bh:
            continue
        core = components[y1 - ry1 : y2 - ry1, x1 - rx1 : x2 - rx1]
        overlap = int((core == label).sum())
        if overlap < 0.15 * bw * bh:
            continue
        touches = sum(
            [
                cx == 0 and rx1 > 0,
                cy == 0 and ry1 > 0,
                cx + cw >= roi.shape[1] and rx2 < width,
                cy + ch >= roi.shape[0] and ry2 < height,
            ]
        )
        if touches >= 2:
            continue
        candidate = _clip_box(
            (
                min(x1, rx1 + cx - 0.04 * cw),
                min(y1, ry1 + cy - 0.04 * ch),
                max(x2, rx1 + cx + 1.04 * cw),
                max(y2, ry1 + cy + 1.04 * ch),
            ),
            width,
            height,
        )
        ratio = (candidate[2] - candidate[0]) * (candidate[3] - candidate[1]) / (bw * bh)
        if 1.02 < ratio <= 2.5 and (best is None or overlap > best[0]):
            best = (overlap, candidate)
    return best[1] if best is not None else box


def complete_boundary(image,box):
    """Recover connected flag-colored material without joining all foliage/poles.

    Hue bins cover the entire hue circle. No country or image location is used.
    The caller must verify the expanded crop with the learned models.
    """
    h,w=image.shape[:2];x1,y1,x2,y2=box;bw=x2-x1;bh=y2-y1
    rx1,ry1,rx2,ry2=_clip_box((x1-.65*bw,y1-.65*bh,x2+.65*bw,y2+.65*bh),w,h)
    roi=image[ry1:ry2,rx1:rx2];hsv=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
    saturated=(hsv[:,:,1]>=55)&(hsv[:,:,2]>=40)
    best=None
    for center in range(0,180,22):
        distance=np.abs(hsv[:,:,0].astype(float)-center)
        original=(saturated&(np.minimum(distance,180-distance)<18)).astype(np.uint8)
        for size in (5,7):
            mask=cv2.morphologyEx(original,cv2.MORPH_OPEN,np.ones((size,size),np.uint8))
            mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
            count,components,stats,_=cv2.connectedComponentsWithStats(mask,8)
            core=components[y1-ry1:y2-ry1,x1-rx1:x2-rx1]
            for label in range(1,count):
                cx,cy,cw,ch,area=stats[label]
                overlap=int((core==label).sum())
                if area<.1*bw*bh or overlap<.15*bw*bh:continue
                touches=sum((cx==0 and rx1>0,cy==0 and ry1>0,
                    cx+cw>=roi.shape[1] and rx2<w,cy+ch>=roi.shape[0] and ry2<h))
                if touches>=2:continue
                candidate=_clip_box((min(x1,rx1+cx-.04*cw),min(y1,ry1+cy-.04*ch),
                    max(x2,rx1+cx+1.04*cw),max(y2,ry1+cy+1.04*ch)),w,h)
                ratio=(candidate[2]-candidate[0])*(candidate[3]-candidate[1])/(bw*bh)
                if 1.02<ratio<=2.5 and (best is None or overlap>best[0]):best=(overlap,candidate)
    return best[1] if best else _complete_color_boundary(image,box)
