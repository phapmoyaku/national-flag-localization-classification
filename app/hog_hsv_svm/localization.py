"""Propose complete flags when a fabric color has disconnected visible regions.

All proposals are still accepted and ranked by the trained binary SVM and box
models. This module never reads country labels or regression annotations.
"""
from itertools import combinations

import cv2
import numpy as np

from . import features as rt


def paired_color_proposals(image):
    small,scale=rt._resize_for_localization(image)
    hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
    height,width=small.shape[:2];boxes=[]
    for center in range(0,180,22):
        delta=np.abs(hsv[:,:,0].astype(float)-center)
        mask=((np.minimum(delta,180-delta)<18)&(hsv[:,:,1]>60)&(hsv[:,:,2]>40)).astype(np.uint8)
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        regions=[]
        for contour in sorted(contours,key=cv2.contourArea,reverse=True)[:4]:
            x,y,w,h=cv2.boundingRect(contour)
            if min(w,h)>=8 and cv2.contourArea(contour)>=.003*height*width:
                regions.append((x,y,x+w,y+h))
        for a,b in combinations(regions,2):
            aw,ah=a[2]-a[0],a[3]-a[1];bw,bh=b[2]-b[0],b[3]-b[1]
            overlap_x=max(0,min(a[2],b[2])-max(a[0],b[0]))
            overlap_y=max(0,min(a[3],b[3])-max(a[1],b[1]))
            gap_x=max(0,max(a[0],b[0])-min(a[2],b[2]))
            gap_y=max(0,max(a[1],b[1])-min(a[3],b[3]))
            horizontal_bands=(min(aw,bw)>=.5*max(aw,bw) and overlap_x>=.5*min(aw,bw) and gap_y<=max(aw,bw))
            vertical_bands=(min(ah,bh)>=.5*max(ah,bh) and overlap_y>=.5*min(ah,bh) and gap_x<=max(ah,bh))
            if not (horizontal_bands or vertical_bands):continue
            x,y=min(a[0],b[0]),min(a[1],b[1])
            z,t=max(a[2],b[2]),max(a[3],b[3]);w,h=z-x,t-y
            if .3<w/h<5:
                # A small border retains folds and edges lost by color masks.
                box=np.array([x-.05*w,y-.05*h,z+.05*w,t+.05*h])*np.array([*scale,*scale])
                boxes.append(rt._clip_box(box,image.shape[1],image.shape[0]))
    return list(dict.fromkeys(boxes))


def propose(image,coarse,budget=96):
    return list(dict.fromkeys(rt.propose(image,coarse,budget)+paired_color_proposals(image)))


class FlagLocalizer(rt.BaseFlagLocalizer):
    def _detect(self,image,return_candidates=False):
        b=self.bundle
        boxes=propose(image,b['coarse'],b.get('proposal_budget',96))
        features=rt.candidate_features(image,boxes,b['feature_config'])
        embedded=b['embedding'].transform(features)
        margin=b['verifier'].decision_function(embedded)
        quality=np.clip(b['box_quality'].predict(embedded),0,1)
        eligible=np.flatnonzero(margin>=b.get('min_margin',0.))
        weight=b.get('coarse_weight',0.)
        low=rt.candidate_coarse_scores(image,boxes,b['coarse']) if weight else np.zeros(len(boxes))
        ranking=rt.ranking_scores(margin,quality,low,weight,b.get('rank','foreground'))
        best=int(eligible[np.argmax(ranking[eligible])]) if len(eligible) else int(np.argmax(margin))
        box=boxes[best];final_margin=float(margin[best]);final_quality=float(quality[best]);final_score=float(ranking[best]);completed=False
        if len(eligible) and b.get('complete_boundary',False):
            expanded=rt.expanded_boundary(image,box)
            if expanded!=box:
                f=rt.candidate_features(image,[expanded],b['feature_config']);e=b['embedding'].transform(f)
                em=float(b['verifier'].decision_function(e)[0]);eq=float(np.clip(b['box_quality'].predict(e)[0],0,1))
                if em>=b.get('min_margin',0.) and eq>=final_quality-b.get('completion_tolerance',.4):
                    ec=float(rt.candidate_coarse_scores(image,[expanded],b['coarse'])[0]) if weight else 0.
                    final_score=float(rt.ranking_scores(np.array([em]),np.array([eq]),np.array([ec]),weight,b.get('rank','foreground'))[0])
                    box=expanded;final_margin=em;final_quality=eq;completed=True
        tightened = None
        if len(eligible) and b.get('compact_boundary_enabled', False):
            tightened = refine_compact_boundary(image, box, b, final_quality)
            if tightened is not None:
                box = tightened['bbox']; final_margin = tightened['margin']
                final_quality = tightened['quality']; final_score = tightened['score']
        result=dict(bbox=list(box),localization_score=final_score,box_quality=final_quality,
            detected=bool(len(eligible)),foreground_margin=final_margin,boundary_completed=completed)
        if not len(eligible):result['rejection_reason']='SVM cờ/nền chưa chấp nhận vùng ứng viên nào; không ép phân loại nền thành quốc gia.'
        result['boundary_tightened'] = tightened is not None
        if tightened is not None:result['tightening_evidence'] = tightened['evidence']
        if return_candidates:result.update(candidate_boxes=[list(x) for x in boxes],candidate_margins=margin.tolist(),candidate_quality=quality.tolist())
        return result


"""Conservative, country-independent removal of uniform background around a flag."""
import cv2
import numpy as np
from hog_hsv_svm import features as rt


def compact_boundary_candidates(image, box):
    """Keep a substantial fabric component only when discarded borders agree in hue."""
    small, scale = rt._resize_for_localization(image)
    x1, y1, x2, y2 = rt._clip_box(
        np.array(box) / np.array([*scale, *scale]), small.shape[1], small.shape[0])
    roi = small[y1:y2, x1:x2]
    height, width = roi.shape[:2]
    if min(height, width) < 24:
        return []
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].astype(np.float32)
    valid = (hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 40)
    candidates = {}
    for center in range(0, 180, 22):
        distance = np.abs(hue - center)
        mask = (valid & (np.minimum(distance, 180-distance) < 18)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:2]:
            left, top, bw, bh = cv2.boundingRect(contour)
            if cv2.contourArea(contour) < .20 * width * height:
                continue
            padding = max(1, round(.005 * max(bw, bh)))
            a, b = max(0, left-padding), max(0, top-padding)
            c, d = min(width, left+bw+padding), min(height, top+bh+padding)
            area_fraction = (c-a)*(d-b)/(width*height)
            # Preserve already compact crops; only remove substantial background.
            if not .55 <= area_fraction <= .80:
                continue
            outside = np.ones((height, width), bool)
            outside[b:d, a:c] = False
            outside_valid = outside & valid
            if outside_valid.sum() < .15 * outside.sum():
                continue
            counts = np.bincount((hue[outside_valid] // 10).astype(int), minlength=18)
            background_bin = max(range(18), key=lambda i: sum(counts[(i+j) % 18] for j in (-1, 0, 1)))
            delta = np.abs(hue - (10*background_bin+5))
            background = valid & (np.minimum(delta, 180-delta) < 20)
            agreement = float(background[outside_valid].mean())
            if agreement < .90:
                continue
            # Two discarded borders must support the same background color.
            edges = [(a > 2, background[:, :2]), (b > 2, background[:2, :]),
                     (width-c > 2, background[:, -2:]), (height-d > 2, background[-2:, :])]
            supported_edges = sum(trimmed and float(edge.mean()) >= .35 for trimmed, edge in edges)
            if supported_edges < 2:
                continue
            candidate = rt._clip_box(
                np.array([x1+a, y1+b, x1+c, y1+d])*np.array([*scale, *scale]),
                image.shape[1], image.shape[0])
            candidates[candidate] = dict(background_agreement=agreement, retained_area=area_fraction)
    return [(candidate, evidence) for candidate, evidence in candidates.items()]


def refine_compact_boundary(image, box, bundle, previous_quality):
    candidates = compact_boundary_candidates(image, box)
    if not candidates:
        return None
    boxes = [candidate for candidate, _ in candidates]
    features = rt.candidate_features(image, boxes, bundle['feature_config'])
    embedded = bundle['embedding'].transform(features)
    margin = bundle['verifier'].decision_function(embedded)
    quality = np.clip(bundle['box_quality'].predict(embedded), 0, 1)
    accepted = np.flatnonzero((margin >= bundle.get('min_margin', 0.)) &
                              (quality >= previous_quality-.08))
    if not len(accepted):
        return None
    best = max(accepted, key=lambda i: (quality[i], margin[i]))
    chosen = boxes[best]
    weight = bundle.get('coarse_weight', 0.)
    coarse = float(rt.candidate_coarse_scores(image, [chosen], bundle['coarse'])[0]) if weight else 0.
    score = float(rt.ranking_scores(margin[best:best+1], quality[best:best+1],
                  np.array([coarse]), weight, bundle.get('rank', 'foreground'))[0])
    return dict(bbox=chosen, margin=float(margin[best]), quality=float(quality[best]),
                score=score, evidence=candidates[best][1])
