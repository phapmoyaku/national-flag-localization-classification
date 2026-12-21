"""Ứng dụng Gradio demo phân loại và định vị quốc kỳ theo mô hình được chọn:
1. ResNet-18 (FlagLocalizer - Deep Learning).
2. HOG + HSV + SVM: `hog_hsv_svm/flag_recognition.ipynb`.

Hỗ trợ tự động tìm file trọng số trong `app/models/`, `app/`, `checkpoints/`
và thư mục cha lân cận. Chỉ chạy mô hình đang được chọn (không chạy cùng lúc):
    python app/app.py
"""

from __future__ import annotations

import html
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    print(f"[App] Python đang chạy: {sys.executable}", flush=True)
    print(
        "[App] Đang tải thư viện (gradio, torch, torchvision, opencv, scikit-image, scikit-learn)...",
        flush=True,
    )

try:
    import cv2
    import gradio as gr
    import joblib
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    from skimage.feature import hog
    from skimage.feature._hoghistogram import hog_histograms
    from torch import nn
    from torchvision import transforms as T
    from torchvision.models import ResNet18_Weights, resnet18
except ModuleNotFoundError as exc:
    print(
        f"[Lỗi] Thiếu thư viện cần thiết: {exc}\n"
        f"Hãy cài đặt các thư viện trong requirements.txt cho Python này:\n"
        f'    "{sys.executable}" -m pip install -r requirements.txt',
        file=sys.stderr,
        flush=True,
    )
    sys.exit(1)

APP_DIR = Path(__file__).resolve().parent

import types

def _init_embedded_hog_runtime():
    """Đăng ký runtime HOG+HSV+SVM nội bộ (không cần thư mục hog_hsv_svm/ rời)."""
    pkg = types.ModuleType('hog_hsv_svm')
    pkg.__path__ = []
    pkg.__package__ = 'hog_hsv_svm'
    sys.modules['hog_hsv_svm'] = pkg
    _sources = {"features": "\"\"\"Shared HOG/HSV feature extraction and candidate inference.\"\"\"\nfrom __future__ import annotations\nfrom typing import Any\nimport os\nfrom concurrent.futures import ThreadPoolExecutor\nimport cv2\nimport numpy as np\nfrom skimage.feature import hog\nfrom skimage.feature._hoghistogram import hog_histograms\nfrom threadpoolctl import threadpool_limits\n_CPU_WORKERS = min(os.cpu_count() or 4, 4)\n_LOC_EXECUTOR = ThreadPoolExecutor(max_workers=_CPU_WORKERS)\n\n\nHOG_DEFAULT_IMAGE_SIZE = (128, 96)\nHSV_DEFAULT_BINS = (18, 16, 16)\nHSV_DEFAULT_GRIDS = (1, 2, 4)\nHSV_DEFAULT_JOINT_BINS = (8, 8)\nHSV_DEFAULT_HUE_MIN_S = 30\nHSV_DEFAULT_HUE_MIN_V = 32\n\ndef coarse_scores(coarse, features):\n    margin = coarse['foreground'].decision_function(features) / coarse['margin_scale']\n    flag = 1 / (1 + np.exp(-np.clip(margin, -20, 20)))\n    coarse['quality'].n_jobs = 2 if len(features) > 128 else 1\n    return .25 * flag + .75 * np.clip(coarse['quality'].predict(features), 0, 1)\n\n\ndef propose(image, coarse, budget=96):\n    \"\"\"Diverse learned windows plus color components, without a country-specific mask.\"\"\"\n    small, scale = _resize_for_localization(image)\n    boxes = _generate_localization_windows(small)\n    scores = coarse_scores(coarse, _window_feature_matrix(small, boxes))\n    chosen = []\n    for i in np.argsort(-scores, kind='stable'):\n        if not chosen or _bbox_iou_many(boxes[i], chosen).max() < .65:\n            chosen.append(boxes[i])\n        if len(chosen) >= budget:\n            break\n    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)\n    masks = [((hsv[:,:,1]>55)&(hsv[:,:,2]>40)).astype(np.uint8)]\n    for center in range(0,180,22):\n        distance = np.abs(hsv[:,:,0].astype(float)-center)\n        masks.append(((np.minimum(distance,180-distance)<18)&(hsv[:,:,1]>60)&(hsv[:,:,2]>40)).astype(np.uint8))\n    h,w = small.shape[:2]\n    for mask in masks:\n        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))\n        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)\n        for contour in sorted(contours,key=cv2.contourArea,reverse=True)[:2]:\n            x,y,bw,bh=cv2.boundingRect(contour)\n            if min(bw,bh)<8 or bw*bh<.001*h*w or not .25<bw/bh<5:\n                continue\n            for pad in (0.,.12,.3):\n                chosen.append(_clip_box((x-pad*bw,y-pad*bh,x+(1+pad)*bw,y+(1+pad)*bh),w,h))\n    chosen.append((0,0,w,h))\n    original=list(dict.fromkeys(_clip_box(np.array(b)*np.array([*scale,*scale]),image.shape[1],image.shape[0]) for b in chosen))\n    return original\n\n\ndef candidate_features(image, boxes, config):\n    config=config or {}\n    if len(boxes)==0:return np.empty((0,11988),np.float32)\n    supported=(tuple(config.get('image_size',(128,96)))==(128,96)\n        and _normalize_hog_cfg(config.get('hog_config'),HOG_DEFAULT_CONFIG)==HOG_DEFAULT_CONFIG\n        and _normalize_hog_cfg(config.get('hog_coarse_config'),HOG_DEFAULT_COARSE_CONFIG)==HOG_DEFAULT_COARSE_CONFIG\n        and tuple(config.get('hsv_bins',(18,16,16)))==(18,16,16)\n        and tuple(config.get('hsv_grids',(1,2,4)))==(1,2,4)\n        and tuple(config.get('joint_bins',(8,8)))==(8,8)\n        and config.get('hue_min_s',30)==30 and config.get('hue_min_v',32)==32)\n    if len(boxes)<8 or not supported:\n        return np.stack([extract_hog_hsv_features(image[y1:y2,x1:x2],config) for x1,y1,x2,y2 in boxes])\n    return _batch_candidate_features(image,boxes)\n\n\ndef _batch_candidate_features(image,boxes):\n    \"\"\"Vectorize the same HOG/HSV formula; preserve the scalar feature layout.\"\"\"\n    n=len(boxes)\n    bgr=np.stack([cv2.resize(image[y1:y2,x1:x2],(128,96),interpolation=cv2.INTER_AREA)\n                  for x1,y1,x2,y2 in boxes])\n    gray=cv2.cvtColor(bgr.reshape(n*96,128,3),cv2.COLOR_BGR2GRAY).reshape(n,96,128).astype(np.float64)\n    np.sqrt(gray,out=gray)\n    grow=np.zeros_like(gray);gcol=np.zeros_like(gray)\n    grow[:,1:-1,:]=gray[:,2:,:]-gray[:,:-2,:]\n    gcol[:,:,1:-1]=gray[:,:,2:]-gray[:,:,:-2]\n    def batch_hog(cell):\n        rows,cols=96//cell,128//cell\n        histogram=np.zeros((n*rows,cols,9),np.float64)\n        hog_histograms(gcol.reshape(n*96,128),grow.reshape(n*96,128),cell,cell,\n                       128,n*96,cols,n*rows,9,histogram)\n        cells=histogram.reshape(n,rows,cols,9)\n        blocks=np.concatenate([cells[:,:-1,:-1],cells[:,:-1,1:],cells[:,1:,:-1],cells[:,1:,1:]],axis=3)\n        norm=np.sqrt(np.sum(blocks*blocks,axis=3,keepdims=True)+1e-10)\n        values=np.minimum(blocks/norm,.2)\n        values/=np.sqrt(np.sum(values*values,axis=3,keepdims=True)+1e-10)\n        return values.reshape(n,-1).astype(np.float32)\n    fine=batch_hog(8);coarse=batch_hog(16)\n    hsv=cv2.cvtColor(bgr.reshape(n*96,128,3),cv2.COLOR_BGR2HSV).reshape(n,96,128,3)\n    hue=(hsv[:,:,:,0]//10).astype(np.int32)\n    saturation=(hsv[:,:,:,1]>>4).astype(np.int32);value=(hsv[:,:,:,2]>>4).astype(np.int32)\n    joint_hs=(hsv[:,:,:,0].astype(np.int32)*8//180)*8+(hsv[:,:,:,1]>>5)\n    joint_sv=(hsv[:,:,:,1].astype(np.int32)>>5)*8+(hsv[:,:,:,2]>>5)\n    valid=(hsv[:,:,:,1]>=30)&(hsv[:,:,:,2]>=32)\n    base=[];enhanced=[]\n    def counts(a,bins,r0,r1,c0,c1,mask=None):\n        indices=a[:,r0:r1,c0:c1].reshape(n,-1)+np.arange(n,dtype=np.int32)[:,None]*bins\n        weights=mask[:,r0:r1,c0:c1].reshape(-1) if mask is not None else None\n        return np.bincount(indices.ravel(),weights=weights,minlength=n*bins).reshape(n,bins).astype(np.float32)\n    def normalize(a):return a/np.maximum(a.sum(axis=1,keepdims=True),1.)\n    for grid in (1,2,4):\n        for row in range(grid):\n            for col in range(grid):\n                r0,r1=row*96//grid,(row+1)*96//grid;c0,c1=col*128//grid,(col+1)*128//grid\n                h=counts(hue,18,r0,r1,c0,c1);s=counts(saturation,16,r0,r1,c0,c1);v=counts(value,16,r0,r1,c0,c1)\n                base.extend([normalize(h),normalize(s),normalize(v)])\n                mh=counts(hue,18,r0,r1,c0,c1,valid)\n                hs=counts(joint_hs,64,r0,r1,c0,c1);sv=counts(joint_sv,64,r0,r1,c0,c1)\n                enhanced.extend([np.sqrt(normalize(a))/grid for a in (mh,s,v,hs,sv)])\n    return np.concatenate([fine,np.concatenate(base,axis=1),coarse,np.concatenate(enhanced,axis=1)],axis=1)\n\n\ndef candidate_coarse_scores(image,boxes,coarse):\n    small,scale=_resize_for_localization(image)\n    mapped=[_clip_box(np.array(b)/np.array([*scale,*scale]),small.shape[1],small.shape[0]) for b in boxes]\n    return coarse_scores(coarse,_window_feature_matrix(small,mapped))\n\n\ndef ranking_scores(margin,quality,coarse,weight,kind):\n    primary=1/(1+np.exp(-np.clip(margin,-30,30))) if kind=='foreground' else quality\n    return (1-weight)*primary+weight*coarse\n\n\ndef expanded_boundary(image,box):\n    small,scale=_resize_for_localization(image)\n    mapped=_clip_box(np.array(box)/np.array([*scale,*scale]),small.shape[1],small.shape[0])\n    expanded=complete_boundary(small,mapped)\n    return _clip_box(np.array(expanded)*np.array([*scale,*scale]),image.shape[1],image.shape[0])\n\n\nclass BaseFlagLocalizer:\n    def __init__(self, bundle):\n        self.bundle=bundle\n        self.training_summary=bundle.get('training_summary',{})\n\n    def score_features(self, features):\n        return self.bundle['verifier'].decision_function(features)\n\n    def detect(self, image, return_candidates=False):\n        with threadpool_limits(limits=4):\n            return self._detect(image,return_candidates)\n\n    def _detect(self, image, return_candidates=False):\n        b=self.bundle\n        boxes=propose(image,b['coarse'],b.get('proposal_budget',96))\n        features=candidate_features(image,boxes,b['feature_config'])\n        embedded=b['embedding'].transform(features)\n        margin=b['verifier'].decision_function(embedded)\n        quality=np.clip(b['box_quality'].predict(embedded),0,1) if b.get('box_quality') is not None else 1/(1+np.exp(-margin))\n        eligible=np.flatnonzero(margin>=b.get('min_margin',0.))\n        # IoU quality ranks only proposals accepted by the flag/background SVM.\n        weight=b.get('coarse_weight',0.)\n        low=candidate_coarse_scores(image,boxes,b['coarse']) if weight else np.zeros(len(boxes))\n        ranking=ranking_scores(margin,quality,low,weight,b.get('rank','quality'))\n        best=int(eligible[np.argmax(ranking[eligible])]) if len(eligible) else int(np.argmax(margin))\n        box=boxes[best];final_margin=float(margin[best]);final_quality=float(quality[best]);final_score=float(ranking[best]);completed=False\n        if len(eligible) and b.get('complete_boundary',False):\n            expanded=expanded_boundary(image,box)\n            if expanded!=box:\n                f=candidate_features(image,[expanded],b['feature_config']);e=b['embedding'].transform(f)\n                em=float(b['verifier'].decision_function(e)[0]);eq=float(np.clip(b['box_quality'].predict(e)[0],0,1))\n                if em>=b.get('min_margin',0.) and eq>=final_quality-b.get('completion_tolerance',.4):\n                    ec=float(candidate_coarse_scores(image,[expanded],b['coarse'])[0]) if weight else 0.\n                    final_score=float(ranking_scores(np.array([em]),np.array([eq]),np.array([ec]),weight,b.get('rank','quality'))[0])\n                    box=expanded;final_margin=em;final_quality=eq;completed=True\n        result=dict(bbox=list(box),localization_score=final_score,box_quality=final_quality,\n                    detected=bool(len(eligible)),foreground_margin=final_margin,boundary_completed=completed)\n        if not len(eligible):\n            result['rejection_reason']='SVM cờ/nền chưa chấp nhận vùng ứng viên nào; không ép phân loại nền thành quốc gia.'\n        if return_candidates:\n            result.update(candidate_boxes=[list(x) for x in boxes],candidate_margins=margin.tolist(),candidate_quality=quality.tolist())\n        return result\n\nHOG_DEFAULT_CONFIG: dict[str, Any] = {\n    \"orientations\": 9,\n    \"pixels_per_cell\": (8, 8),\n    \"cells_per_block\": (2, 2),\n    \"block_norm\": \"L2-Hys\",\n    \"transform_sqrt\": True,\n}\n\nHOG_DEFAULT_COARSE_CONFIG: dict[str, Any] = {\n    **HOG_DEFAULT_CONFIG,\n    \"pixels_per_cell\": (16, 16),\n}\n\nLOC_CONFIG: dict[str, Any] = {\n    \"version\": \"flag_localizer_v1\",\n    \"seed\": 42,\n    \"max_side\": 480,\n    \"min_side\": 12,\n    \"max_candidates\": 6500,\n    \"per_shape\": 95,\n    \"scales\": (0.0015, 0.003, 0.006, 0.012, 0.025, 0.05, 0.10, 0.20, 0.40, 0.70),\n    \"ratios\": (0.5, 0.75, 1.0, 1.5, 2.0, 3.0),\n    \"min_score\": 0.40,\n    \"n_trees\": 80,\n    \"hard_negative_images\": 100,\n}\n\ndef _bbox_iou_many(box: list[float] | tuple[float, ...], boxes: Any) -> np.ndarray:\n    arr = np.asarray(boxes, np.float32).reshape(-1, 4)\n    if len(arr) == 0:\n        return np.zeros(0, np.float32)\n    b = np.asarray(box, np.float32)\n    wh = np.maximum(0, np.minimum(b[2:], arr[:, 2:]) - np.maximum(b[:2], arr[:, :2]))\n    inter = wh[:, 0] * wh[:, 1]\n    area = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))\n    other = np.maximum(0, arr[:, 2] - arr[:, 0]) * np.maximum(0, arr[:, 3] - arr[:, 1])\n    return inter / np.maximum(area + other - inter, 1e-8)\n\ndef _clip_box(\n    box: list[float] | tuple[float, ...] | np.ndarray,\n    width: int,\n    height: int,\n) -> tuple[int, int, int, int]:\n    x1, y1, x2, y2 = np.rint(box).astype(int)\n    x1 = int(np.clip(x1, 0, width - 1))\n    y1 = int(np.clip(y1, 0, height - 1))\n    x2 = int(np.clip(x2, x1 + 1, width))\n    y2 = int(np.clip(y2, y1 + 1, height))\n    return (x1, y1, x2, y2)\n\ndef _resize_for_localization(image: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:\n    h, w = image.shape[:2]\n    s = min(1.0, LOC_CONFIG[\"max_side\"] / max(h, w))\n    if s < 1.0:\n        image = cv2.resize(\n            image,\n            (max(1, round(w * s)), max(1, round(h * s))),\n            interpolation=cv2.INTER_AREA,\n        )\n    return image, (w / image.shape[1], h / image.shape[0])\n\ndef _localization_features(crop: np.ndarray) -> np.ndarray:\n    a = cv2.resize(crop, (64, 48), interpolation=cv2.INTER_AREA)\n    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)\n    h = hog(\n        g,\n        orientations=9,\n        pixels_per_cell=(8, 8),\n        cells_per_block=(2, 2),\n        block_norm=\"L2-Hys\",\n        transform_sqrt=True,\n        feature_vector=True,\n    ).astype(np.float32)\n    h /= max(float(np.linalg.norm(h)), 1e-8)\n\n    hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)\n    parts = []\n    for grid in (1, 2):\n        for row in range(grid):\n            for col in range(grid):\n                region = np.ascontiguousarray(\n                    hsv[\n                        row * 48 // grid : (row + 1) * 48 // grid,\n                        col * 64 // grid : (col + 1) * 64 // grid,\n                    ]\n                )\n                for c, bins, upper in [(0, 18, 180), (1, 8, 256), (2, 8, 256)]:\n                    v = cv2.calcHist([region], [c], None, [bins], [0, upper]).ravel()\n                    v = np.sqrt(v / max(float(v.sum()), 1.0))\n                    parts.append(v / grid)\n    color = np.concatenate(parts)\n    color /= max(float(np.linalg.norm(color)), 1e-8)\n    return np.concatenate([h, 2 * color]).astype(np.float32)\n\ndef _extract_loc_chunk(\n    image: np.ndarray, boxes: list[tuple[int, int, int, int]]\n) -> np.ndarray:\n    \"\"\"Trích đặc trưng định vị HOG (64x48) + HSV grid (1,2) theo batch cho một nhóm cửa sổ.\n\n    Giữ đúng công thức toán học như `localization_features` trong notebook\n    (sai khác < 1e-7), đồng thời vector hóa toàn bộ phép tính theo lô.\n    \"\"\"\n    n = len(boxes)\n    grays = np.empty((n, 48, 64), dtype=np.float64)\n    hsvs = np.empty((n, 48, 64, 3), dtype=np.uint8)\n    for i, (x1, y1, x2, y2) in enumerate(boxes):\n        a = cv2.resize(image[y1:y2, x1:x2], (64, 48), interpolation=cv2.INTER_AREA)\n        grays[i] = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)\n        hsvs[i] = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)\n    np.multiply(grays, 1.0 / 255.0, out=grays)\n    np.sqrt(grays, out=grays)\n\n    g_row = np.zeros_like(grays)\n    g_row[:, 1:-1, :] = grays[:, 2:, :] - grays[:, :-2, :]\n    g_col = np.zeros_like(grays)\n    g_col[:, :, 1:-1] = grays[:, :, 2:] - grays[:, :, :-2]\n\n    orient_hist = np.zeros((n * 6, 8, 9), dtype=np.float64)\n    hog_histograms(\n        g_col.reshape(n * 48, 64),\n        g_row.reshape(n * 48, 64),\n        8,\n        8,\n        64,\n        n * 48,\n        8,\n        n * 6,\n        9,\n        orient_hist,\n    )\n\n    cells = orient_hist.reshape(n, 6, 8, 9)\n    blocks = np.concatenate(\n        [\n            cells[:, :-1, :-1, :],\n            cells[:, :-1, 1:, :],\n            cells[:, 1:, :-1, :],\n            cells[:, 1:, 1:, :],\n        ],\n        axis=3,\n    )\n    eps2 = 1e-5**2\n    norm1 = np.sqrt(np.sum(blocks * blocks, axis=3, keepdims=True) + eps2)\n    out = np.minimum(blocks / norm1, 0.2)\n    norm2 = np.sqrt(np.sum(out * out, axis=3, keepdims=True) + eps2)\n    hog_vecs = (out / norm2).reshape(n, -1).astype(np.float32)\n    hog_vecs /= np.maximum(np.linalg.norm(hog_vecs, axis=1, keepdims=True), 1e-8)\n\n    # Histogram grid=1 chính là tổng 4 góc phần tư của grid=2\n    qh = (hsvs[:, :, :, 0] // 10).astype(np.int32)\n    qs = (hsvs[:, :, :, 1] >> 5).astype(np.int32)\n    qv = (hsvs[:, :, :, 2] >> 5).astype(np.int32)\n    h_offsets = (np.arange(n, dtype=np.int32) * 18)[:, None]\n    sv_offsets = (np.arange(n, dtype=np.int32) * 8)[:, None]\n\n    quad_h, quad_s, quad_v = [], [], []\n    for r0, r1 in ((0, 24), (24, 48)):\n        for c0, c1 in ((0, 32), (32, 64)):\n            quad_h.append(\n                np.bincount(\n                    (qh[:, r0:r1, c0:c1].reshape(n, -1) + h_offsets).ravel(),\n                    minlength=n * 18,\n                )\n                .reshape(n, 18)\n                .astype(np.float32)\n            )\n            quad_s.append(\n                np.bincount(\n                    (qs[:, r0:r1, c0:c1].reshape(n, -1) + sv_offsets).ravel(),\n                    minlength=n * 8,\n                )\n                .reshape(n, 8)\n                .astype(np.float32)\n            )\n            quad_v.append(\n                np.bincount(\n                    (qv[:, r0:r1, c0:c1].reshape(n, -1) + sv_offsets).ravel(),\n                    minlength=n * 8,\n                )\n                .reshape(n, 8)\n                .astype(np.float32)\n            )\n\n    def _norm_hist(arr: np.ndarray, scale: float) -> np.ndarray:\n        return (\n            np.sqrt(arr / np.maximum(arr.sum(axis=1, keepdims=True), 1.0)) * scale\n        ).astype(np.float32)\n\n    color_parts = [\n        _norm_hist(quad_h[0] + quad_h[1] + quad_h[2] + quad_h[3], 1.0),\n        _norm_hist(quad_s[0] + quad_s[1] + quad_s[2] + quad_s[3], 1.0),\n        _norm_hist(quad_v[0] + quad_v[1] + quad_v[2] + quad_v[3], 1.0),\n    ]\n    for bh, bs, bv in zip(quad_h, quad_s, quad_v):\n        color_parts.extend(\n            [_norm_hist(bh, 0.5), _norm_hist(bs, 0.5), _norm_hist(bv, 0.5)]\n        )\n\n    color_vecs = np.concatenate(color_parts, axis=1)\n    color_vecs /= np.maximum(np.linalg.norm(color_vecs, axis=1, keepdims=True), 1e-8)\n    return np.concatenate([hog_vecs, np.float32(2.0) * color_vecs], axis=1).astype(\n        np.float32\n    )\n\ndef _window_feature_matrix(\n    image: np.ndarray, boxes: list[tuple[int, int, int, int]]\n) -> np.ndarray:\n    n = len(boxes)\n    if n == 0:\n        return np.empty((0, 1430), dtype=np.float32)\n    if n < 64:\n        return _extract_loc_chunk(image, boxes)\n    chunk = (n + _CPU_WORKERS - 1) // _CPU_WORKERS\n    slices = [\n        boxes[i * chunk : min(n, (i + 1) * chunk)]\n        for i in range(_CPU_WORKERS)\n        if i * chunk < n\n    ]\n    parts = list(_LOC_EXECUTOR.map(lambda b: _extract_loc_chunk(image, b), slices))\n    return np.concatenate(parts, axis=0)\n\ndef _generate_localization_windows(image: np.ndarray) -> list[tuple[int, int, int, int]]:\n    height, width = image.shape[:2]\n    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)\n    colored = ((hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 35)).astype(np.uint8)\n    edges = (cv2.Canny(image, 60, 150) > 0).astype(np.uint8)\n    ci = cv2.integral(colored)\n    ei = cv2.integral(edges)\n    proposals: list[tuple[int, int, int, int]] = []\n\n    def sums(integral: np.ndarray, b: np.ndarray) -> np.ndarray:\n        x1, y1, x2, y2 = b.T\n        return integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]\n\n    for fraction in LOC_CONFIG[\"scales\"]:\n        for ratio in LOC_CONFIG[\"ratios\"]:\n            bw = round(np.sqrt(width * height * fraction * ratio))\n            bh = round(np.sqrt(width * height * fraction / ratio))\n            if min(bw, bh) < LOC_CONFIG[\"min_side\"] or bw > width or bh > height:\n                continue\n            xs = np.unique(np.r_[np.arange(0, width - bw + 1, max(3, bw // 3)), width - bw])\n            ys = np.unique(np.r_[np.arange(0, height - bh + 1, max(3, bh // 3)), height - bh])\n            xx, yy = np.meshgrid(xs, ys)\n            b = np.c_[\n                xx.ravel(), yy.ravel(), xx.ravel() + bw, yy.ravel() + bh\n            ].astype(int)\n            color = sums(ci, b) / (bw * bh)\n            edge = sums(ei, b) / (bw * bh)\n            cheap = np.sqrt(color) * np.minimum(edge / 0.10, 1.0)\n            cap = LOC_CONFIG[\"per_shape\"]\n            if len(b) > cap:\n                ranked = np.argsort(-cheap, kind=\"stable\")[: max(1, cap - 15)]\n                uniform = np.linspace(0, len(b) - 1, 15, dtype=int)\n                b = b[np.unique(np.r_[ranked, uniform])]\n            proposals.extend(map(tuple, b))\n\n    red = (\n        ((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 168))\n        & (hsv[:, :, 1] > 65)\n        & (hsv[:, :, 2] > 45)\n    ).astype(np.uint8) * 255\n    for mask in [red, colored * 255]:\n        for kernel_size in (3, 7, 13):\n            m = cv2.morphologyEx(\n                mask, cv2.MORPH_CLOSE, np.ones((kernel_size, kernel_size), np.uint8)\n            )\n            contours, _ = cv2.findContours(\n                m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE\n            )\n            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:45]\n            for contour in contours:\n                x, y, bw, bh = cv2.boundingRect(contour)\n                if bw * bh < 35 or min(bw, bh) < 4:\n                    continue\n                for padding in (0.0, 0.15, 0.35):\n                    proposals.append(\n                        _clip_box(\n                            (\n                                x - padding * bw,\n                                y - padding * bh,\n                                x + bw * (1 + padding),\n                                y + bh * (1 + padding),\n                            ),\n                            width,\n                            height,\n                        )\n                    )\n                proposals.append(_clip_box((x, y, x + bw, y + 2 * bh), width, height))\n                proposals.append(_clip_box((x, y - bh, x + bw, y + bh), width, height))\n\n    proposals.append((0, 0, width, height))\n    proposals = list(dict.fromkeys(proposals))\n    return proposals[: LOC_CONFIG[\"max_candidates\"]]\n\ndef _normalize_hog_cfg(raw_cfg: dict[str, Any], default_cfg: dict[str, Any]) -> dict[str, Any]:\n    cfg = dict(default_cfg)\n    if isinstance(raw_cfg, dict):\n        for k, v in raw_cfg.items():\n            if k in (\"pixels_per_cell\", \"cells_per_block\") and isinstance(v, (list, tuple)):\n                cfg[k] = tuple(int(x) for x in v)\n            else:\n                cfg[k] = v\n    return cfg\n\ndef extract_spatial_hsv(\n    image_bgr: np.ndarray,\n    image_size: tuple[int, int] = HOG_DEFAULT_IMAGE_SIZE,\n    hsv_bins: tuple[int, int, int] = HSV_DEFAULT_BINS,\n    hsv_grids: tuple[int, ...] = HSV_DEFAULT_GRIDS,\n    hsv: np.ndarray | None = None,\n) -> np.ndarray:\n    \"\"\"Trích histogram HSV riêng từng kênh trên các vùng không gian.\"\"\"\n    if hsv is None:\n        resized = cv2.resize(image_bgr, image_size, interpolation=cv2.INTER_AREA)\n        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)\n    height, width = hsv.shape[:2]\n    parts = []\n    for grid in hsv_grids:\n        for row in range(grid):\n            for col in range(grid):\n                region = np.ascontiguousarray(\n                    hsv[\n                        row * height // grid : (row + 1) * height // grid,\n                        col * width // grid : (col + 1) * width // grid,\n                    ]\n                )\n                for channel, bins, upper in zip(range(3), hsv_bins, (180, 256, 256)):\n                    histogram = cv2.calcHist(\n                        [region], [channel], None, [bins], [0, upper]\n                    ).ravel()\n                    histogram /= max(float(histogram.sum()), 1.0)\n                    parts.append(histogram)\n    return np.concatenate(parts).astype(np.float32)\n\ndef extract_enhanced_hsv(\n    hsv: np.ndarray,\n    hsv_bins: tuple[int, int, int] = HSV_DEFAULT_BINS,\n    hsv_grids: tuple[int, ...] = HSV_DEFAULT_GRIDS,\n    joint_bins: tuple[int, int] = HSV_DEFAULT_JOINT_BINS,\n    hue_min_s: int = HSV_DEFAULT_HUE_MIN_S,\n    hue_min_v: int = HSV_DEFAULT_HUE_MIN_V,\n) -> np.ndarray:\n    \"\"\"Trích histogram HSV mở rộng (mask Hue + 2D H-S, S-V + căn bậc hai).\"\"\"\n    height, width = hsv.shape[:2]\n    parts = []\n    for grid in hsv_grids:\n        for row in range(grid):\n            for col in range(grid):\n                region = np.ascontiguousarray(\n                    hsv[\n                        row * height // grid : (row + 1) * height // grid,\n                        col * width // grid : (col + 1) * width // grid,\n                    ]\n                )\n                hue_mask = (\n                    (region[:, :, 1] >= hue_min_s) & (region[:, :, 2] >= hue_min_v)\n                ).astype(np.uint8) * 255\n                histograms = []\n                for channel, bins, upper in zip(range(3), hsv_bins, (180, 256, 256)):\n                    mask = hue_mask if channel == 0 else None\n                    histograms.append(\n                        cv2.calcHist([region], [channel], mask, [bins], [0, upper]).ravel()\n                    )\n                histograms.append(\n                    cv2.calcHist(\n                        [region], [0, 1], None, list(joint_bins), [0, 180, 0, 256]\n                    ).ravel()\n                )\n                histograms.append(\n                    cv2.calcHist(\n                        [region], [1, 2], None, list(joint_bins), [0, 256, 0, 256]\n                    ).ravel()\n                )\n                for histogram in histograms:\n                    histogram /= max(float(histogram.sum()), 1.0)\n                    parts.append(np.sqrt(histogram) / grid)\n    return np.concatenate(parts).astype(np.float32)\n\ndef extract_hog_hsv_features(\n    image_bgr: np.ndarray,\n    feature_config: dict[str, Any] | None = None,\n) -> np.ndarray:\n    \"\"\"Trích vector đặc trưng 11988 chiều (hog_fine, hsv_baseline, hog_coarse, hsv_enhanced).\"\"\"\n    cfg = feature_config if isinstance(feature_config, dict) else {}\n    raw_size = cfg.get(\"image_size\", HOG_DEFAULT_IMAGE_SIZE)\n    image_size = (int(raw_size[0]), int(raw_size[1]))\n    hog_cfg = _normalize_hog_cfg(cfg.get(\"hog_config\"), HOG_DEFAULT_CONFIG)\n    hog_coarse_cfg = _normalize_hog_cfg(\n        cfg.get(\"hog_coarse_config\"), HOG_DEFAULT_COARSE_CONFIG\n    )\n    hsv_bins = tuple(int(x) for x in cfg.get(\"hsv_bins\", HSV_DEFAULT_BINS))\n    hsv_grids = tuple(int(x) for x in cfg.get(\"hsv_grids\", HSV_DEFAULT_GRIDS))\n    joint_bins = tuple(int(x) for x in cfg.get(\"joint_bins\", HSV_DEFAULT_JOINT_BINS))\n    hue_min_s = int(cfg.get(\"hue_min_s\", HSV_DEFAULT_HUE_MIN_S))\n    hue_min_v = int(cfg.get(\"hue_min_v\", HSV_DEFAULT_HUE_MIN_V))\n\n    resized = cv2.resize(image_bgr, image_size, interpolation=cv2.INTER_AREA)\n    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)\n    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)\n\n    return np.concatenate(\n        [\n            hog(gray, **hog_cfg, feature_vector=True, visualize=False),\n            extract_spatial_hsv(image_bgr, image_size, hsv_bins, hsv_grids, hsv=hsv),\n            hog(gray, **hog_coarse_cfg, feature_vector=True, visualize=False),\n            extract_enhanced_hsv(\n                hsv, hsv_bins, hsv_grids, joint_bins, hue_min_s, hue_min_v\n            ),\n        ]\n    ).astype(np.float32)\n\n\ndef _complete_color_boundary(\n    image: np.ndarray, box: tuple[int, int, int, int]\n) -> tuple[int, int, int, int]:\n    height, width = image.shape[:2]\n    x1, y1, x2, y2 = box\n    bw = x2 - x1\n    bh = y2 - y1\n    rx1, ry1, rx2, ry2 = _clip_box(\n        (x1 - 0.65 * bw, y1 - 0.65 * bh, x2 + 0.65 * bw, y2 + 0.65 * bh),\n        width,\n        height,\n    )\n    roi = image[ry1:ry2, rx1:rx2]\n    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)\n    mask = ((hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 40)).astype(np.uint8)\n    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))\n    count, components, stats, _ = cv2.connectedComponentsWithStats(mask, 8)\n    best: tuple[int, tuple[int, int, int, int]] | None = None\n    for label in range(1, count):\n        cx, cy, cw, ch, area = stats[label]\n        if area < 0.10 * bw * bh:\n            continue\n        core = components[y1 - ry1 : y2 - ry1, x1 - rx1 : x2 - rx1]\n        overlap = int((core == label).sum())\n        if overlap < 0.15 * bw * bh:\n            continue\n        touches = sum(\n            [\n                cx == 0 and rx1 > 0,\n                cy == 0 and ry1 > 0,\n                cx + cw >= roi.shape[1] and rx2 < width,\n                cy + ch >= roi.shape[0] and ry2 < height,\n            ]\n        )\n        if touches >= 2:\n            continue\n        candidate = _clip_box(\n            (\n                min(x1, rx1 + cx - 0.04 * cw),\n                min(y1, ry1 + cy - 0.04 * ch),\n                max(x2, rx1 + cx + 1.04 * cw),\n                max(y2, ry1 + cy + 1.04 * ch),\n            ),\n            width,\n            height,\n        )\n        ratio = (candidate[2] - candidate[0]) * (candidate[3] - candidate[1]) / (bw * bh)\n        if 1.02 < ratio <= 2.5 and (best is None or overlap > best[0]):\n            best = (overlap, candidate)\n    return best[1] if best is not None else box\n\n\ndef complete_boundary(image,box):\n    \"\"\"Recover connected flag-colored material without joining all foliage/poles.\n\n    Hue bins cover the entire hue circle. No country or image location is used.\n    The caller must verify the expanded crop with the learned models.\n    \"\"\"\n    h,w=image.shape[:2];x1,y1,x2,y2=box;bw=x2-x1;bh=y2-y1\n    rx1,ry1,rx2,ry2=_clip_box((x1-.65*bw,y1-.65*bh,x2+.65*bw,y2+.65*bh),w,h)\n    roi=image[ry1:ry2,rx1:rx2];hsv=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)\n    saturated=(hsv[:,:,1]>=55)&(hsv[:,:,2]>=40)\n    best=None\n    for center in range(0,180,22):\n        distance=np.abs(hsv[:,:,0].astype(float)-center)\n        original=(saturated&(np.minimum(distance,180-distance)<18)).astype(np.uint8)\n        for size in (5,7):\n            mask=cv2.morphologyEx(original,cv2.MORPH_OPEN,np.ones((size,size),np.uint8))\n            mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))\n            count,components,stats,_=cv2.connectedComponentsWithStats(mask,8)\n            core=components[y1-ry1:y2-ry1,x1-rx1:x2-rx1]\n            for label in range(1,count):\n                cx,cy,cw,ch,area=stats[label]\n                overlap=int((core==label).sum())\n                if area<.1*bw*bh or overlap<.15*bw*bh:continue\n                touches=sum((cx==0 and rx1>0,cy==0 and ry1>0,\n                    cx+cw>=roi.shape[1] and rx2<w,cy+ch>=roi.shape[0] and ry2<h))\n                if touches>=2:continue\n                candidate=_clip_box((min(x1,rx1+cx-.04*cw),min(y1,ry1+cy-.04*ch),\n                    max(x2,rx1+cx+1.04*cw),max(y2,ry1+cy+1.04*ch)),w,h)\n                ratio=(candidate[2]-candidate[0])*(candidate[3]-candidate[1])/(bw*bh)\n                if 1.02<ratio<=2.5 and (best is None or overlap>best[0]):best=(overlap,candidate)\n    return best[1] if best else _complete_color_boundary(image,box)\n", "localization": "\"\"\"Propose complete flags when a fabric color has disconnected visible regions.\n\nAll proposals are still accepted and ranked by the trained binary SVM and box\nmodels. This module never reads country labels or regression annotations.\n\"\"\"\nfrom itertools import combinations\n\nimport cv2\nimport numpy as np\n\nfrom . import features as rt\n\n\ndef paired_color_proposals(image):\n    small,scale=rt._resize_for_localization(image)\n    hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV)\n    height,width=small.shape[:2];boxes=[]\n    for center in range(0,180,22):\n        delta=np.abs(hsv[:,:,0].astype(float)-center)\n        mask=((np.minimum(delta,180-delta)<18)&(hsv[:,:,1]>60)&(hsv[:,:,2]>40)).astype(np.uint8)\n        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))\n        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))\n        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)\n        regions=[]\n        for contour in sorted(contours,key=cv2.contourArea,reverse=True)[:4]:\n            x,y,w,h=cv2.boundingRect(contour)\n            if min(w,h)>=8 and cv2.contourArea(contour)>=.003*height*width:\n                regions.append((x,y,x+w,y+h))\n        for a,b in combinations(regions,2):\n            aw,ah=a[2]-a[0],a[3]-a[1];bw,bh=b[2]-b[0],b[3]-b[1]\n            overlap_x=max(0,min(a[2],b[2])-max(a[0],b[0]))\n            overlap_y=max(0,min(a[3],b[3])-max(a[1],b[1]))\n            gap_x=max(0,max(a[0],b[0])-min(a[2],b[2]))\n            gap_y=max(0,max(a[1],b[1])-min(a[3],b[3]))\n            horizontal_bands=(min(aw,bw)>=.5*max(aw,bw) and overlap_x>=.5*min(aw,bw) and gap_y<=max(aw,bw))\n            vertical_bands=(min(ah,bh)>=.5*max(ah,bh) and overlap_y>=.5*min(ah,bh) and gap_x<=max(ah,bh))\n            if not (horizontal_bands or vertical_bands):continue\n            x,y=min(a[0],b[0]),min(a[1],b[1])\n            z,t=max(a[2],b[2]),max(a[3],b[3]);w,h=z-x,t-y\n            if .3<w/h<5:\n                # A small border retains folds and edges lost by color masks.\n                box=np.array([x-.05*w,y-.05*h,z+.05*w,t+.05*h])*np.array([*scale,*scale])\n                boxes.append(rt._clip_box(box,image.shape[1],image.shape[0]))\n    return list(dict.fromkeys(boxes))\n\n\ndef propose(image,coarse,budget=96):\n    return list(dict.fromkeys(rt.propose(image,coarse,budget)+paired_color_proposals(image)))\n\n\nclass FlagLocalizer(rt.BaseFlagLocalizer):\n    def _detect(self,image,return_candidates=False):\n        b=self.bundle\n        boxes=propose(image,b['coarse'],b.get('proposal_budget',96))\n        features=rt.candidate_features(image,boxes,b['feature_config'])\n        embedded=b['embedding'].transform(features)\n        margin=b['verifier'].decision_function(embedded)\n        quality=np.clip(b['box_quality'].predict(embedded),0,1)\n        eligible=np.flatnonzero(margin>=b.get('min_margin',0.))\n        weight=b.get('coarse_weight',0.)\n        low=rt.candidate_coarse_scores(image,boxes,b['coarse']) if weight else np.zeros(len(boxes))\n        ranking=rt.ranking_scores(margin,quality,low,weight,b.get('rank','foreground'))\n        best=int(eligible[np.argmax(ranking[eligible])]) if len(eligible) else int(np.argmax(margin))\n        box=boxes[best];final_margin=float(margin[best]);final_quality=float(quality[best]);final_score=float(ranking[best]);completed=False\n        if len(eligible) and b.get('complete_boundary',False):\n            expanded=rt.expanded_boundary(image,box)\n            if expanded!=box:\n                f=rt.candidate_features(image,[expanded],b['feature_config']);e=b['embedding'].transform(f)\n                em=float(b['verifier'].decision_function(e)[0]);eq=float(np.clip(b['box_quality'].predict(e)[0],0,1))\n                if em>=b.get('min_margin',0.) and eq>=final_quality-b.get('completion_tolerance',.4):\n                    ec=float(rt.candidate_coarse_scores(image,[expanded],b['coarse'])[0]) if weight else 0.\n                    final_score=float(rt.ranking_scores(np.array([em]),np.array([eq]),np.array([ec]),weight,b.get('rank','foreground'))[0])\n                    box=expanded;final_margin=em;final_quality=eq;completed=True\n        tightened = None\n        if len(eligible) and b.get('compact_boundary_enabled', False):\n            tightened = refine_compact_boundary(image, box, b, final_quality)\n            if tightened is not None:\n                box = tightened['bbox']; final_margin = tightened['margin']\n                final_quality = tightened['quality']; final_score = tightened['score']\n        result=dict(bbox=list(box),localization_score=final_score,box_quality=final_quality,\n            detected=bool(len(eligible)),foreground_margin=final_margin,boundary_completed=completed)\n        if not len(eligible):result['rejection_reason']='SVM cờ/nền chưa chấp nhận vùng ứng viên nào; không ép phân loại nền thành quốc gia.'\n        result['boundary_tightened'] = tightened is not None\n        if tightened is not None:result['tightening_evidence'] = tightened['evidence']\n        if return_candidates:result.update(candidate_boxes=[list(x) for x in boxes],candidate_margins=margin.tolist(),candidate_quality=quality.tolist())\n        return result\n\n\n\"\"\"Conservative, country-independent removal of uniform background around a flag.\"\"\"\nimport cv2\nimport numpy as np\nfrom hog_hsv_svm import features as rt\n\n\ndef compact_boundary_candidates(image, box):\n    \"\"\"Keep a substantial fabric component only when discarded borders agree in hue.\"\"\"\n    small, scale = rt._resize_for_localization(image)\n    x1, y1, x2, y2 = rt._clip_box(\n        np.array(box) / np.array([*scale, *scale]), small.shape[1], small.shape[0])\n    roi = small[y1:y2, x1:x2]\n    height, width = roi.shape[:2]\n    if min(height, width) < 24:\n        return []\n    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)\n    hue = hsv[:, :, 0].astype(np.float32)\n    valid = (hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 40)\n    candidates = {}\n    for center in range(0, 180, 22):\n        distance = np.abs(hue - center)\n        mask = (valid & (np.minimum(distance, 180-distance) < 18)).astype(np.uint8)\n        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))\n        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))\n        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)\n        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:2]:\n            left, top, bw, bh = cv2.boundingRect(contour)\n            if cv2.contourArea(contour) < .20 * width * height:\n                continue\n            padding = max(1, round(.005 * max(bw, bh)))\n            a, b = max(0, left-padding), max(0, top-padding)\n            c, d = min(width, left+bw+padding), min(height, top+bh+padding)\n            area_fraction = (c-a)*(d-b)/(width*height)\n            # Preserve already compact crops; only remove substantial background.\n            if not .55 <= area_fraction <= .80:\n                continue\n            outside = np.ones((height, width), bool)\n            outside[b:d, a:c] = False\n            outside_valid = outside & valid\n            if outside_valid.sum() < .15 * outside.sum():\n                continue\n            counts = np.bincount((hue[outside_valid] // 10).astype(int), minlength=18)\n            background_bin = max(range(18), key=lambda i: sum(counts[(i+j) % 18] for j in (-1, 0, 1)))\n            delta = np.abs(hue - (10*background_bin+5))\n            background = valid & (np.minimum(delta, 180-delta) < 20)\n            agreement = float(background[outside_valid].mean())\n            if agreement < .90:\n                continue\n            # Two discarded borders must support the same background color.\n            edges = [(a > 2, background[:, :2]), (b > 2, background[:2, :]),\n                     (width-c > 2, background[:, -2:]), (height-d > 2, background[-2:, :])]\n            supported_edges = sum(trimmed and float(edge.mean()) >= .35 for trimmed, edge in edges)\n            if supported_edges < 2:\n                continue\n            candidate = rt._clip_box(\n                np.array([x1+a, y1+b, x1+c, y1+d])*np.array([*scale, *scale]),\n                image.shape[1], image.shape[0])\n            candidates[candidate] = dict(background_agreement=agreement, retained_area=area_fraction)\n    return [(candidate, evidence) for candidate, evidence in candidates.items()]\n\n\ndef refine_compact_boundary(image, box, bundle, previous_quality):\n    candidates = compact_boundary_candidates(image, box)\n    if not candidates:\n        return None\n    boxes = [candidate for candidate, _ in candidates]\n    features = rt.candidate_features(image, boxes, bundle['feature_config'])\n    embedded = bundle['embedding'].transform(features)\n    margin = bundle['verifier'].decision_function(embedded)\n    quality = np.clip(bundle['box_quality'].predict(embedded), 0, 1)\n    accepted = np.flatnonzero((margin >= bundle.get('min_margin', 0.)) &\n                              (quality >= previous_quality-.08))\n    if not len(accepted):\n        return None\n    best = max(accepted, key=lambda i: (quality[i], margin[i]))\n    chosen = boxes[best]\n    weight = bundle.get('coarse_weight', 0.)\n    coarse = float(rt.candidate_coarse_scores(image, [chosen], bundle['coarse'])[0]) if weight else 0.\n    score = float(rt.ranking_scores(margin[best:best+1], quality[best:best+1],\n                  np.array([coarse]), weight, bundle.get('rank', 'foreground'))[0])\n    return dict(bbox=chosen, margin=float(margin[best]), quality=float(quality[best]),\n                score=score, evidence=candidates[best][1])\n", "country_lighting": "\"\"\"Two photometric views for the trained HOG/HSV country SVM.\n\nThe second view suppresses background and lifts shadows. A country-independent\nmargin gate keeps the original view unless its SVM score improves. No labels or\nfixture coordinates are read at inference time.\n\"\"\"\nimport cv2\nimport numpy as np\n\nfrom . import features as rt\n\n\ndef foreground_gamma(image, gamma=.7, max_side=576, min_portrait_ratio=1.5):\n    h,w=image.shape[:2]\n    # Upright narrow crops contain strong perspective distortion and large\n    # corner backgrounds. Preserve ordinary landscape flag representations.\n    if h/max(w,1)<min_portrait_ratio:return image\n    if min(h,w)<12:return image\n    scale=min(1.,max_side/max(h,w))\n    small=cv2.resize(image,(max(12,round(w*scale)),max(12,round(h*scale))),interpolation=cv2.INTER_AREA)\n    h,w=small.shape[:2];border=max(1,min(8,min(h,w)//10))\n    mask=np.zeros((h,w),np.uint8)\n    bg=np.zeros((1,65),np.float64);fg=np.zeros((1,65),np.float64)\n    cv2.setRNGSeed(42)\n    try:cv2.grabCut(small,mask,(border,border,w-2*border,h-2*border),bg,fg,5,cv2.GC_INIT_WITH_RECT)\n    except cv2.error:return image\n    keep=(mask==cv2.GC_FGD)|(mask==cv2.GC_PR_FGD)\n    if not .1<float(keep.mean())<.98:return image\n    normalized=np.clip(255*np.power(small.astype(np.float32)/255.,gamma),0,255).astype(np.uint8)\n    normalized[~keep]=np.median(normalized[keep],axis=0)\n    return normalized\n\n\ndef features(image,config):\n    cfg=dict(config);view_cfg=cfg.pop('country_preprocessing',{})\n    base=rt.extract_hog_hsv_features(image,cfg)\n    normalized=foreground_gamma(image,gamma=view_cfg.get('gamma',.7),max_side=view_cfg.get('max_side',576),\n        min_portrait_ratio=view_cfg.get('min_portrait_ratio',1.5))\n    if normalized is image:return np.concatenate([base,base])\n    return np.concatenate([base,rt.extract_hog_hsv_features(normalized,cfg)])\n\n\nclass LightingViewSVM:\n    def __init__(self,base,min_gain=0.,max_base_margin=0.):\n        self.base=base;self.min_gain=min_gain;self.max_base_margin=max_base_margin\n        self.classes_=base.classes_\n\n    def decision_function(self,x):\n        x=np.asarray(x)\n        if x.ndim!=2 or x.shape[1]!=23976:raise ValueError('LightingViewSVM requires two 11988-dimensional HOG/HSV views')\n        original=self.base.decision_function(x[:,:11988]);enhanced=self.base.decision_function(x[:,11988:])\n        use=(original.max(axis=1)<self.max_base_margin)&(enhanced.max(axis=1)>=original.max(axis=1)+self.min_gain)\n        return np.where(use[:,None],enhanced,original)\n\n    def predict(self,x):\n        return self.classes_[np.argmax(self.decision_function(x),axis=1)]\n", "country_portrait_features": "\"\"\"Resolution-consistent HOG/HSV views for portrait flag photographs.\"\"\"\nimport cv2\nimport numpy as np\nfrom . import features as rt\nfrom .country_lighting import foreground_gamma\n\n\ndef features(image,config):\n    cfg=dict(config);view=cfg.pop('country_preprocessing',{})\n    base=rt.extract_hog_hsv_features(image,cfg)\n    h,w=image.shape[:2];ratio=view.get('min_portrait_ratio',1.5)\n    if min(h,w)<12 or h/max(w,1)<ratio:return np.concatenate([base,base])\n    # GrabCut's border and neighborhoods must represent the same geometry at\n    # every input resolution, including photos smaller than the working size.\n    side=view.get('max_side',576);scale=side/max(h,w)\n    canonical=cv2.resize(image,(max(12,round(w*scale)),max(12,round(h*scale))),interpolation=cv2.INTER_AREA)\n    normalized=foreground_gamma(canonical,gamma=view.get('gamma',.7),max_side=side,min_portrait_ratio=ratio)\n    if normalized is canonical:return np.concatenate([base,base])\n    return np.concatenate([base,rt.extract_hog_hsv_features(normalized,cfg)])\n", "country_classifier": "\"\"\"An original country SVM with a separately trained portrait-lighting view.\"\"\"\nimport numpy as np\n\n\nclass AdaptedLightingSVM:\n    def __init__(self,base,enhanced,min_gain=0.,max_base_margin=0.):\n        if not np.array_equal(base.classes_,enhanced.classes_):raise ValueError('Country classes differ between trained SVMs')\n        self.base=base;self.enhanced=enhanced;self.min_gain=min_gain;self.max_base_margin=max_base_margin\n        self.classes_=base.classes_;self.n_features_in_=23976\n\n    def decision_function(self,x):\n        x=np.asarray(x)\n        if x.ndim!=2 or x.shape[1]!=self.n_features_in_:raise ValueError('Country classifier requires two HOG/HSV views')\n        original=self.base.decision_function(x[:,:11988]);normalized=self.enhanced.decision_function(x[:,11988:])\n        changed=np.any(x[:,:11988]!=x[:,11988:],axis=1)\n        use=changed&(original.max(axis=1)<self.max_base_margin)&(normalized.max(axis=1)>=original.max(axis=1)+self.min_gain)\n        return np.where(use[:,None],normalized,original)\n\n    def predict(self,x):return self.classes_[np.argmax(self.decision_function(x),axis=1)]\n"}
    for mod_name in ('features', 'localization', 'country_lighting', 'country_portrait_features', 'country_classifier'):
        full_name = f'hog_hsv_svm.{mod_name}'
        mod = types.ModuleType(full_name)
        mod.__package__ = 'hog_hsv_svm'
        sys.modules[full_name] = mod
        setattr(pkg, mod_name, mod)
        exec(compile(_sources[mod_name], f'<embedded:{full_name}>', 'exec'), mod.__dict__)
    return pkg.features, pkg.localization, pkg.country_lighting, pkg.country_portrait_features, pkg.country_classifier

features, localization, country_lighting, country_portrait_features, country_classifier = _init_embedded_hog_runtime()



PROJECT_ROOT = APP_DIR.parent
FLAG_INFO_PATH = APP_DIR / "flag_info.json"
FLAG_IMAGES_DIR = APP_DIR / "flag_images"

_CPU_WORKERS = min(os.cpu_count() or 4, 8)
_LOC_EXECUTOR = ThreadPoolExecutor(max_workers=_CPU_WORKERS)

DEFAULT_RESNET_CONFIG: dict[str, Any] = {
    "image_size": 224,
    "dropout": 0.2,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}

# Cấu hình đặc trưng HOG + HSV + SVM dùng chung với hog_hsv_svm/features.py
HOG_DEFAULT_IMAGE_SIZE = (128, 96)  # (width, height)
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
HSV_DEFAULT_BINS = (18, 16, 16)
HSV_DEFAULT_GRIDS = (1, 2, 4)
HSV_DEFAULT_JOINT_BINS = (8, 8)
HSV_DEFAULT_HUE_MIN_S = 30
HSV_DEFAULT_HUE_MIN_V = 32

# Cấu hình bộ định vị HOG + HSV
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

WEIGHT_EXTENSIONS = (".pth", ".pt")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
HOG_INPUT_SCENE = "Ảnh có nền — tự tìm vùng cờ"
HOG_INPUT_CROPPED = "Ảnh đã cắt sát lá cờ — phân loại trực tiếp"

# Cache mô hình đã nạp để không phải nạp lại mỗi lần suy luận
_RESNET_CACHE: dict[str, Any] = {
    "path": None,
    "mtime": None,
    "model": None,
    "classes": None,
    "transform": None,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    "status": "",
}
_HOG_CLF_CACHE: dict[str, Any] = {
    "path": None,
    "mtime": None,
    "pipeline": None,
    "classes": None,
    "feature_config": None,
    "status": "",
}
_HOG_LOC_CACHE: dict[str, Any] = {
    "path": None,
    "mtime": None,
    "localizer": None,
    "status": "",
}


# ==============================================================================
# Phần 1: Mô hình ResNet-18 (FlagLocalizer)
# ==============================================================================


class ResNetFlagLocalizer(nn.Module):
    """Mô hình ResNet-18 hai nhánh (phân loại + định vị) khớp với notebook huấn luyện."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: int,
        n_classes: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone = backbone

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels, n_classes),
        )

        self.regressor = nn.Sequential(
            nn.Conv2d(channels, 64, kernel_size=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten(),
            nn.Linear(64 * 3 * 3, 128),
            nn.ReLU(),
            nn.Linear(128, 4),
        )

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(images)
        class_logits = self.classifier(features)

        box_values = torch.sigmoid(self.regressor(features))
        relative_position = box_values[:, :2]
        box_size = box_values[:, 2:]

        top_left = relative_position * (1.0 - box_size)
        bottom_right = top_left + box_size
        boxes = torch.cat([top_left, bottom_right], dim=1)
        return class_logits, boxes


# Giữ alias để tương thích nếu code ngoài import FlagLocalizer từ app.py
FlagLocalizer = ResNetFlagLocalizer


def make_model(
    n_classes: int,
    pretrained: bool = False,
    dropout: float = 0.2,
) -> ResNetFlagLocalizer:
    """Khởi tạo ResNetFlagLocalizer dùng backbone ResNet-18 (bỏ AvgPool và FC cuối)."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    resnet = resnet18(weights=weights)
    channels = resnet.fc.in_features
    backbone = nn.Sequential(*list(resnet.children())[:-2])
    return ResNetFlagLocalizer(backbone, channels, n_classes, dropout)


# ==============================================================================
# Phần 2: Mô hình HOG + HSV + SVM (Phân loại & Bộ định vị)
# ==============================================================================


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


class HogFlagLocalizer:
    """Bộ định vị HOG + HSV + LinearSVC + ExtraTrees khớp với notebook huấn luyện."""

    def __init__(self) -> None:
        self.foreground: Any = None
        self.quality: Any = None
        self.margin_scale: float = 1.0
        self.training_summary: dict[str, Any] = {}

    def score_features(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.empty(0, dtype=np.float32)
        margin = self.foreground.decision_function(X) / self.margin_scale
        flag_score = 1.0 / (1.0 + np.exp(-np.clip(margin, -20.0, 20.0)))
        if hasattr(self.quality, "n_jobs"):
            # Dùng đa luồng trên lô lớn (6500 ứng viên) và đơn luồng trên lô nhỏ để tránh overhead
            self.quality.n_jobs = _CPU_WORKERS if len(X) >= 128 else 1
        quality = np.clip(self.quality.predict(X), 0.0, 1.0)
        return (0.25 * flag_score + 0.75 * quality).astype(np.float32)

    def detect(self, image: np.ndarray, return_candidates: bool = False) -> dict[str, Any]:
        assert self.foreground is not None, "Bộ định vị chưa được nạp hợp lệ."
        small, scale = _resize_for_localization(image)
        height, width = small.shape[:2]
        boxes = _generate_localization_windows(small)
        if not boxes:
            # Very small or extremely narrow images may have no valid windows.
            return {
                "bbox": [0, 0, image.shape[1], image.shape[0]],
                "localization_score": 0.0, "detected": False,
            }
        features = _window_feature_matrix(small, boxes)
        scores = self.score_features(features)

        # Lưu cache điểm mọi tọa độ đã đánh giá để không bao giờ trích xuất/chấm điểm lặp lại
        score_cache: dict[tuple[int, int, int, int], float] = {
            box: float(sc) for box, sc in zip(boxes, scores)
        }

        seeds: list[tuple[int, int, int, int]] = []
        for index in np.argsort(-scores):
            if not seeds or _bbox_iou_many(boxes[index], seeds).max() < 0.65:
                seeds.append(boxes[index])
            if len(seeds) >= 5:
                break

        # Tinh chỉnh tọa độ theo lô cho tất cả hạt giống cùng lúc
        seed_states = [
            {"box": seed, "score": score_cache[seed]} for seed in seeds
        ]
        for fraction in (0.20, 0.10, 0.05):
            active_indices = list(range(len(seed_states)))
            for _ in range(2):
                if not active_indices:
                    break
                per_seed_trials: dict[int, list[tuple[int, int, int, int]]] = {}
                unseen_boxes: list[tuple[int, int, int, int]] = []
                seen_in_step: set[tuple[int, int, int, int]] = set()

                for s_idx in active_indices:
                    current = seed_states[s_idx]["box"]
                    x1, y1, x2, y2 = current
                    bw = x2 - x1
                    bh = y2 - y1
                    trials = [current]
                    for coordinate in range(4):
                        for sign in (-1, 1):
                            b = list(current)
                            b[coordinate] += sign * fraction * (
                                bw if coordinate % 2 == 0 else bh
                            )
                            if b[2] - b[0] >= 8 and b[3] - b[1] >= 8:
                                clipped = _clip_box(b, width, height)
                                trials.append(clipped)
                                if clipped not in score_cache and clipped not in seen_in_step:
                                    seen_in_step.add(clipped)
                                    unseen_boxes.append(clipped)
                    per_seed_trials[s_idx] = trials

                if unseen_boxes:
                    new_scores = self.score_features(
                        _window_feature_matrix(small, unseen_boxes)
                    )
                    for b, sc in zip(unseen_boxes, new_scores):
                        score_cache[b] = float(sc)

                next_active: list[int] = []
                for s_idx in active_indices:
                    trials = per_seed_trials[s_idx]
                    values = [score_cache[t] for t in trials]
                    best_idx = int(np.argmax(values))
                    best_val = values[best_idx]
                    if best_val > seed_states[s_idx]["score"] + 1e-6:
                        seed_states[s_idx]["box"] = trials[best_idx]
                        seed_states[s_idx]["score"] = best_val
                        next_active.append(s_idx)
                active_indices = next_active

        best_state = max(seed_states, key=lambda item: item["score"])
        score = best_state["score"]
        box = best_state["box"]

        expanded = _complete_color_boundary(small, box)
        if expanded != box:
            if expanded not in score_cache:
                score_cache[expanded] = float(
                    self.score_features(_window_feature_matrix(small, [expanded]))[0]
                )
            expanded_score = score_cache[expanded]
            if expanded_score >= score - 0.20:
                box = expanded
                score = expanded_score

        sx, sy = scale
        original = _clip_box(
            np.array(box) * np.array([sx, sy, sx, sy]),
            image.shape[1],
            image.shape[0],
        )
        result: dict[str, Any] = {
            "bbox": list(original),
            "localization_score": float(score),
            "detected": bool(score >= LOC_CONFIG["min_score"]),
        }
        if return_candidates:
            result["candidate_boxes"] = [
                list(
                    _clip_box(
                        np.array(b) * np.array([sx, sy, sx, sy]),
                        image.shape[1],
                        image.shape[0],
                    )
                )
                for b in boxes
            ]
        return result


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
    """Trích HOG + HSV; model có thể yêu cầu thêm một góc nhìn chuẩn hóa ánh sáng."""
    cfg = feature_config if isinstance(feature_config, dict) else {}
    if isinstance(cfg.get('country_preprocessing'), dict):
        from hog_hsv_svm.country_portrait_features import features
        return features(image_bgr, cfg)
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


# ==============================================================================
# Phần 3: Tìm kiếm và nạp các file trọng số / mô hình
# ==============================================================================


def _format_model_choice(path: Path) -> str:
    """Định dạng đường dẫn hiển thị gọn gàng trong dropdown."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(APP_DIR.resolve()).as_posix()
    except ValueError:
        pass
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        pass
    try:
        rel_parent = resolved.relative_to(PROJECT_ROOT.parent.resolve()).as_posix()
        return f"../{rel_parent}"
    except ValueError:
        return str(resolved)


def _resolve_model_choice(choice: str | None) -> Path | None:
    """Chuyển tên lựa chọn trong dropdown về đường dẫn file thực tế."""
    if not choice:
        return None
    raw = Path(choice)
    if raw.is_absolute():
        return raw if raw.is_file() else None
    for base in (APP_DIR, PROJECT_ROOT):
        candidate = (base / choice).resolve()
        if candidate.is_file():
            return candidate
    return None


def _scan_candidate_files(
    search_dirs: list[Path],
    predicate: Any,
    preferred_names: tuple[str, ...] = (),
) -> list[str]:
    """Quét file hợp lệ qua danh sách thư mục ưu tiên, loại bỏ trùng lặp."""
    seen: set[Path] = set()
    found: list[Path] = []
    for folder in search_dirs:
        if not folder.is_dir():
            continue
        for item in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
            if not item.is_file():
                continue
            resolved = item.resolve()
            if resolved in seen:
                continue
            if predicate(item):
                seen.add(resolved)
                found.append(resolved)

    def _sort_key(p: Path) -> tuple[bool, int, str]:
        name = p.name
        in_app = p.parent == APP_DIR.resolve() or APP_DIR.resolve() in p.parents
        pref_idx = (
            preferred_names.index(name) if name in preferred_names else 999
        )
        return (not in_app, pref_idx, _format_model_choice(p).lower())

    found.sort(key=_sort_key)
    return [_format_model_choice(p) for p in found]


def find_resnet_weight_files() -> list[str]:
    """Tìm các file trọng số ResNet-18 (.pth / .pt)."""
    search_dirs = [
        APP_DIR / "models",
        APP_DIR,
        APP_DIR / "resnet18",
        PROJECT_ROOT / "checkpoints",
        PROJECT_ROOT.parent,
    ]
    return _scan_candidate_files(
        search_dirs,
        lambda p: p.suffix.lower() in WEIGHT_EXTENSIONS,
        preferred_names=("resnet18_best.pth", "resnet18.pth", "best.pth", "model.pth"),
    )


find_weight_files = find_resnet_weight_files


def find_hog_classifier_files() -> list[str]:
    """Tìm model phân loại HOG+HSV+SVM đã chốt."""
    search_dirs = [
        APP_DIR / "models",
        APP_DIR,
        PROJECT_ROOT / "checkpoints",
        PROJECT_ROOT.parent / "hog_hsv_svm",
    ]
    return _scan_candidate_files(
        search_dirs,
        lambda p: (
            p.suffix.lower() == ".joblib"
            and p.name.lower() == "flag_classifier.joblib"
        ),
        preferred_names=("flag_classifier.joblib",),
    )


def find_hog_localizer_files() -> list[str]:
    """Tìm model định vị cờ HOG+HSV đã chốt."""
    search_dirs = [
        APP_DIR / "models",
        APP_DIR,
        PROJECT_ROOT / "checkpoints",
        PROJECT_ROOT.parent / "hog_hsv_svm",
    ]
    return _scan_candidate_files(
        search_dirs,
        lambda p: (
            p.suffix.lower() == ".joblib"
            and p.name.lower() == "flag_localizer.joblib"
        ),
        preferred_names=("flag_localizer.joblib",),
    )


def _build_val_transform(
    image_size: int,
    mean: list[float],
    std: list[float],
) -> T.Compose:
    """Tạo pipeline tiền xử lý ảnh đầu vào giống hệt `val_transform` lúc train/eval."""
    return T.Compose(
        [
            T.Resize((image_size, image_size), antialias=True),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )


def _load_checkpoint_bundle(weight_path: Path, device: torch.device) -> dict[str, Any]:
    """Đọc file checkpoint ResNet theo đúng định dạng lưu ở notebook."""
    try:
        bundle = torch.load(weight_path, map_location=device, weights_only=True)
    except Exception:
        bundle = torch.load(weight_path, map_location=device, weights_only=False)

    if not isinstance(bundle, dict):
        raise ValueError(
            "File checkpoint không đúng định dạng dict như trong notebook "
            "(cần có 'classes', 'config', 'state_dict')."
        )
    if "state_dict" not in bundle or not isinstance(bundle["state_dict"], dict):
        raise ValueError("Không tìm thấy 'state_dict' hợp lệ trong file checkpoint.")
    return bundle


def load_resnet_model(
    weight_choice: str | None,
) -> tuple[ResNetFlagLocalizer, list[str], T.Compose, torch.device, str]:
    """Nạp mô hình ResNet-18 từ checkpoint."""
    if not weight_choice:
        raise FileNotFoundError(
            f"Chưa tìm thấy file trọng số ResNet-18 (.pth/.pt) trong `{APP_DIR}` hoặc `{PROJECT_ROOT / 'checkpoints'}`."
        )

    weight_path = _resolve_model_choice(weight_choice)
    if weight_path is None:
        raise FileNotFoundError(f"Không tìm thấy file trọng số ResNet-18: {weight_choice}")

    mtime = weight_path.stat().st_mtime
    if (
        _RESNET_CACHE["model"] is not None
        and _RESNET_CACHE["path"] == str(weight_path)
        and _RESNET_CACHE["mtime"] == mtime
    ):
        return (
            _RESNET_CACHE["model"],
            _RESNET_CACHE["classes"],
            _RESNET_CACHE["transform"],
            _RESNET_CACHE["device"],
            _RESNET_CACHE["status"],
        )

    device: torch.device = _RESNET_CACHE["device"]
    bundle = _load_checkpoint_bundle(weight_path, device)

    raw_classes = bundle.get("classes")
    if not isinstance(raw_classes, (list, tuple)) or len(raw_classes) == 0:
        raise ValueError("Checkpoint ResNet-18 thiếu danh sách 'classes'.")
    classes = [str(c) for c in raw_classes]

    cfg = bundle.get("config") if isinstance(bundle.get("config"), dict) else {}
    image_size = int(cfg.get("image_size", DEFAULT_RESNET_CONFIG["image_size"]))
    dropout = float(cfg.get("dropout", DEFAULT_RESNET_CONFIG["dropout"]))
    mean = [float(x) for x in cfg.get("mean", DEFAULT_RESNET_CONFIG["mean"])]
    std = [float(x) for x in cfg.get("std", DEFAULT_RESNET_CONFIG["std"])]

    state_dict = {
        (k[len("module.") :] if k.startswith("module.") else k): v
        for k, v in bundle["state_dict"].items()
    }

    model = make_model(
        n_classes=len(classes),
        pretrained=False,
        dropout=dropout,
    )
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()

    transform = _build_val_transform(image_size, mean, std)

    method_name = str(bundle.get("method", "resnet18"))
    optimizer_name = bundle.get("optimizer")
    opt_text = f" | Optimizer: `{optimizer_name}`" if optimizer_name else ""
    status = (
        f"**ResNet-18:** đã nạp `{weight_choice}` (`{method_name}`, "
        f"`{device}`, `{image_size}x{image_size}`, `{len(classes)}` lớp{opt_text})"
    )

    _RESNET_CACHE.update(
        {
            "path": str(weight_path),
            "mtime": mtime,
            "model": model,
            "classes": classes,
            "transform": transform,
            "status": status,
        }
    )
    return model, classes, transform, device, status


load_model = load_resnet_model


def load_hog_classifier(
    classifier_choice: str | None,
) -> tuple[Any, list[str], dict[str, Any], str]:
    """Nạp pipeline phân loại quốc gia HOG + HSV + SVM (.joblib)."""
    if not classifier_choice:
        raise FileNotFoundError(
            "Chưa tìm thấy model phân loại `app/models/flag_classifier.joblib`."
        )

    clf_path = _resolve_model_choice(classifier_choice)
    if clf_path is None:
        raise FileNotFoundError(f"Không tìm thấy file phân loại HOG+HSV+SVM: {classifier_choice}")

    mtime = clf_path.stat().st_mtime
    if (
        _HOG_CLF_CACHE["pipeline"] is not None
        and _HOG_CLF_CACHE["path"] == str(clf_path)
        and _HOG_CLF_CACHE["mtime"] == mtime
    ):
        return (
            _HOG_CLF_CACHE["pipeline"],
            _HOG_CLF_CACHE["classes"],
            _HOG_CLF_CACHE["feature_config"],
            _HOG_CLF_CACHE["status"],
        )

    bundle = joblib.load(clf_path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ValueError(
            "File classifier .joblib không đúng định dạng dict (cần có 'pipeline' và 'classes')."
        )
    # Runtime HOG+HSV+SVM đã được nhúng trực tiếp trong app.py.

    pipeline = bundle["pipeline"]
    raw_classes = bundle.get("classes")
    if raw_classes is None or len(raw_classes) == 0:
        raw_classes = getattr(pipeline, "classes_", None)
    if raw_classes is None or len(raw_classes) == 0:
        raise ValueError("File classifier .joblib thiếu danh sách 'classes'.")
    classes = [str(c) for c in raw_classes]

    feature_config = (
        bundle.get("feature_config")
        if isinstance(bundle.get("feature_config"), dict)
        else {}
    )
    recipe = bundle.get("best_feature_recipe", "enhanced")
    kind = bundle.get("best_model_kind", "linear")
    c_val = bundle.get("best_C", "?")
    hsv_w = bundle.get("best_hsv_weight", "?")
    val_acc = bundle.get("validation_accuracy")
    val_text = f" | Val acc: `{val_acc:.2%}`" if isinstance(val_acc, (int, float)) else ""

    status = (
        f"Classifier `{classifier_choice}` (`{recipe}`, `{kind}`, "
        f"`C={c_val}`, `HSV={hsv_w}`, `{len(classes)}` lớp{val_text})"
    )

    _HOG_CLF_CACHE.update(
        {
            "path": str(clf_path),
            "mtime": mtime,
            "pipeline": pipeline,
            "classes": classes,
            "feature_config": feature_config,
            "status": status,
        }
    )
    return pipeline, classes, feature_config, status


def load_hog_localizer(localizer_choice: str | None) -> tuple[HogFlagLocalizer, str]:
    """Nạp model định vị HOG + HSV đã chốt."""
    if not localizer_choice:
        raise FileNotFoundError(
            "Chưa tìm thấy model định vị `app/models/flag_localizer.joblib`."
        )

    loc_path = _resolve_model_choice(localizer_choice)
    if loc_path is None:
        raise FileNotFoundError(f"Không tìm thấy file bộ định vị HOG+HSV: {localizer_choice}")

    mtime = loc_path.stat().st_mtime
    if (
        _HOG_LOC_CACHE["localizer"] is not None
        and _HOG_LOC_CACHE["path"] == str(loc_path)
        and _HOG_LOC_CACHE["mtime"] == mtime
    ):
        return _HOG_LOC_CACHE["localizer"], _HOG_LOC_CACHE["status"]

    main_mod = sys.modules.get("__main__")
    had_attr = main_mod is not None and hasattr(main_mod, "FlagLocalizer")
    prev_attr = getattr(main_mod, "FlagLocalizer", None) if had_attr else None
    try:
        if main_mod is not None:
            setattr(main_mod, "FlagLocalizer", HogFlagLocalizer)
        localizer = joblib.load(loc_path)
    finally:
        if main_mod is not None:
            if had_attr:
                setattr(main_mod, "FlagLocalizer", prev_attr)
            elif hasattr(main_mod, "FlagLocalizer"):
                delattr(main_mod, "FlagLocalizer")

    if isinstance(localizer, dict) and localizer.get('schema') == 'hog_hsv_svm_base_localizer':
        from hog_hsv_svm.features import BaseFlagLocalizer
        localizer = BaseFlagLocalizer(localizer)
    elif isinstance(localizer, dict) and localizer.get('schema') == 'hog_hsv_svm_localizer':
        localizer = localization.FlagLocalizer(localizer)

    if not hasattr(localizer, "detect") or not hasattr(localizer, "score_features"):
        raise ValueError(
            f"File `{localizer_choice}` không phải đối tượng FlagLocalizer hợp lệ."
        )

    summary = getattr(localizer, "training_summary", {}) or {}
    windows_n = summary.get("training_windows", summary.get("rows"))
    win_text = f" (`{windows_n}` windows)" if windows_n else ""
    status = f"Localizer `{localizer_choice}`{win_text}"
    if hasattr(localizer, 'bundle') and localizer.bundle.get('schema') == 'hog_hsv_svm_base_localizer':
        status += ' | HOG + HSV + PCA + SVM RBF'
    elif hasattr(localizer, 'bundle') and localizer.bundle.get('schema') == 'hog_hsv_svm_localizer':
        status += ' | HOG + HSV + PCA + SVM RBF'

    _HOG_LOC_CACHE.update(
        {
            "path": str(loc_path),
            "mtime": mtime,
            "localizer": localizer,
            "status": status,
        }
    )
    return localizer, status


# ==============================================================================
# Phần 4: Tiện ích hình ảnh, bounding box và tra cứu thông tin quốc kỳ
# ==============================================================================


def pixel_box(
    coords: list[float] | tuple[float, ...], size: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Chuyển bbox chuẩn hóa [0, 1] (`xmin, ymin, xmax, ymax`) sang tọa độ pixel ảnh gốc."""
    width, height = size
    xmin, ymin, xmax, ymax = (float(v) for v in coords)
    left = max(0, min(width - 1, math.floor(xmin * width)))
    top = max(0, min(height - 1, math.floor(ymin * height)))
    right = max(left + 1, min(width, math.ceil(xmax * width)))
    bottom = max(top + 1, min(height, math.ceil(ymax * height)))
    return left, top, right, bottom


def norm_box_from_pixels(
    bbox_px: tuple[int, int, int, int], size: tuple[int, int]
) -> list[float]:
    """Quy đổi bbox pixel `(x1, y1, x2, y2)` sang tọa độ chuẩn hóa `[0, 1]`."""
    width, height = size
    x1, y1, x2, y2 = bbox_px
    return [
        max(0.0, min(1.0, x1 / max(width, 1))),
        max(0.0, min(1.0, y1 / max(height, 1))),
        max(0.0, min(1.0, x2 / max(width, 1))),
        max(0.0, min(1.0, y2 / max(height, 1))),
    ]


def compute_iou(
    box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]
) -> float:
    """Tính IoU giữa 2 bounding box pixel."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Tìm font chữ rõ nét hỗ trợ tiếng Việt trên Windows/Linux."""
    candidates = [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for font_path in candidates:
        if Path(font_path).is_file():
            try:
                return ImageFont.truetype(font_path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _draw_bbox_on_image(
    image: Image.Image,
    bbox_px: tuple[int, int, int, int],
    label_text: str,
    box_color: tuple[int, int, int] = (22, 163, 74),
) -> Image.Image:
    """Vẽ khung bounding box và nhãn dự đoán lên bản sao ảnh gốc."""
    annotated = image.copy().convert("RGB")
    draw = ImageDraw.Draw(annotated)
    w, h = annotated.size
    x1, y1, x2, y2 = bbox_px

    rect_x2 = max(x1, x2 - 1)
    rect_y2 = max(y1, y2 - 1)

    box_thickness = max(3, int(round(min(w, h) * 0.006)))
    font_size = max(14, int(round(min(w, h) * 0.032)))
    font = _get_font(font_size)

    outline_color = (255, 255, 255)

    draw.rectangle(
        [
            max(0, x1 - 1),
            max(0, y1 - 1),
            min(w - 1, rect_x2 + 1),
            min(h - 1, rect_y2 + 1),
        ],
        outline=outline_color,
        width=box_thickness + 2,
    )
    draw.rectangle([x1, y1, rect_x2, rect_y2], outline=box_color, width=box_thickness)

    text_bbox = draw.textbbox((0, 0), label_text, font=font)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]
    pad_x, pad_y = 8, 5

    label_x1 = max(0, min(x1, w - text_w - 2 * pad_x))
    if y1 - (text_h + 2 * pad_y) >= 0:
        label_y1 = y1 - (text_h + 2 * pad_y)
    else:
        label_y1 = min(y1, max(0, h - text_h - 2 * pad_y))
    label_x2 = min(w, label_x1 + text_w + 2 * pad_x)
    label_y2 = min(h, label_y1 + text_h + 2 * pad_y)

    draw.rectangle([label_x1, label_y1, label_x2, label_y2], fill=box_color)
    draw.text(
        (label_x1 + pad_x, label_y1 + pad_y - text_bbox[1]),
        label_text,
        fill=(255, 255, 255),
        font=font,
    )
    return annotated


def _load_flag_info() -> dict[str, Any]:
    """Đọc file flag_info.json (trong app/ hoặc fallback sang data/)."""
    for path in (FLAG_INFO_PATH, PROJECT_ROOT / "data" / "flag_info.json"):
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return {
                        str(k).strip().lower(): v
                        for k, v in data.items()
                        if not str(k).startswith("_")
                    }
            except Exception:
                return {}
    return {}


def _get_display_name(cls_name: str, flag_info: dict[str, Any]) -> str:
    """Lấy tên hiển thị tiếng Việt từ flag_info.json nếu có."""
    entry = flag_info.get(cls_name.strip().lower())
    if isinstance(entry, dict):
        name = entry.get("name") or entry.get("country_name") or entry.get("title")
        if isinstance(name, str) and name.strip():
            return name.strip()
    return cls_name


def _find_flag_image_by_class(class_name: str) -> Path | None:
    """Tìm ảnh quốc kỳ chuẩn trong app/flag_images/ theo tên class."""
    if not FLAG_IMAGES_DIR.is_dir():
        return None

    clean = class_name.strip()
    stems = []
    for candidate in (clean, clean.lower(), clean.lower().replace(" ", "_")):
        if candidate and candidate not in stems:
            stems.append(candidate)

    for stem in stems:
        for ext in IMAGE_EXTENSIONS:
            img_path = FLAG_IMAGES_DIR / f"{stem}{ext}"
            if img_path.is_file():
                return img_path

    lower_stems = {s.lower() for s in stems}
    for file_path in sorted(FLAG_IMAGES_DIR.iterdir()):
        if (
            file_path.is_file()
            and file_path.suffix.lower() in IMAGE_EXTENSIONS
            and file_path.stem.lower() in lower_stems
        ):
            return file_path
    return None


def _resolve_flag_reference(
    top_class: str,
    flag_info: dict[str, Any],
) -> tuple[Image.Image | None, str]:
    """Lấy ảnh quốc kỳ chuẩn và thẻ HTML mô tả ý nghĩa biểu tượng cho quốc gia dự đoán."""
    entry = flag_info.get(top_class.strip().lower())
    display_name = _get_display_name(top_class, flag_info)
    meaning_text = ""
    configured_img_path: Path | None = None

    if isinstance(entry, str):
        meaning_text = entry.strip()
    elif isinstance(entry, dict):
        meaning_text = str(
            entry.get("meaning")
            or entry.get("symbolism")
            or entry.get("description")
            or ""
        ).strip()
        raw_img = entry.get("image") or entry.get("image_path") or entry.get("flag_image")
        if isinstance(raw_img, str) and raw_img.strip():
            p = Path(raw_img.strip())
            for candidate in (p if p.is_absolute() else APP_DIR / p, PROJECT_ROOT / p):
                if candidate.is_file():
                    configured_img_path = candidate
                    break

    final_img_path = configured_img_path or _find_flag_image_by_class(top_class)
    ref_image: Image.Image | None = None
    if final_img_path is not None:
        try:
            with Image.open(final_img_path) as img:
                ref_image = img.convert("RGB")
        except Exception:
            ref_image = None

    meaning_html = _render_meaning_html(
        display_name=display_name,
        top_class=top_class,
        meaning_text=meaning_text,
        has_ref_image=ref_image is not None,
    )
    return ref_image, meaning_html


# ==============================================================================
# Phần 5: Tạo HTML hiển thị kết quả
# ==============================================================================


def _render_summary_html(
    *,
    method_label: str = "Phương pháp",
    accent_color: str = "#16a34a",
    badge_bg: str = "rgba(22, 163, 74, 0.12)",
    badge_border: str = "rgba(22, 163, 74, 0.35)",
    top_display: str | None = None,
    top_class: str | None = None,
    badge_title: str = "Độ tin cậy",
    badge_value: str | None = None,
    orig_size: tuple[int, int] | None = None,
    bbox_px: tuple[int, int, int, int] | None = None,
    bbox_norm: list[float] | None = None,
    extra_note: str | None = None,
    elapsed_ms: float | None = None,
    message: str | None = None,
    is_error: bool = False,
) -> str:
    """Tạo thẻ HTML hiển thị kết quả phân loại & bounding box cho từng phương pháp."""
    if message is not None:
        border = "#dc2626" if is_error else accent_color
        title_color = "#dc2626" if is_error else "var(--body-text-color)"
        title = f"{method_label} — Chưa thể chạy dự đoán" if is_error else method_label
        return f"""
        <div class="flag-info-card" style="border-left: 5px solid {border};">
            <div class="flag-card-kicker" style="color: {title_color};">{html.escape(title)}</div>
            <div class="flag-card-body">{html.escape(message)}</div>
        </div>
        """

    assert top_display is not None and top_class is not None
    assert badge_value is not None and orig_size is not None
    assert bbox_px is not None and bbox_norm is not None

    orig_w, orig_h = orig_size
    xmin_px, ymin_px, xmax_px, ymax_px = bbox_px
    xmin_n, ymin_n, xmax_n, ymax_n = bbox_norm
    box_w = max(0, xmax_px - xmin_px)
    box_h = max(0, ymax_px - ymin_px)

    extra_html = (
        f'<div class="flag-metric-sub" style="margin-top: 10px;">{html.escape(extra_note)}</div>'
        if extra_note
        else ""
    )
    time_html = (
        f'<span class="flag-class-pill">{elapsed_ms:.0f} ms</span>'
        if elapsed_ms is not None
        else ""
    )

    return f"""
    <div class="flag-info-card" style="border-top: 4px solid {accent_color};">
        <div class="flag-result-header">
            <div>
                <div class="flag-card-kicker">{html.escape(method_label)}</div>
                <div class="flag-country-title">
                    {html.escape(top_display)}
                    <span class="flag-class-pill">{html.escape(top_class)}</span>
                    {time_html}
                </div>
            </div>
            <div class="flag-confidence-badge" style="background: {badge_bg}; border-color: {badge_border};">
                <span class="flag-confidence-label" style="color: {accent_color};">{html.escape(badge_title)}</span>
                <span class="flag-confidence-value" style="color: {accent_color};">{html.escape(badge_value)}</span>
            </div>
        </div>

        <div class="flag-metrics-grid">
            <div class="flag-metric-box">
                <div class="flag-metric-label">Bounding Box (pixel — ảnh gốc {orig_w} × {orig_h})</div>
                <div class="flag-metric-value">
                    xmin={xmin_px}, ymin={ymin_px}, xmax={xmax_px}, ymax={ymax_px}
                </div>
                <div class="flag-metric-sub">Kích thước khung: {box_w} px × {box_h} px</div>
            </div>
            <div class="flag-metric-box">
                <div class="flag-metric-label">Bounding Box chuẩn hóa [0, 1]</div>
                <div class="flag-metric-value">
                    ({xmin_n:.4f}, {ymin_n:.4f}, {xmax_n:.4f}, {ymax_n:.4f})
                </div>
                <div class="flag-metric-sub">Thứ tự tọa độ: (xmin, ymin, xmax, ymax)</div>
            </div>
        </div>
        {extra_html}
    </div>
    """


def _render_meaning_html(
    *,
    display_name: str | None = None,
    top_class: str | None = None,
    meaning_text: str | None = None,
    has_ref_image: bool = True,
    placeholder: str | None = None,
) -> str:
    """Tạo thẻ HTML hiển thị ý nghĩa biểu tượng quốc kỳ."""
    if placeholder is not None:
        return f"""
        <div class="flag-meaning-card">
            <div class="flag-card-kicker">Ý nghĩa biểu tượng</div>
            <div class="flag-meaning-body">{html.escape(placeholder)}</div>
        </div>
        """

    assert display_name is not None and top_class is not None

    if meaning_text:
        body_html = f'<div class="flag-meaning-body">{html.escape(meaning_text)}</div>'
    else:
        body_html = (
            '<div class="flag-meaning-body flag-muted">'
            f'Chưa có mô tả ý nghĩa cho lớp <code>{html.escape(top_class)}</code>. '
            f'Bạn có thể thêm mục <code>"{html.escape(top_class)}"</code> vào file '
            f'<code>{html.escape(FLAG_INFO_PATH.name)}</code>.'
            "</div>"
        )

    note_html = ""
    if not has_ref_image:
        expected_path = FLAG_IMAGES_DIR / f"{top_class}.png"
        note_html = (
            '<div class="flag-note-box">'
            f'<strong>Chưa có ảnh quốc kỳ chuẩn cho <code>{html.escape(top_class)}</code>:</strong> '
            f'Hãy đặt ảnh vào <code>{html.escape(str(expected_path))}</code> '
            f'hoặc khai báo trường <code>"image"</code> trong <code>{html.escape(FLAG_INFO_PATH.name)}</code>.'
            "</div>"
        )

    return f"""
    <div class="flag-meaning-card">
        <div class="flag-card-kicker">Ý nghĩa biểu tượng quốc kỳ</div>
        <div class="flag-meaning-title">
            {html.escape(display_name)}
            <span class="flag-class-pill">{html.escape(top_class)}</span>
        </div>
        {body_html}
        {note_html}
    </div>
    """


def _render_comparison_html(
    resnet_res: dict[str, Any] | None = None,
    hog_res: dict[str, Any] | None = None,
    placeholder: str | None = None,
) -> str:
    """Hiển thị thanh so sánh nhanh kết quả giữa ResNet-18 và HOG+HSV+SVM."""
    if placeholder is not None:
        return f"""
        <div class="flag-compare-banner">
            <div class="flag-card-kicker">Đối chiếu kết quả 2 phương pháp</div>
            <div class="flag-card-body">{html.escape(placeholder)}</div>
        </div>
        """

    if resnet_res is None:
        r_text = "Chưa chạy (chọn ResNet-18 rồi bấm Chạy)"
        r_ok = False
    else:
        r_ok = resnet_res.get("ok", False)
        r_text = (
            f"{resnet_res['top_display']} ({resnet_res['top_pct']:.2f}%)"
            if r_ok
            else "Chưa chạy được"
        )

    if hog_res is None:
        h_text = "Chưa chạy (chọn HOG + HSV + SVM rồi bấm Chạy)"
        h_ok = False
        h_detected = False
    else:
        h_ok = hog_res.get("ok", False)
        h_detected = hog_res.get("detected", False)
        if not h_ok:
            h_text = "Chưa chạy được"
        elif not h_detected:
            h_text = (
                f"Không phát hiện cờ (điểm định vị {hog_res['loc_score']:.3f} "
                f"< {LOC_CONFIG['min_score']:.2f})"
            )
        else:
            loc_score = hog_res.get("loc_score")
            loc_text = f"Loc {loc_score:.3f}" if loc_score is not None else "Không dùng Loc"
            h_text = (
                f"{hog_res['top_display']} (SVM {hog_res['top_svm_score']:+.3f} | {loc_text})"
            )

    agreement = "Chờ chạy thêm phương pháp còn lại để đối chiếu"
    agree_color = "var(--body-text-color-subdued)"
    iou_text = "—"

    if r_ok and h_ok and h_detected:
        same_country = (
            resnet_res["top_class"].strip().lower()
            == hog_res["top_class"].strip().lower()
        )
        agreement = "Cùng dự đoán 1 quốc gia" if same_country else "Dự đoán khác quốc gia"
        agree_color = "#16a34a" if same_country else "#d97706"
        iou_val = compute_iou(resnet_res["bbox_px"], hog_res["bbox_px"])
        iou_text = f"{iou_val:.3f} ({iou_val * 100:.1f}%)"
    elif r_ok and h_ok and not h_detected:
        agreement = "HOG+HSV+SVM không tìm thấy vùng cờ đạt ngưỡng"
        agree_color = "#d97706"

    return f"""
    <div class="flag-compare-banner">
        <div class="flag-compare-grid">
            <div class="flag-compare-item">
                <span class="flag-compare-dot" style="background:#16a34a;"></span>
                <strong>ResNet-18:</strong> {html.escape(r_text)}
            </div>
            <div class="flag-compare-item">
                <span class="flag-compare-dot" style="background:#2563eb;"></span>
                <strong>HOG + HSV + SVM:</strong> {html.escape(h_text)}
            </div>
            <div class="flag-compare-item">
                <strong>Đối chiếu nhãn:</strong>
                <span style="color:{agree_color}; font-weight:700;">{html.escape(agreement)}</span>
            </div>
            <div class="flag-compare-item">
                <strong>IoU giữa 2 BBox:</strong> <code>{html.escape(iou_text)}</code>
            </div>
        </div>
    </div>
    """


# ==============================================================================
# Phần 6: Suy luận từng phương pháp và hàm tổng hợp cho Gradio
# ==============================================================================


def _run_resnet_inference(
    rgb_image: Image.Image,
    flag_info: dict[str, Any],
    weight_choice: str | None,
) -> dict[str, Any]:
    """Chạy suy luận ResNet-18 và trả về dictionary kết quả chuẩn hóa cho UI."""
    try:
        model, classes, transform, device, status = load_resnet_model(weight_choice)
    except Exception as exc:
        return {
            "ok": False,
            "status": f"**ResNet-18:** Lỗi nạp mô hình ({exc})",
            "image": rgb_image,
            "summary_html": _render_summary_html(
                method_label="Phương pháp 1: ResNet-18",
                accent_color="#16a34a",
                message=f"Chi tiết lỗi: {exc}. Hãy kiểm tra lại file trọng số (.pth/.pt).",
                is_error=True,
            ),
            "ref_img": None,
            "meaning_html": _render_meaning_html(
                placeholder="Chưa có thông tin ý nghĩa do chưa nạp được mô hình ResNet-18."
            ),
            "label_dict": {},
            "table_rows": [],
        }

    t0 = time.perf_counter()
    orig_w, orig_h = rgb_image.size
    input_tensor = transform(rgb_image).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits, boxes = model(input_tensor)
        probs = logits[0].softmax(dim=0).cpu().tolist()
        bbox_norm = [float(v) for v in boxes[0].cpu().tolist()]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    bbox_px = pixel_box(bbox_norm, (orig_w, orig_h))
    ranked = sorted(zip(classes, probs), key=lambda item: item[1], reverse=True)
    top_class, top_prob = ranked[0]
    top_pct = top_prob * 100.0
    top_display = _get_display_name(top_class, flag_info)

    annotated_img = _draw_bbox_on_image(
        rgb_image,
        bbox_px,
        f"ResNet-18: {top_display} ({top_pct:.2f}%)",
        box_color=(22, 163, 74),
    )
    summary_html = _render_summary_html(
        method_label="Phương pháp 1: ResNet-18 (FlagLocalizer)",
        accent_color="#16a34a",
        badge_bg="rgba(22, 163, 74, 0.12)",
        badge_border="rgba(22, 163, 74, 0.35)",
        top_display=top_display,
        top_class=top_class,
        badge_title="Độ tin cậy (Softmax)",
        badge_value=f"{top_pct:.2f}%",
        orig_size=(orig_w, orig_h),
        bbox_px=bbox_px,
        bbox_norm=bbox_norm,
        elapsed_ms=elapsed_ms,
    )
    ref_img, meaning_html = _resolve_flag_reference(top_class, flag_info)

    label_dict = {
        _get_display_name(cls_name, flag_info): float(prob)
        for cls_name, prob in ranked
    }
    table_rows = [
        [
            idx + 1,
            _get_display_name(cls_name, flag_info),
            cls_name,
            round(prob * 100.0, 2),
        ]
        for idx, (cls_name, prob) in enumerate(ranked)
    ]

    return {
        "ok": True,
        "status": status,
        "image": annotated_img,
        "summary_html": summary_html,
        "ref_img": ref_img,
        "meaning_html": meaning_html,
        "label_dict": label_dict,
        "table_rows": table_rows,
        "top_class": top_class,
        "top_display": top_display,
        "top_pct": top_pct,
        "bbox_px": bbox_px,
    }


def rank_svm_predictions(pipeline: Any, features: np.ndarray) -> list[tuple[str, float, float]]:
    """Giữ nhãn predict của SVM; Softmax chỉ là điểm tương đối, không phải xác suất."""
    classes = [str(c) for c in pipeline.classes_]
    predicted = str(pipeline.predict(features)[0])
    scores = np.asarray(pipeline.decision_function(features), dtype=np.float64).ravel()
    if len(classes) == 2 and scores.size == 1:
        # Binary decision_function is positive for classes_[1].
        scores = np.array([-scores[0], scores[0]])
    if scores.size != len(classes) or not np.isfinite(scores).all():
        raise ValueError("Điểm SVM không hợp lệ hoặc không khớp số lớp của model.")
    if predicted not in classes:
        raise ValueError("Nhãn dự đoán không có trong danh sách lớp của model.")
    exp_scores = np.exp(scores - scores.max())
    relative_scores = exp_scores / exp_scores.sum()
    return sorted(
        zip(classes, relative_scores.tolist(), scores.tolist()),
        key=lambda row: (row[0] == predicted, row[2]),
        reverse=True,
    )


def _run_hog_inference(
    rgb_image: Image.Image,
    flag_info: dict[str, Any],
    classifier_choice: str | None,
    localizer_choice: str | None,
    input_mode: str = HOG_INPUT_SCENE,
) -> dict[str, Any]:
    """Trả lỗi có thể đọc được trên UI cả khi suy luận thất bại sau lúc nạp model."""
    try:
        return _run_hog_inference_impl(
            rgb_image, flag_info, classifier_choice, localizer_choice, input_mode
        )
    except Exception as exc:
        return {
            "ok": False, "detected": False, "image": rgb_image,
            "status": f"**HOG + HSV + SVM:** Lỗi xử lý ảnh ({exc})",
            "summary_html": _render_summary_html(
                method_label="Phương pháp 2: HOG + HSV + SVM",
                message=f"Không xử lý được ảnh: {exc}", is_error=True,
            ),
            "ref_img": None, "crop_image": None,
            "meaning_html": _render_meaning_html(placeholder="Chưa có kết quả."),
            "label_dict": {}, "table_rows": [],
        }


def _run_hog_inference_impl(
    rgb_image: Image.Image,
    flag_info: dict[str, Any],
    classifier_choice: str | None,
    localizer_choice: str | None,
    input_mode: str = HOG_INPUT_SCENE,
) -> dict[str, Any]:
    """Chạy suy luận HOG + HSV + SVM (định vị + phân loại) và trả về dictionary kết quả."""
    try:
        if input_mode not in (HOG_INPUT_SCENE, HOG_INPUT_CROPPED):
            raise ValueError("Hãy chọn loại ảnh đầu vào cho HOG + HSV + SVM.")
        pipeline, classes, feature_cfg, clf_status = load_hog_classifier(classifier_choice)
        localizer = None
        loc_status = "Phân loại trực tiếp ảnh đã cắt; không chạy bộ định vị."
        if input_mode == HOG_INPUT_SCENE:
            localizer, loc_status = load_hog_localizer(localizer_choice)
        status = f"**HOG + HSV + SVM:** đã nạp {clf_status} | {loc_status}"
    except Exception as exc:
        return {
            "ok": False,
            "detected": False,
            "status": f"**HOG + HSV + SVM:** Lỗi nạp mô hình ({exc})",
            "image": rgb_image,
            "summary_html": _render_summary_html(
                method_label="Phương pháp 2: HOG + HSV + SVM",
                accent_color="#2563eb",
                message=f"Chi tiết lỗi: {exc}. Hãy kiểm tra hai file model trong `app/models/`.",
                is_error=True,
            ),
            "ref_img": None,
            "meaning_html": _render_meaning_html(
                placeholder="Chưa có thông tin ý nghĩa do chưa nạp được mô hình HOG + HSV + SVM."
            ),
            "label_dict": {},
            "table_rows": [],
        }

    t0 = time.perf_counter()
    orig_w, orig_h = rgb_image.size
    image_bgr = cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2BGR)
    if min(orig_w, orig_h) < 8:
        raise ValueError("Ảnh quá nhỏ; chiều rộng và chiều cao phải từ 8 pixel trở lên.")
    loc_result = (
        localizer.detect(image_bgr) if localizer is not None else
        {"bbox": [0, 0, orig_w, orig_h], "localization_score": None, "detected": True}
    )
    loc_ms = (time.perf_counter() - t0) * 1000.0

    bbox_px = _clip_box(loc_result["bbox"], orig_w, orig_h)
    bbox_norm = norm_box_from_pixels(bbox_px, (orig_w, orig_h))
    loc_score = (
        float(loc_result["localization_score"])
        if loc_result["localization_score"] is not None else None
    )
    detected = bool(loc_result["detected"])

    if not detected:
        rejection_reason = loc_result.get('rejection_reason') or (
            f"Không phát hiện được quốc kỳ vượt ngưỡng định vị "
            f"(điểm định vị cao nhất: {loc_score:.3f} < {LOC_CONFIG['min_score']:.2f})."
        )
        return {
            "ok": True,
            "detected": False,
            "loc_score": loc_score,
            "status": status,
            "image": rgb_image.copy(),
            "summary_html": _render_summary_html(
                method_label="Phương pháp 2: HOG + HSV + SVM",
                accent_color="#2563eb",
                message=(
                    f"{rejection_reason} "
                    f"Ứng viên tốt nhất ở pixel {bbox_px} — không ép chọn vùng nền. "
                    f"Thời gian định vị: {loc_ms:.0f} ms."
                ),
                is_error=False,
            ),
            "ref_img": None,
            "meaning_html": _render_meaning_html(
                placeholder="Không có quốc gia được phân loại vì chưa có vùng cờ được chấp nhận."
            ),
            "label_dict": {},
            "table_rows": [],
        }

    x1, y1, x2, y2 = bbox_px
    crop_bgr = image_bgr[y1:y2, x1:x2]
    if crop_bgr.size == 0:
        return {
            "ok": False,
            "detected": False,
            "status": status,
            "image": rgb_image.copy(),
            "summary_html": _render_summary_html(
                method_label="Phương pháp 2: HOG + HSV + SVM",
                accent_color="#2563eb",
                message="Vùng cắt từ bounding box định vị bị rỗng.",
                is_error=True,
            ),
            "ref_img": None,
            "meaning_html": _render_meaning_html(
                placeholder="Không có thông tin ý nghĩa do vùng cắt rỗng."
            ),
            "label_dict": {},
            "table_rows": [],
        }

    t_clf = time.perf_counter()
    feat_vec = extract_hog_hsv_features(crop_bgr, feature_cfg).reshape(1, -1)
    if not np.isfinite(feat_vec).all():
        raise ValueError("Đặc trưng ảnh có giá trị không hợp lệ.")
    ranked = rank_svm_predictions(pipeline, feat_vec)
    full_frame_class = None
    crop_note = ""
    if localizer is not None and bbox_px != (0, 0, orig_w, orig_h):
        full_features = extract_hog_hsv_features(image_bgr, feature_cfg).reshape(1, -1)
        full_frame_class = str(pipeline.predict(full_features)[0])
        if full_frame_class != ranked[0][0]:
            crop_note = (
                f" Cần kiểm tra vùng cắt: phân loại vùng cắt là "
                f"{_get_display_name(ranked[0][0], flag_info)}, còn toàn ảnh là "
                f"{_get_display_name(full_frame_class, flag_info)}. "
                "Nếu ảnh chỉ có lá cờ đã cắt sát mép, hãy chọn chế độ phân loại trực tiếp. "
                "Hai kết quả khác nhau không đủ để tự kết luận kết quả nào đúng."
            )

    clf_ms = (time.perf_counter() - t_clf) * 1000.0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    top_class, top_prob, top_svm_score = ranked[0]
    top_pct = top_prob * 100.0
    top_display = _get_display_name(top_class, flag_info)
    loc_text = f"Loc {loc_score:.3f}" if loc_score is not None else "Không dùng Loc"
    margin_gap = ranked[0][2] - ranked[1][2] if len(ranked) > 1 else 0.0
    ambiguity_note = (
        f" Lớp đứng thứ hai: {_get_display_name(ranked[1][0], flag_info)}."
        if len(ranked) > 1 else ""
    )

    annotated_img = _draw_bbox_on_image(
        rgb_image,
        bbox_px,
        f"HOG+SVM: {top_display} (SVM {top_svm_score:+.3f})",
        box_color=(37, 99, 235),
    )
    summary_html = _render_summary_html(
        method_label="Phương pháp 2: HOG + HSV + SVM",
        accent_color="#2563eb",
        badge_bg="rgba(37, 99, 235, 0.12)",
        badge_border="rgba(37, 99, 235, 0.35)",
        top_display=top_display,
        top_class=top_class,
        badge_title="Điểm SVM / định vị",
        badge_value=f"{top_svm_score:+.3f} | {loc_text}",
        orig_size=(orig_w, orig_h),
        bbox_px=bbox_px,
        bbox_norm=bbox_norm,
        extra_note=(
            f"Thời gian xử lý: Định vị {loc_ms:.0f} ms + Phân loại {clf_ms:.0f} ms | "
            f"Điểm SVM = {top_svm_score:+.3f} | "
            f"{loc_text}. Chênh lệch điểm hai lớp đầu = {margin_gap:.3f}. "
            "Softmax chỉ là điểm quy đổi giữa các lớp, không phải xác suất đúng hay accuracy. "
            "Model luôn chọn trong 11 quốc gia đã học; chưa có lớp 'không phải cờ'."
            f"{ambiguity_note}"
            f"{crop_note}"
        ),
        elapsed_ms=elapsed_ms,
    )
    ref_img, meaning_html = _resolve_flag_reference(top_class, flag_info)

    label_dict = {
        _get_display_name(cls_name, flag_info): float(prob)
        for cls_name, prob, _ in ranked
    }
    table_rows = [
        [
            idx + 1,
            _get_display_name(cls_name, flag_info),
            cls_name,
            round(svm_score, 3),
            round(prob * 100.0, 2),
        ]
        for idx, (cls_name, prob, svm_score) in enumerate(ranked)
    ]

    return {
        "ok": True,
        "detected": True,
        "loc_score": loc_score,
        "input_mode": input_mode,
        "top_svm_score": top_svm_score,
        "margin_gap": margin_gap,
        "full_frame_class": full_frame_class,
        "crop_image": Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)),
        "status": status,
        "image": annotated_img,
        "summary_html": summary_html,
        "ref_img": ref_img,
        "meaning_html": meaning_html,
        "label_dict": label_dict,
        "table_rows": table_rows,
        "top_class": top_class,
        "top_display": top_display,
        "top_pct": top_pct,
        "bbox_px": bbox_px,
    }


METHOD_RESNET = "ResNet-18 (FlagLocalizer)"
METHOD_HOG = "HOG + HSV + SVM"


def _get_initial_status(
    selected_method: str,
    resnet_choice: str | None,
    hog_clf_choice: str | None,
    hog_loc_choice: str | None,
    hog_input_mode: str = HOG_INPUT_SCENE,
) -> str:
    if selected_method == METHOD_RESNET:
        if resnet_choice:
            return f"Đang chọn **{METHOD_RESNET}** | Trọng số: `{resnet_choice}`"
        return (
            f"Đang chọn **{METHOD_RESNET}** | Chưa tìm thấy file `.pth`/`.pt` trong "
            f"`{APP_DIR}` hoặc `{PROJECT_ROOT / 'checkpoints'}`."
        )

    if hog_clf_choice and hog_input_mode == HOG_INPUT_CROPPED:
        return (
            f"Đang chọn **{METHOD_HOG}** | Classifier: `{hog_clf_choice}` | "
            "Ảnh đã cắt sát lá cờ; không cần bộ định vị."
        )
    if hog_clf_choice and hog_loc_choice:
        return (
            f"Đang chọn **{METHOD_HOG}** | Classifier: `{hog_clf_choice}` | "
            f"Localizer: `{hog_loc_choice}`"
        )
    missing = []
    if not hog_clf_choice:
        missing.append("`models/flag_classifier.joblib`")
    if not hog_loc_choice:
        if hog_input_mode != HOG_INPUT_CROPPED:
            missing.append("`models/flag_localizer.joblib`")
    return f"Đang chọn **{METHOD_HOG}** | Thiếu {', '.join(missing)}."


def _compact_compare_entry(res: dict[str, Any]) -> dict[str, Any]:
    """Lưu thông tin gọn nhẹ vào gr.State để phục vụ thanh đối chiếu 2 phương pháp."""
    keys = (
        "ok",
        "detected",
        "loc_score",
        "top_class",
        "top_display",
        "top_pct",
        "top_svm_score",
        "input_mode",
        "bbox_px",
    )
    return {k: res[k] for k in keys if k in res}


def _empty_resnet_outputs() -> tuple[Any, ...]:
    return (
        None,
        _render_summary_html(
            method_label="Phương pháp 1: ResNet-18 (FlagLocalizer)",
            accent_color="#16a34a",
            message="Kết quả phân loại và định vị của ResNet-18 sẽ hiển thị tại đây.",
        ),
        None,
        _render_meaning_html(
            placeholder="Ý nghĩa quốc kỳ dự đoán bởi ResNet-18."
        ),
        {},
        [],
    )


def _empty_hog_outputs() -> tuple[Any, ...]:
    return (
        None,
        _render_summary_html(
            method_label="Phương pháp 2: HOG + HSV + SVM",
            accent_color="#2563eb",
            message="Kết quả phân loại và định vị của HOG + HSV + SVM sẽ hiển thị tại đây.",
        ),
        None,
        _render_meaning_html(
            placeholder="Ý nghĩa quốc kỳ dự đoán bởi HOG + HSV + SVM."
        ),
        {},
        [],
    )


def _skip_column_outputs() -> tuple[Any, ...]:
    return tuple(gr.skip() for _ in range(6))


def prepare_input_image(image: Image.Image) -> Image.Image:
    """Hiển thị đúng hướng EXIF và ghép ảnh trong suốt lên nền trắng."""
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")


def run_selected_method(
    selected_method: str,
    image: Image.Image | None,
    resnet_choice: str | None,
    hog_clf_choice: str | None,
    hog_loc_choice: str | None,
    compare_state: dict[str, Any] | None,
    hog_input_mode: str = HOG_INPUT_SCENE,
    *,
    reset_other: bool = False,
) -> tuple[Any, ...]:
    """Chỉ chạy suy luận cho phương pháp đang chọn (không chạy cả 2 cùng lúc)."""
    state = dict(compare_state or {"resnet": None, "hog": None})

    if image is None:
        empty_state = {"resnet": None, "hog": None}
        return (
            _render_comparison_html(
                placeholder="Tải lên 1 hình ảnh, chọn mô hình và bấm chạy để xem kết quả."
            ),
            *_empty_resnet_outputs(),
            *_empty_hog_outputs(),
            _get_initial_status(
                selected_method, resnet_choice, hog_clf_choice, hog_loc_choice, hog_input_mode
            ),
            empty_state,
            None,
        )

    rgb_image = prepare_input_image(image)
    image_key = hashlib.sha256(
        str(rgb_image.size).encode("ascii") + rgb_image.tobytes()
    ).hexdigest()
    if reset_other or state.get("image_key") != image_key:
        reset_other = True
        state = {"resnet": None, "hog": None}
    state["image_key"] = image_key
    flag_info = _load_flag_info()

    if selected_method == METHOD_RESNET:
        resnet_res = _run_resnet_inference(rgb_image, flag_info, resnet_choice)
        state["resnet"] = _compact_compare_entry(resnet_res)
        resnet_cols = (
            resnet_res["image"],
            resnet_res["summary_html"],
            resnet_res["ref_img"],
            resnet_res["meaning_html"],
            resnet_res["label_dict"],
            resnet_res["table_rows"],
        )
        hog_cols = _empty_hog_outputs() if reset_other else _skip_column_outputs()
        status_text = resnet_res["status"]
        crop_preview = None if reset_other else gr.skip()
    else:
        hog_res = _run_hog_inference(
            rgb_image, flag_info, hog_clf_choice, hog_loc_choice, hog_input_mode
        )
        state["hog"] = _compact_compare_entry(hog_res)
        resnet_cols = _empty_resnet_outputs() if reset_other else _skip_column_outputs()
        hog_cols = (
            hog_res["image"],
            hog_res["summary_html"],
            hog_res["ref_img"],
            hog_res["meaning_html"],
            hog_res["label_dict"],
            hog_res["table_rows"],
        )
        status_text = hog_res["status"]
        crop_preview = hog_res.get("crop_image")

    comparison_html = _render_comparison_html(
        resnet_res=state.get("resnet"),
        hog_res=state.get("hog"),
    )

    return (
        comparison_html,
        *resnet_cols,
        *hog_cols,
        status_text,
        state,
        crop_preview,
    )


def on_new_image_upload(
    selected_method: str,
    image: Image.Image | None,
    resnet_choice: str | None,
    hog_clf_choice: str | None,
    hog_loc_choice: str | None,
    compare_state: dict[str, Any] | None,
    hog_input_mode: str = HOG_INPUT_SCENE,
) -> tuple[Any, ...]:
    """Khi tải/dán ảnh mới: xóa kết quả ảnh cũ của nhánh kia và chỉ chạy mô hình đang chọn."""
    return run_selected_method(
        selected_method,
        image,
        resnet_choice,
        hog_clf_choice,
        hog_loc_choice,
        compare_state,
        hog_input_mode,
        reset_other=True,
    )


def on_method_change(
    selected_method: str,
    resnet_choice: str | None,
    hog_clf_choice: str | None,
    hog_loc_choice: str | None,
    hog_input_mode: str = HOG_INPUT_SCENE,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str]:
    """Chuyển đổi hiển thị cấu hình trọng số theo mô hình đang chọn."""
    is_resnet = selected_method == METHOD_RESNET
    return (
        gr.update(visible=is_resnet),
        gr.update(visible=not is_resnet),
        gr.update(visible=not is_resnet),
        _get_initial_status(
            selected_method, resnet_choice, hog_clf_choice, hog_loc_choice, hog_input_mode
        ),
    )


def refresh_all_weights(
    selected_method: str,
    cur_resnet: str | None,
    cur_hog_clf: str | None,
    cur_hog_loc: str | None,
    hog_input_mode: str = HOG_INPUT_SCENE,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str]:
    """Quét lại danh sách tất cả file trọng số của cả 2 phương pháp."""
    resnet_files = find_resnet_weight_files()
    clf_files = find_hog_classifier_files()
    loc_files = find_hog_localizer_files()

    new_resnet = (
        cur_resnet
        if cur_resnet in resnet_files
        else (resnet_files[0] if resnet_files else None)
    )
    new_clf = (
        cur_hog_clf if cur_hog_clf in clf_files else (clf_files[0] if clf_files else None)
    )
    new_loc = (
        cur_hog_loc if cur_hog_loc in loc_files else (loc_files[0] if loc_files else None)
    )

    return (
        gr.update(choices=resnet_files, value=new_resnet),
        gr.update(choices=clf_files, value=new_clf),
        gr.update(choices=loc_files, value=new_loc),
        _get_initial_status(selected_method, new_resnet, new_clf, new_loc, hog_input_mode),
    )


# ==============================================================================
# Phần 7: Giao diện Gradio
# ==============================================================================


CUSTOM_CSS = """
.flag-app-header h1 {
    font-size: 2rem !important;
    line-height: 1.25 !important;
    margin-bottom: 0.35rem !important;
}
.flag-app-header p {
    font-size: 1.05rem !important;
    line-height: 1.6 !important;
}
.flag-status-bar p {
    font-size: 0.98rem !important;
    line-height: 1.5 !important;
}
.flag-compare-banner {
    background: var(--background-fill-secondary);
    border: 1px solid var(--border-color-primary);
    border-radius: 14px;
    padding: 16px 20px;
    color: var(--body-text-color);
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04);
}
.flag-compare-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    font-size: 1.04rem;
    line-height: 1.5;
}
.flag-compare-item {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
}
.flag-compare-dot {
    width: 10px;
    height: 10px;
    border-radius: 999px;
    display: inline-block;
    flex-shrink: 0;
}
.flag-method-col {
    border: 1px solid var(--border-color-primary);
    border-radius: 16px;
    padding: 14px !important;
    background: var(--background-fill-primary);
}
.flag-info-card,
.flag-meaning-card {
    background: var(--background-fill-secondary);
    border: 1px solid var(--border-color-primary);
    border-radius: 14px;
    padding: 18px 20px;
    color: var(--body-text-color);
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
}
.flag-card-kicker {
    font-size: 0.9rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--body-text-color-subdued);
    margin-bottom: 6px;
}
.flag-result-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding-bottom: 14px;
    border-bottom: 1px solid var(--border-color-primary);
    margin-bottom: 14px;
}
.flag-country-title {
    font-size: 1.65rem;
    font-weight: 800;
    line-height: 1.25;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
}
.flag-class-pill {
    font-size: 0.9rem;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
    background: var(--background-fill-primary);
    border: 1px solid var(--border-color-primary);
    color: var(--body-text-color-subdued);
}
.flag-confidence-badge {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    border: 1px solid rgba(22, 163, 74, 0.35);
    border-radius: 12px;
    padding: 8px 14px;
}
.flag-confidence-label {
    font-size: 0.82rem;
    font-weight: 600;
}
.flag-confidence-value {
    font-size: 1.45rem;
    font-weight: 800;
    line-height: 1.2;
}
.flag-metrics-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 10px;
}
.flag-metric-box {
    background: var(--background-fill-primary);
    border: 1px solid var(--border-color-primary);
    border-radius: 10px;
    padding: 10px 12px;
}
.flag-metric-label {
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--body-text-color-subdued);
    margin-bottom: 4px;
}
.flag-metric-value {
    font-size: 1.02rem;
    font-weight: 700;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    line-height: 1.45;
    word-break: break-word;
}
.flag-metric-sub {
    font-size: 0.9rem;
    color: var(--body-text-color-subdued);
    margin-top: 4px;
}
.flag-card-body {
    font-size: 1.06rem;
    line-height: 1.6;
}
.flag-meaning-title {
    font-size: 1.45rem;
    font-weight: 800;
    line-height: 1.3;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-bottom: 10px;
}
.flag-meaning-body {
    font-size: 1.08rem;
    line-height: 1.7;
    color: var(--body-text-color);
}
.flag-muted {
    color: var(--body-text-color-subdued);
}
.flag-note-box {
    margin-top: 12px;
    padding: 10px 12px;
    border-radius: 10px;
    background: var(--background-fill-primary);
    border: 1px dashed var(--border-color-primary);
    font-size: 0.95rem;
    line-height: 1.5;
}
.flag-prob-panel table,
.flag-prob-panel th,
.flag-prob-panel td {
    font-size: 0.96rem !important;
}
"""


def build_ui() -> gr.Blocks:
    """Xây dựng giao diện Gradio cho phép chọn mô hình để chạy và đối chiếu 2 phương pháp."""
    init_resnet = find_resnet_weight_files()
    init_hog_clf = find_hog_classifier_files()
    init_hog_loc = find_hog_localizer_files()

    resnet_val = init_resnet[0] if init_resnet else None
    hog_clf_val = init_hog_clf[0] if init_hog_clf else None
    hog_loc_val = init_hog_loc[0] if init_hog_loc else None

    with gr.Blocks(
        title="Demo Phân loại & Định vị Quốc kỳ (ResNet-18 & HOG + HSV + SVM)",
        analytics_enabled=False,
    ) as demo:
        compare_state = gr.State({"resnet": None, "hog": None})

        gr.Markdown(
            "# Phân loại và Định vị Quốc kỳ — ResNet-18 & HOG + HSV + SVM\n"
            "Chọn **1 phương pháp** để chạy trên ảnh tải lên (không chạy cả 2 cùng lúc). "
            "Khi bạn chuyển sang phương pháp còn lại và bấm chạy trên cùng ảnh đó, "
            "kết quả của cả hai phương pháp sẽ hiển thị song song để đối chiếu.",
            elem_classes=["flag-app-header"],
        )

        with gr.Row():
            method_radio = gr.Radio(
                choices=[METHOD_RESNET, METHOD_HOG],
                value=METHOD_RESNET,
                label="Chọn mô hình / phương pháp để chạy",
                scale=3,
            )
            resnet_dropdown = gr.Dropdown(
                choices=init_resnet,
                value=resnet_val,
                label="Trọng số ResNet-18 (.pth / .pt)",
                visible=True,
                scale=4,
            )
            hog_clf_dropdown = gr.Dropdown(
                choices=init_hog_clf,
                value=hog_clf_val,
                label="Phân loại HOG + HSV + SVM (.joblib)",
                visible=False,
                scale=3,
            )
            hog_loc_dropdown = gr.Dropdown(
                choices=init_hog_loc,
                value=hog_loc_val,
                label="Bộ định vị HOG + HSV",
                visible=False,
                scale=3,
            )
            refresh_btn = gr.Button("Làm mới danh sách", scale=1)

        hog_input_mode = gr.Radio(
            choices=[HOG_INPUT_SCENE, HOG_INPUT_CROPPED],
            value=HOG_INPUT_SCENE,
            label="Loại ảnh đầu vào (chỉ áp dụng cho HOG + HSV + SVM)",
        )
        gr.Markdown(
            "**Ảnh chỉ có lá cờ, đã cắt sát mép:** chọn **phân loại trực tiếp** để tránh "
            "bộ định vị cắt mất họa tiết. **Ảnh chụp có nền:** chọn **tự tìm vùng cờ**, "
            "sau đó kiểm tra ảnh vùng cắt bên dưới. Bộ định vị hiện chọn một vùng cờ mỗi ảnh."
        )

        status_box = gr.Markdown(
            value=_get_initial_status(
                METHOD_RESNET, resnet_val, hog_clf_val, hog_loc_val
            ),
            elem_classes=["flag-status-bar"],
        )

        with gr.Row():
            with gr.Column(scale=2):
                image_input = gr.Image(
                    type="pil",
                    label="Tải hoặc dán (Ctrl+V) hình ảnh quốc kỳ vào đây",
                    sources=["upload", "clipboard"],
                )
            with gr.Column(scale=1):
                predict_btn = gr.Button(
                    "Chạy mô hình đã chọn",
                    variant="primary",
                    size="lg",
                )
                comparison_output = gr.HTML(
                    value=_render_comparison_html(
                        placeholder="Kết quả đối chiếu nhanh giữa ResNet-18 và HOG + HSV + SVM sẽ hiển thị tại đây."
                    )
                )

        with gr.Row(equal_height=False):
            # ---------------- Cột 1: ResNet-18 ----------------
            with gr.Column(scale=1, elem_classes=["flag-method-col"]):
                gr.Markdown("## Phương pháp 1: ResNet-18 (`FlagLocalizer`)")
                resnet_image_out = gr.Image(
                    type="pil",
                    label="ResNet-18 — Ảnh kết quả (Bounding Box & Nhãn)",
                )
                resnet_summary_out = gr.HTML(
                    value=_render_summary_html(
                        method_label="Phương pháp 1: ResNet-18 (FlagLocalizer)",
                        accent_color="#16a34a",
                        message="Kết quả phân loại và bounding box của ResNet-18 sẽ hiển thị tại đây.",
                    )
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1):
                        resnet_ref_out = gr.Image(
                            type="pil",
                            label="Quốc kỳ chuẩn (ResNet-18)",
                        )
                    with gr.Column(scale=2):
                        resnet_meaning_out = gr.HTML(
                            value=_render_meaning_html(
                                placeholder="Ý nghĩa quốc kỳ dự đoán bởi ResNet-18."
                            )
                        )
                with gr.Column(elem_classes=["flag-prob-panel"]):
                    resnet_label_out = gr.Label(
                        label="ResNet-18 — Top 5 xác suất cao nhất",
                        num_top_classes=5,
                    )
                    resnet_table_out = gr.Dataframe(
                        headers=[
                            "Hạng",
                            "Quốc gia",
                            "Tên lớp",
                            "Tỉ lệ dự đoán (%)",
                        ],
                        datatype=["number", "str", "str", "number"],
                        label="ResNet-18 — Bảng xác suất chi tiết",
                        interactive=False,
                    )

            # ---------------- Cột 2: HOG + HSV + SVM ----------------
            with gr.Column(scale=1, elem_classes=["flag-method-col"]):
                gr.Markdown("## Phương pháp 2: HOG + HSV + SVM")
                hog_image_out = gr.Image(
                    type="pil",
                    label="HOG + HSV + SVM — Ảnh kết quả (Bounding Box & Nhãn)",
                )
                hog_summary_out = gr.HTML(
                    value=_render_summary_html(
                        method_label="Phương pháp 2: HOG + HSV + SVM",
                        accent_color="#2563eb",
                        message="Kết quả phân loại và bounding box của HOG + HSV + SVM sẽ hiển thị tại đây.",
                    )
                )
                hog_crop_out = gr.Image(
                    type="pil", interactive=False,
                    label="Vùng cờ đã cắt — kiểm tra có đủ lá cờ không",
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1):
                        hog_ref_out = gr.Image(
                            type="pil",
                            label="Quốc kỳ chuẩn (HOG + HSV + SVM)",
                        )
                    with gr.Column(scale=2):
                        hog_meaning_out = gr.HTML(
                            value=_render_meaning_html(
                                placeholder="Ý nghĩa quốc kỳ dự đoán bởi HOG + HSV + SVM."
                            )
                        )
                with gr.Column(elem_classes=["flag-prob-panel"]):
                    hog_label_out = gr.Label(
                        label="HOG + HSV + SVM — Softmax tham khảo, không phải xác suất đúng",
                        num_top_classes=5,
                    )
                    hog_table_out = gr.Dataframe(
                        headers=[
                            "Hạng",
                            "Quốc gia",
                            "Tên lớp",
                            "Điểm SVM",
                            "Softmax tham khảo (%)",
                        ],
                        datatype=["number", "str", "str", "number", "number"],
                        label="HOG + HSV + SVM — Bảng điểm SVM chi tiết",
                        interactive=False,
                    )

        method_radio.change(
            fn=on_method_change,
            inputs=[method_radio, resnet_dropdown, hog_clf_dropdown, hog_loc_dropdown, hog_input_mode],
            outputs=[resnet_dropdown, hog_clf_dropdown, hog_loc_dropdown, status_box],
        )

        for dropdown in (resnet_dropdown, hog_clf_dropdown, hog_loc_dropdown):
            dropdown.change(
                fn=_get_initial_status,
                inputs=[method_radio, resnet_dropdown, hog_clf_dropdown, hog_loc_dropdown, hog_input_mode],
                outputs=[status_box],
            )

        refresh_btn.click(
            fn=refresh_all_weights,
            inputs=[method_radio, resnet_dropdown, hog_clf_dropdown, hog_loc_dropdown, hog_input_mode],
            outputs=[resnet_dropdown, hog_clf_dropdown, hog_loc_dropdown, status_box],
        )

        inputs = [
            method_radio,
            image_input,
            resnet_dropdown,
            hog_clf_dropdown,
            hog_loc_dropdown,
            compare_state,
            hog_input_mode,
        ]
        outputs = [
            comparison_output,
            resnet_image_out,
            resnet_summary_out,
            resnet_ref_out,
            resnet_meaning_out,
            resnet_label_out,
            resnet_table_out,
            hog_image_out,
            hog_summary_out,
            hog_ref_out,
            hog_meaning_out,
            hog_label_out,
            hog_table_out,
            status_box,
            compare_state,
            hog_crop_out,
        ]

        # Serialize inference across upload/click/mode events: shared cached models and
        # the localizer's n_jobs must not be modified concurrently by separate events.
        event_options = dict(concurrency_id="flag-inference", concurrency_limit=1)
        predict_btn.click(fn=run_selected_method, inputs=inputs, outputs=outputs, **event_options)
        image_input.input(fn=on_new_image_upload, inputs=inputs, outputs=outputs, **event_options)
        image_input.clear(fn=on_new_image_upload, inputs=inputs, outputs=outputs, **event_options)
        hog_input_mode.change(fn=run_selected_method, inputs=inputs, outputs=outputs, **event_options)

    return demo.queue(max_size=16)


if __name__ == "__main__":
    print(f"[App] Đang khởi tạo giao diện Gradio (thư mục: {APP_DIR})...", flush=True)
    app = build_ui()
    print("[App] Đang khởi động server Gradio (sẽ tự mở trình duyệt nếu hỗ trợ)...", flush=True)
    app.launch(inbrowser=True, css=CUSTOM_CSS)
