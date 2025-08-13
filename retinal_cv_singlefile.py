"""
Single-file demo: generate synthetic retinal-like images, extract features,
train RandomForest, and predict on a new image with overlay output.
"""
from pathlib import Path
import numpy as np, cv2, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

rng = np.random.default_rng(0)

def synth_image(h=256, w=256, n_blobs=12, noise=10.0, pos_ratio=0.7):
    img = np.zeros((h,w), np.float32)
    mask = np.zeros((h,w), np.uint8)
    for _ in range(n_blobs):
        y = rng.integers(20, h-20); x = rng.integers(20, w-20)
        r = int(rng.integers(5, 18))
        yy, xx = np.ogrid[:h, :w]
        blob = ((yy - y)**2 + (xx - x)**2) <= r*r
        inten = rng.uniform(120, 220)
        img[blob] += inten
        mask[blob] = 255 if rng.random() < pos_ratio else 0
    img += rng.normal(0, noise, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img, mask

def preprocess(gray, blur_ksize=5, clahe_clip=2.0, clahe_grid=8, threshold='otsu', morph_open=3, morph_close=5):
    k = int(blur_ksize) | 1
    blur = cv2.GaussianBlur(gray, (k,k), 0)
    clahe = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(int(clahe_grid), int(clahe_grid)))
    eq = clahe.apply(blur)
    if isinstance(threshold, str) and threshold.lower()=="otsu":
        _, bw = cv2.threshold(eq, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    else:
        _, bw = cv2.threshold(eq, int(threshold), 255, cv2.THRESH_BINARY)
    open_k = int(morph_open) | 1
    close_k = int(morph_close) | 1
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)))
    return eq, bw

def region_features(gray, cnt):
    area = cv2.contourArea(cnt)
    perim = cv2.arcLength(cnt, True)
    x,y,w,h = cv2.boundingRect(cnt)
    rect_area = float(w*h) if w*h>0 else 1.0
    solidity = float(area)/rect_area
    hu = cv2.HuMoments(cv2.moments(cnt)).flatten()
    hu = np.sign(hu) * np.log1p(np.abs(hu))
    mask = np.zeros_like(gray, dtype=np.uint8)
    cv2.drawContours(mask, [cnt], -1, 255, -1)
    pix = gray[mask>0]
    if pix.size==0:
        mean=std=p90=0.0; hist=np.zeros(8, np.float32)
    else:
        mean, std = float(pix.mean()), float(pix.std())
        p90 = float(np.percentile(pix, 90))
        hist = cv2.calcHist([gray],[0],mask,[8],[0,256]).flatten()
        s = hist.sum() if hist.sum()>0 else 1.0
        hist = (hist/s).astype(np.float32)
    return np.concatenate(([area, perim, solidity, mean, std, p90], hu.astype(np.float32), hist))

def extract_from_image(img, mask=None, min_area=30):
    eq, bw = preprocess(img)
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    X=[]; y=[]; meta=[]
    for c in cnts:
        if cv2.contourArea(c) < min_area: continue
        X.append(region_features(img, c))
        if mask is not None:
            region = np.zeros_like(bw)
            cv2.drawContours(region, [c], -1, 255, -1)
            overlap = (region>0) & (mask>0)
            pos_ratio = overlap.sum()/max((region>0).sum(), 1)
            y.append(1 if pos_ratio>=0.3 else 0)
        else:
            y.append(-1)
        x,yb,w,h = cv2.boundingRect(c); meta.append((x,yb,w,h))
    return np.array(X, np.float32), np.array(y, np.int32), meta

def main():
    imgs=[]; masks=[]
    for i in range(12):
        img, m = synth_image(n_blobs=8+i)
        imgs.append(img); masks.append(m)
    feats=[]; labels=[]
    for img, m in zip(imgs, masks):
        X, y, _ = extract_from_image(img, m)
        feats.append(X); labels.append(y)
    import numpy as np
    X = np.vstack(feats); y = np.concatenate(labels)
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=300, random_state=42)
    clf.fit(Xtr, ytr)
    ypred = clf.predict(Xte)
    print("Accuracy:", accuracy_score(yte, ypred))
    print(classification_report(yte, ypred))

    img_new, _ = synth_image(n_blobs=15)
    Xp, _, meta = extract_from_image(img_new, None)
    pred = clf.predict(Xp)
    proba = clf.predict_proba(Xp) if hasattr(clf,'predict_proba') else None
    color = cv2.cvtColor(img_new, cv2.COLOR_GRAY2BGR)
    for i,(x,yb,w,h) in enumerate(meta):
        c = (0,255,0) if int(pred[i])==1 else (0,0,255)
        cv2.rectangle(color, (x,yb), (x+w,yb+h), c, 2)
        txt = f"{int(pred[i])}" + (f"({proba[i,1]:.2f})" if proba is not None else "")
        cv2.putText(color, txt, (x, yb-5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    out_dir = Path("data/processed"); out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "singlefile_overlay.png"), color)
    print("[OK] Wrote overlay to data/processed/singlefile_overlay.png")

if __name__ == "__main__":
    main()
