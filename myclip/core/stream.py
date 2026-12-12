"""Local, clip-level stream layout decisions."""
import re
import numpy as np
from . import faces, ffmpeg


def classify(text, motion, large):
    if large:
        return "talk", "Camera dominates the source"
    game = re.search(r"\b(gameplay|gta|enemy|respawn|reload|lobby|mission|headshot|clutch|loot|ranked|match|valorant|game|kills?|squad|hp|revive)\b|गेम|दुश्मन", text, re.I)
    chat = re.search(r"\b(college|family|school|birthday|relationship|parents|girlfriend|boyfriend|childhood|shaadi|padhai|mummy|papa|storytime)\b|परिवार|शादी|पढ़ाई", text, re.I)
    if not game and len(text.split()) >= 6 and (chat or motion < 5):
        return "talk", "Conversation topic or speech over a mostly still scene"
    return "facecam", "Game cues or uncertain topic; keep gameplay"


def inspect(media, clip, info, cancel, text, manual):
    width = 960
    height = faces._even(width * info.height / info.width)
    detector = faces.Detector(width, height)
    tracks, frames = [], []
    for frac in (.08, .24, .40, .56, .72, .88):
        if cancel.is_set():
            raise faces.Cancelled()
        raw = ffmpeg.raw_frames(media, clip.start + frac * clip.duration, .2, 5,
                                width, height, "bgr24", cancel)
        if not len(raw):
            continue
        frame = np.ascontiguousarray(raw[0])
        frames.append(frame.mean(axis=2).astype(np.uint8))
        for x,y,w,h,_ in detector.detect(frame):
            point = np.array([(x+w/2)/width,(y+h/2)/height,w/width,h/height])
            cx,cy,fw,fh = point
            if manual and not (manual[0]<=cx<=sum(manual[::2]) and manual[1]<=cy<=sum(manual[1::2])):
                continue
            if not manual and .32<cx<.68 and .25<cy<.8 and fh<.28:
                continue
            for track in tracks:
                delta = abs(point-track[-1][1])
                if delta[0]<fw*.8 and delta[1]<fh*.75 and delta[2]<fw*.6:
                    if track[-1][0]!=frac:
                        track.append((frac,point))
                    break
            else:
                tracks.append([(frac,point)])
    stable = sorted((t for t in tracks if len(t)>=3),key=len,reverse=True)
    if stable:
        stable = [t for t in stable if len(set(a for a,_ in stable[0]) & set(a for a,_ in t))>=2][:2]
    people = sorted([np.median([p for _,p in t],axis=0).tolist() for t in stable])
    if not people and not manual:
        return [], [], "fit", "No stable camera"
    masks = [manual] if manual else []
    portraits = []
    large = bool(people and min(p[3] for p in people)>.32)
    for cx,cy,w,h in people:
        if not manual:
            guess = faces.cam_rect_from_face((cx-w/2,cy-h/2,w,h),width/height)
            dims = np.array([width,height,width,height])
            box = faces.snap_edges(np.stack(frames),tuple(map(int,guess*dims)))
            masks.append((np.array(box)/dims).tolist())
        bx,by,bw,bh = manual or ([0,0,1,1] if large else masks[-1])
        pw,ph = min(bw,w*1.85),min(bh,h*2.15)
        portraits.append([max(bx,min(cx-pw/2,bx+bw-pw)),
                          max(by,min(cy-ph*.42,by+bh-ph)),pw,ph])
    valid = np.ones((height,width),bool)
    for x,y,w,h in masks:
        valid[int(y*height):int((y+h)*height),int(x*width):int((x+w)*width)] = False
    motion = float(np.median([np.abs(a.astype(float)-b)[valid].mean()
                              for a,b in zip(frames,frames[1:])])) if valid.any() and len(frames)>1 else 100
    mode,reason = classify(text,motion,large)
    return masks,portraits,mode,reason
