import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"  # Must precede any TensorFlow import.
from pathlib import Path
import json, uuid, time, os, threading, base64
from datetime import datetime
import cv2, numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from detectors import analyze, METHODS, transform
ROOT=Path(__file__).parent
DATA=ROOT/'sessions'; DATA.mkdir(exist_ok=True)
app=FastAPI(title='Face Lab'); app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')
lock=threading.Lock()
@app.get('/')
def home(): return FileResponse(ROOT/'static/index.html')
def folder(s):
    if not s.isalnum(): raise HTTPException(404)
    p=DATA/s
    if not p.is_dir(): raise HTTPException(404)
    return p
def read(p): return json.loads((p/'session.json').read_text())
def write(p,d):
    q=p/'session.tmp'; q.write_text(json.dumps(d,indent=2)); q.replace(p/'session.json')
@app.get('/api/sessions')
def sessions(): return sorted([read(p) for p in DATA.iterdir() if p.is_dir() and (p/'session.json').exists()],key=lambda x:x['created'],reverse=True)
@app.post('/api/sessions')
async def save(file:UploadFile=File(...),name:str=Form('Experiment')):
    ext=Path(file.filename or '').suffix.lower()
    if ext not in ['.webm','.mp4','.mov','.avi','.mkv']: raise HTTPException(400,'Unsupported video')
    s=uuid.uuid4().hex; p=DATA/s; p.mkdir(); path=p/('original'+ext)
    with path.open('wb') as f:
        while chunk:=await file.read(1024*1024): f.write(chunk)
    cap=cv2.VideoCapture(str(path)); ok,frame=cap.read(); fps=cap.get(cv2.CAP_PROP_FPS); count=cap.get(cv2.CAP_PROP_FRAME_COUNT); 
    if ok and (not np.isfinite(count) or count<=0 or count>1e7):
        count=1
        while cap.grab(): count+=1
    cap.release()
    if not ok:
        path.unlink(); p.rmdir(); raise HTTPException(400,'Video could not be decoded')
    d=dict(id=s,name=name,created=datetime.now().isoformat(),file=path.name,fps=fps if fps>0 else 30,width=frame.shape[1],height=frame.shape[0],frames=int(count) if count>0 else 0,duration=float(count/(fps if fps>0 else 30)) if count>0 else 0,runs=[]); write(p,d); return d
@app.get('/api/sessions/{s}/video')
def video(s:str):
    p=folder(s); return FileResponse(p/read(p)['file'])
class Config(BaseModel):
    methods:list[str]=['haar','mediapipe','retinaface','skin']; fps:float=5; settings:dict={}; duration:float|None=None
@app.post('/api/frame')
async def frame(file:UploadFile=File(...),config:str=Form('{}')):
    c=Config.model_validate_json(config); img=cv2.imdecode(np.frombuffer(await file.read(),np.uint8),cv2.IMREAD_COLOR)
    if img is None: raise HTTPException(400,'Invalid image')
    with lock:
        img=transform(img,c.settings)
        return {"results":analyze(img,c.methods,c.settings),"transformed":base64.b64encode(cv2.imencode(".png",img)[1]).decode()}
@app.post('/api/sessions/{s}/analyze')
def run(s:str,c:Config):
    p=folder(s); d=read(p); rid=uuid.uuid4().hex; target=p/(rid+'.json'); cache=p/(rid+'_frames'); cache.mkdir(); status=p/(rid+'.status.json')
    def update(x):
        tmp=status.with_suffix('.tmp'); tmp.write_text(json.dumps(x)); tmp.replace(status)
    def worker():
        cap=cv2.VideoCapture(str(p/d['file'])); rows=[]; idx=0; next_t=0.; fps=d['fps']; last=0; last_stamp=-1.; duration=c.duration if c.duration and np.isfinite(c.duration) and c.duration>0 else d.get('duration',0)
        # Browser WebM can report a bogus nominal FPS. Decode timestamps when available.
        if duration and d['frames']>0: fps=d['frames']/duration
        rate=max(.2,min(c.fps,fps))
        try:
            while True:
                ok,img=cap.read()
                if not ok: break
                stamp=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
                fallback=idx/fps
                t=stamp if np.isfinite(stamp) and stamp>=0 and stamp>last_stamp and (not duration or stamp<=duration+1) else fallback
                if idx and t<=last_stamp: t=last_stamp+1/fps
                last_stamp=t; idx+=1
                if t+1e-6<next_t: continue
                next_t+=1/rate
                with lock:
                    processed=transform(img,c.settings)
                    result=analyze(processed,c.methods,c.settings,include_mask=True)
                sample_id=len(rows)
                cv2.imwrite(str(cache/f'{sample_id}.jpg'),processed,[cv2.IMWRITE_JPEG_QUALITY,95])
                if 'skin' in result and 'mask' in result['skin']:
                    (cache/f'{sample_id}_mask.png').write_bytes(base64.b64decode(result['skin'].pop('mask')))
                rows.append({'t':t,'index':sample_id,'results':result}); last=t
                update({'state':'running','samples':len(rows),'progress':min(.99,idx/max(1,d['frames'])) if d['frames'] else None})
            out={'id':rid,'config':c.model_dump(),'samples':rows,'duration':duration or max(idx/fps,last_stamp+1/fps),'rate':rate}; target.write_text(json.dumps(out)); update({'state':'done','samples':len(rows),'progress':1})
        except Exception as e: update({'state':'error','error':str(e)})
        finally: cap.release()
    update({'state':'running','samples':0,'progress':0}); d['runs'].append(rid); write(p,d); threading.Thread(target=worker,daemon=True).start(); return {'id':rid}
@app.get('/api/sessions/{s}/runs/{r}')
def result(s:str,r:str):
    p=folder(s)
    if not r.isalnum() or r not in read(p)['runs']: raise HTTPException(404)
    q=p/(r+'.status.json'); status=json.loads(q.read_text()); return {'status':status,'result':json.loads((p/(r+'.json')).read_text()) if status['state']=='done' else None}

@app.get('/api/sessions/{s}/runs/{r}/frame/{idx}')
def sample_frame(s:str,r:str,idx:int,mask:bool=False):
    p=folder(s)
    if r not in read(p)['runs'] or not r.isalnum() or idx<0: raise HTTPException(404)
    q=p/(r+'_frames')/(f'{idx}_mask.png' if mask else f'{idx}.jpg')
    if not q.is_file(): raise HTTPException(404)
    return FileResponse(q)
