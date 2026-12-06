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
active_jobs=set()
cancel_jobs=set()
job_guard=threading.Lock()
json_guard=threading.RLock()

def read_json(path):
    with json_guard:
        for attempt in range(20):
            try: return json.loads(path.read_text(encoding="utf-8"))
            except PermissionError:
                if attempt == 19: raise
                time.sleep(.025)

def write_json(path, value):
    with json_guard:
        tmp=path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
        try:
            tmp.write_text(json.dumps(value), encoding="utf-8")
            for attempt in range(20):
                try: tmp.replace(path); break
                except PermissionError:
                    if attempt == 19: raise
                    time.sleep(.025)
        finally:
            tmp.unlink(missing_ok=True)
@app.get('/')
def home(): return FileResponse(ROOT/'static/index.html')
def folder(s):
    if not s.isalnum(): raise HTTPException(404)
    p=DATA/s
    if not p.is_dir(): raise HTTPException(404)
    return p
def read(p): return read_json(p/'session.json')
def write(p,d):
    write_json(p/'session.json',d)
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
    methods:list[str]=['haar','mediapipe','retinaface','skin']; fps:float=5; settings:dict={}; duration:float|None=None; name:str='' 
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
        write_json(status,x)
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
                    result={}
                    for method in c.methods:
                        if rid in cancel_jobs: raise InterruptedError('Cancelled')
                        update({'state':'running','samples':len(rows),'method':method,'progress':min(.99,idx/max(1,d['frames'])),'method_progress':{k:(len(rows)+(k in result))/max(1,d['frames']*rate/fps) for k in c.methods}})
                        result.update(analyze(processed,[method],c.settings,include_mask=True))
                sample_id=len(rows)
                cv2.imwrite(str(cache/f'{sample_id}.jpg'),processed,[cv2.IMWRITE_JPEG_QUALITY,95])
                if 'skin' in result and 'mask' in result['skin']:
                    (cache/f'{sample_id}_mask.png').write_bytes(base64.b64decode(result['skin'].pop('mask')))
                rows.append({'t':t,'index':sample_id,'results':result}); last=t
                update({'state':'running','samples':len(rows),'progress':min(.99,idx/max(1,d['frames'])) if d['frames'] else None,'method_progress':{k:min(1,len(rows)/max(1,d['frames']*rate/fps)) for k in c.methods}})
            out={'id':rid,'config':c.model_dump(),'samples':rows,'duration':duration or max(idx/fps,last_stamp+1/fps),'rate':rate}; write_json(target,out); terminal={'state':'done','samples':len(rows),'progress':1}
        except Exception as e: terminal={'state':'error','error':str(e)}
        finally:
            cap.release()
            with json_guard:
                update(terminal); active_jobs.discard(rid); cancel_jobs.discard(rid)
    with json_guard:
        active_jobs.add(rid); update({'state':'running','samples':0,'progress':0}); d=read(p); d['runs'].append(rid); d.setdefault('run_names',{})[rid]=c.name.strip()[:100] or f'Analysis {len(d["runs"])}'; write(p,d)
    threading.Thread(target=worker,daemon=True).start(); return {'id':rid,'name':d['run_names'][rid]}
@app.get('/api/sessions/{s}/runs/{r}')
def result(s:str,r:str):
    p=folder(s)
    if not r.isalnum() or r not in read(p)['runs']: raise HTTPException(404)
    q=p/(r+'.status.json')
    with json_guard:
        status=read_json(q)
        if status['state']=='running' and r not in active_jobs: status={'state':'error','error':'Analysis interrupted; start a new analysis.'}
        return {'status':status,'result':read_json(p/(r+'.json')) if status['state']=='done' else None}

@app.get('/api/sessions/{s}/runs/{r}/frame/{idx}')
def sample_frame(s:str,r:str,idx:int,mask:bool=False):
    p=folder(s)
    if r not in read(p)['runs'] or not r.isalnum() or idx<0: raise HTTPException(404)
    q=p/(r+'_frames')/(f'{idx}_mask.png' if mask else f'{idx}.jpg')
    if not q.is_file(): raise HTTPException(404)
    return FileResponse(q)

@app.post('/api/sessions/{s}/runs/{r}/cancel')
def cancel(s:str,r:str):
    if r not in read(folder(s))['runs']: raise HTTPException(404)
    cancel_jobs.add(r)
    return {'ok':True}

@app.post('/api/sessions/{s}/runs/{r}/rerender/{method}')
def rerender(s:str,r:str,method:str):
    p=folder(s)
    if method not in METHODS or r not in read(p)['runs'] or not r.isalnum(): raise HTTPException(404)
    target=p/(r+'.json'); status=p/(r+'.status.json'); cache=p/(r+'_frames')
    with job_guard:
        if r in active_jobs or not target.exists(): raise HTTPException(409,'Run unavailable or busy')
        data=read_json(target); active_jobs.add(r)
    def update(d):
        write_json(status,d)
    def work():
        try:
            # Re-decode original video and use the original sampling timestamps and settings.
            meta=read(p); cap=cv2.VideoCapture(str(p/meta['file'])); idx=0; last=-1.; rows=data['samples']; duration=data['duration']; fps=meta['frames']/duration if duration and meta['frames'] else meta['fps']; j=0
            try:
                while j<len(rows):
                    if r in cancel_jobs: raise InterruptedError('Cancelled')
                    ok,img=cap.read()
                    if not ok: break
                    stamp=cap.get(cv2.CAP_PROP_POS_MSEC)/1000; t=stamp if np.isfinite(stamp) and stamp>=0 and stamp>last and (not duration or stamp<=duration+1) else idx/fps
                    if idx and t<=last: t=last+1/fps
                    last=t; idx+=1
                    if t+1e-6<rows[j]['t']: continue
                    update({'state':'running','method':method,'samples':j,'progress':j/max(1,len(rows)),'method_progress':{method:j/max(1,len(rows))}})
                    with lock: result=analyze(transform(img,data['config']['settings']),[method],data['config']['settings'])[method]
                    if 'mask' in result: (cache/f"{rows[j]['index']}_mask.png").write_bytes(base64.b64decode(result.pop('mask')))
                    rows[j]['results'][method]=result; j+=1
                if j!=len(rows): raise RuntimeError('Could not reproduce all sample timestamps')
            finally: cap.release()
            if method not in data['config']['methods']: data['config']['methods'].append(method)
            write_json(target,data)
            terminal={'state':'done','samples':len(rows),'progress':1}
        except Exception as e: terminal={'state':'done','samples':len(data['samples']),'progress':1,'warning':str(e)}
        finally:
            with json_guard:
                update(terminal); active_jobs.discard(r); cancel_jobs.discard(r)
    update({'state':'running','method':method,'samples':0,'progress':0}); threading.Thread(target=work,daemon=True).start(); return {'id':r}

@app.get('/api/sessions/{s}/runs/{r}/reviews')
def get_reviews(s:str,r:str):
    p=folder(s)
    if not r.isalnum() or r not in read(p)['runs']: raise HTTPException(404)
    q=p/(r+'.reviews.json')
    return read_json(q) if q.exists() else {}

@app.put('/api/sessions/{s}/runs/{r}/reviews')
def put_reviews(s:str,r:str,reviews:dict):
    p=folder(s)
    if not r.isalnum() or r not in read(p)['runs']: raise HTTPException(404)
    for i, values in reviews.items():
        if not i.isdigit() or not isinstance(values,dict) or any(k not in METHODS or v not in ['correct','partial','wrong','uncertain'] for k,v in values.items()): raise HTTPException(400,'Invalid review')
    with job_guard:
        write_json(p/(r+'.reviews.json'),reviews)
    return {'ok':True}

class Rename(BaseModel):
    name:str

def clean_name(name):
    name=name.strip()
    if not name or len(name)>100: raise HTTPException(400,'Name must contain 1–100 characters')
    return name

@app.patch('/api/sessions/{s}')
def rename_session(s:str,c:Rename):
    p=folder(s)
    with json_guard:
        d=read(p); d['name']=clean_name(c.name); write(p,d); return d

@app.patch('/api/sessions/{s}/runs/{r}')
def rename_run(s:str,r:str,c:Rename):
    p=folder(s)
    with json_guard:
        d=read(p)
        if not r.isalnum() or r not in d['runs']: raise HTTPException(404)
        d.setdefault('run_names',{})[r]=clean_name(c.name); write(p,d); return d
