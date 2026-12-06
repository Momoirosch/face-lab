import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"  # Must precede any TensorFlow import.
import cv2, numpy as np, time, base64
METHODS=['haar','mediapipe','retinaface','skin','expression']
haar=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
mp_detector=None

def transform(img,s):
    h,w=img.shape[:2]; x=img.copy(); rot=float(s.get('rotation',0))
    if rot: x=cv2.warpAffine(x,cv2.getRotationMatrix2D((w/2,h/2),rot,1),(w,h))
    if s.get('flipH'): x=cv2.flip(x,1)
    if s.get('flipV'): x=cv2.flip(x,0)
    x=np.clip(x.astype(np.float32)*(1+float(s.get('contrast',0))/100)+float(s.get('brightness',0))*2.55,0,255).astype(np.uint8)
    if s.get('gray'): x=cv2.cvtColor(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY),cv2.COLOR_GRAY2BGR)
    blur=int(s.get('blur',0));
    if blur: x=cv2.GaussianBlur(x,(blur*2+1,blur*2+1),0)
    noise=float(s.get('noise',0));
    if noise: x=np.clip(x.astype(float)+np.random.default_rng(42).normal(0,noise,x.shape),0,255).astype(np.uint8)
    scale=max(.05,min(1,float(s.get('resolution',100))/100))
    if scale<1: x=cv2.resize(cv2.resize(x,(max(1,int(w*scale)),max(1,int(h*scale))),interpolation=cv2.INTER_AREA),(w,h),interpolation=cv2.INTER_NEAREST)
    if s.get('occlusion'): cv2.rectangle(x,(int(w*.35),int(h*.45)),(int(w*.65),int(h*.65)),(0,0,0),-1)
    return x

def skin_mask(img,s):
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV); lo=np.array([s.get('hMin',0),s.get('sMin',30),s.get('vMin',60)],dtype=np.uint8); hi=np.array([s.get('hMax',25),s.get('sMax',255),s.get('vMax',255)],dtype=np.uint8)
    mask=cv2.inRange(hsv,lo,hi); k=int(s.get('morph',0))
    if k: mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((k,k),np.uint8)); mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((k,k),np.uint8))
    return mask

def analyze(img,methods,s,include_mask=True):
    global mp_detector
    h,w=img.shape[:2]; out={}
    for method in methods:
        start=time.perf_counter(); r={'boxes':[]}
        try:
            if method=='haar':
                for x,y,bw,bh in haar.detectMultiScale(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),scaleFactor=1.1,minNeighbors=int(s.get('neighbors',5)),minSize=(20,20)): r['boxes'].append({'box':[int(x),int(y),int(bw),int(bh)]})
            elif method=='mediapipe':
                import mediapipe as mp
                if mp_detector is None: mp_detector=mp.solutions.face_detection.FaceDetection(model_selection=1,min_detection_confidence=.5)
                for d in mp_detector.process(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)).detections or []:
                    b=d.location_data.relative_bounding_box; r['boxes'].append({'box':[b.xmin*w,b.ymin*h,b.width*w,b.height*h],'score':float(d.score[0]),'points':[[p.x*w,p.y*h] for p in d.location_data.relative_keypoints]})
            elif method=='retinaface':
                from retinaface import RetinaFace
                faces=RetinaFace.detect_faces(img,threshold=float(s.get('retinaThreshold',.9)))
                for d in faces.values() if isinstance(faces,dict) else []:
                    x,y,x2,y2=map(int,d['facial_area']); r['boxes'].append({'box':[x,y,x2-x,y2-y],'score':float(d['score']),'points':[[float(v) for v in p] for p in d['landmarks'].values()]})
            elif method=='skin':
                mask=skin_mask(img,s); r['coverage']=float(np.count_nonzero(mask)/mask.size)
                if include_mask: r['mask']=base64.b64encode(cv2.imencode('.png',mask)[1]).decode()
            elif method=='expression':
                from deepface import DeepFace
                try: faces=DeepFace.analyze(img,actions=['emotion'],detector_backend='opencv',enforce_detection=True,silent=True)
                except ValueError: faces=[]
                for d in faces:
                    b=d['region']; r['boxes'].append({'box':[b[k] for k in ('x','y','w','h')],'scores':{k:float(v) for k,v in d['emotion'].items()}})
            else: raise ValueError('Unknown method')
        except Exception as e: r['error']=f'{type(e).__name__}: {e}'
        r['ms']=round((time.perf_counter()-start)*1000,2); out[method]=r
    return out
