import unittest, tempfile, pathlib, time
from unittest.mock import patch
import cv2, numpy as np
from detectors import transform, analyze
from fastapi.testclient import TestClient
import app as module
class Core(unittest.TestCase):
    def test_transform(self):
        x=np.zeros((40,60,3),np.uint8); x[:,0]=255
        self.assertTrue(np.array_equal(transform(x,{}),x))
        self.assertTrue(np.array_equal(transform(x,{'flipH':True}),x[:,::-1]))
        self.assertTrue(np.array_equal(transform(x,{'noise':10}),transform(x,{'noise':10})))
    def test_detectors(self):
        r=analyze(np.zeros((80,80,3),np.uint8),['haar','skin'],{})
        self.assertEqual(r['haar']['boxes'],[]);self.assertEqual(r['skin']['coverage'],0);self.assertIn('mask',r['skin'])
    def test_json_sharing_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=pathlib.Path(tmp)/"status.json"
            module.write_json(path,{"state":"running"})
            original=pathlib.Path.replace
            attempts=[]
            def flaky(src,dst):
                attempts.append(1)
                if len(attempts)==1: raise PermissionError("simulated sharing violation")
                return original(src,dst)
            with patch.object(pathlib.Path,"replace",flaky):
                module.write_json(path,{"state":"done"})
            self.assertEqual(module.read_json(path),{"state":"done"})
            self.assertEqual(len(attempts),2)
    def test_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            old=module.DATA;module.DATA=pathlib.Path(tmp)/'sessions';module.DATA.mkdir()
            try:
                c=TestClient(module.app);self.assertEqual(c.get('/').status_code,200)
                x=np.zeros((80,80,3),np.uint8); png=cv2.imencode('.png',x)[1].tobytes()
                r=c.post('/api/frame',files={'file':('a.png',png)},data={'config':'{"methods":["haar","skin"]}'});self.assertEqual(r.status_code,200);self.assertIn('transformed',r.json())
                p=pathlib.Path(tmp)/'test.avi';v=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'MJPG'),10,(80,80))
                for _ in range(10):v.write(x)
                v.release()
                r=c.post('/api/sessions',files={'file':('test.avi',p.read_bytes())},data={'name':'synthetic'});self.assertEqual(r.status_code,200); sid=r.json()['id']
                rid=c.post(f'/api/sessions/{sid}/analyze',json={'methods':['haar','skin'],'fps':5}).json()['id']
                for _ in range(100):
                    result=c.get(f'/api/sessions/{sid}/runs/{rid}').json()
                    if result['status']['state']!='running':break
                    time.sleep(.05)
                self.assertEqual(result['status']['state'],'done');self.assertNotIn(rid,module.active_jobs);self.assertEqual(len(result['result']['samples']),5)
                self.assertEqual(c.get(f'/api/sessions/{sid}/runs/{rid}/frame/0?mask=true').status_code,200)
                self.assertEqual(c.patch(f'/api/sessions/{sid}',json={'name':'Renamed'}).json()['name'],'Renamed')
                self.assertEqual(c.patch(f'/api/sessions/{sid}/runs/{rid}',json={'name':'Rotation test'}).json()['run_names'][rid],'Rotation test')
                self.assertEqual(c.get('/api/sessions').json()[0]['run_names'][rid],'Rotation test')
                original=result['result']['samples'][0]['results']['haar']
                self.assertEqual(c.post(f'/api/sessions/{sid}/runs/{rid}/rerender/skin').status_code,200)
                for _ in range(100):
                    result=c.get(f'/api/sessions/{sid}/runs/{rid}').json()
                    if result['status']['state']!='running':break
                    time.sleep(.05)
                self.assertEqual(result['status']['state'],'done')
                self.assertNotIn('warning',result['status'])
                self.assertEqual(result['result']['samples'][0]['results']['haar'],original)

            finally:
                deadline=time.monotonic()+10
                while module.active_jobs and time.monotonic()<deadline: time.sleep(.025)
                module.DATA=old
if __name__=='__main__':unittest.main()
