"""Отправка запросов и меток через HTTP API."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import urllib.request
import json
from config import API_URL
from iris_ml.data import FEATURES, TARGET, data_splits, shifted

def call(path,data=None):
    req=urllib.request.Request(API_URL+path,data=json.dumps(data).encode() if data is not None else None,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=60) as r: return json.load(r)

if __name__=='__main__':
    s=call('/api/state')['state']
    if s['status']!='ab_active': raise SystemExit('No active A/B test: run pipeline with strength=1 first.')
    frame=shifted(data_splits()['ab'],s['strength']); counts={'A':0,'B':0}
    for idx,row in frame.iterrows():
        result=call('/api/predict',{'user_id':f'iris-{idx}','features':{f:float(row[f]) for f in FEATURES}})
        if result['experiment']!=s['experiment']: raise RuntimeError('Experiment changed during replay')
        call('/api/feedback',{'request_id':result['request_id'],'label':int(row[TARGET])})
        counts[result['group']]+=1
        print(idx,result['group'],result['version'],result['prediction'],int(row[TARGET]))
    print('Replay complete:',counts)
