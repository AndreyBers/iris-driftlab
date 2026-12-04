"""Панель мониторинга и API предсказаний."""
import json
import math
import uuid
from functools import lru_cache
from flask import Flask, jsonify, render_template, request, redirect
from filelock import Timeout
from config import CONTROL, LOCK, MIN_N, ALPHA, MIN_RECALL, control, state
from iris_ml.common import RUNTIME, atomic_json, read_json
from iris_ml.data import LABELS, SPECIES, validate_features
from iris_ml.routing import route
from iris_ml.metrics import predictions
from iris_ml.analysis import ab_report
from iris_ml.registry import load_model, stage
from storage import add, lookup, feedback, labelled_rows

app=Flask(__name__)

@lru_cache(maxsize=4)
def cached(version): return load_model(version)

@app.errorhandler(ValueError)
def bad(e): return jsonify(error=str(e)),400
@app.errorhandler(Timeout)
def busy(e): return jsonify(error='Pipeline busy; retry'),409
@app.errorhandler(KeyError)
def missing(e): return jsonify(error=str(e)),404

@app.get('/')
def dashboard():
    s=state(); experiment=s.get('experiment'); rows=labelled_rows(experiment) if experiment else []
    report=read_json(RUNTIME/'ab_report.json',{})
    if report.get('experiment') != experiment: report={}
    if s.get('status')=='ab_active': report=ab_report(rows,MIN_N,ALPHA,MIN_RECALL)
    return render_template('dashboard.html',mode='Панель управления',live=True,state=s,control=control(),
        drift=read_json(RUNTIME/'drift.json',{}),training=read_json(RUNTIME/'training.json',{}),report=report,counts={g:sum(r['group']==g for r in rows) for g in ('A','B')})

@app.get('/api/state')
def api_state(): return jsonify(state=state(),control=control())

@app.post('/api/control')
def change():
    payload=request.get_json() if request.is_json else request.form
    with LOCK:
        c=control(); strength=float(payload.get('strength',c['strength'])); raw=float(payload.get('share_b',c['share_b']))
        if not math.isfinite(strength) or not 0<=strength<=1.5 or not math.isfinite(raw) or not raw.is_integer() or not 0<=raw<=100:
            raise ValueError('strength 0..1.5; share_b integer 0..100')
        if state()['status'] in ('drift_detected','candidate_validated','ab_active') and strength!=c['strength']:
            raise ValueError('Finish current experiment before changing drift intensity')
        # Новая доля применяется только к новым пользователям.
        atomic_json(CONTROL,{'strength':strength,'share_b':int(raw)})
    return jsonify(control=control()) if request.is_json else redirect('/')

@app.post('/api/predict')
def predict():
    # Выбираем версию модели и сохраняем результат запроса.
    data=request.get_json(); user=str(data.get('user_id','')).strip()
    if not user or len(user)>100: raise ValueError('user_id required (1..100 chars)')
    x=validate_features(data.get('features')); features=x.iloc[0].to_dict()
    with LOCK:
        s=state(); prod=stage('Production')
        if not prod: return jsonify(error='Run pipeline first'),503
        share=control()['share_b']; active=s.get('status')=='ab_active'
        experiment=s['experiment'] if active else f'production-v{prod.version}'
        old=lookup(experiment,user)
        if old:
            if json.loads(old['features'])!=features: return jsonify(error='user_id already used with different features'),409
            return jsonify(request_id=old['request_id'],group=old['arm'],version=old['version'],prediction=old['prediction'],probabilities=json.loads(old['probabilities']),experiment=experiment)
        arm=route(user,share,experiment) if active else 'A'
        if active and str(prod.version)!=s['production']: return jsonify(error='Registry changed'),409
        version=s['candidate'] if arm=='B' else str(prod.version)
        pred,prob=predictions(cached(version),x); rid=str(uuid.uuid4())
        add(rid,experiment,user,arm,version,share,features,int(pred[0]),prob[0].tolist())
        return jsonify(request_id=rid,group=arm,version=version,prediction=int(pred[0]),species=SPECIES[int(pred[0])],probabilities=prob[0].tolist(),experiment=experiment)

@app.post('/api/feedback')
def label():
    data=request.get_json(); value=data.get('label')
    if type(value) is not int or value not in LABELS: raise ValueError('label must be 0, 1 or 2')
    with LOCK: feedback(data['request_id'],value)
    return jsonify(ok=True)

if __name__=='__main__': app.run(host='127.0.0.1',port=8000,debug=False,threaded=False)
