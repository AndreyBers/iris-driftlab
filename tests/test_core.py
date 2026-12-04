import numpy as np
import pytest
from iris_ml.data import FEATURES, TARGET, LABELS, data_splits, shifted, batch_id, validate_features
from iris_ml.drift import drift, psi
from iris_ml.routing import route
from iris_ml.analysis import ab_report


def test_data_disjoint():
    splits=data_splits(); assert sum(map(len,splits.values()))==150
    ids=[i for s in splits.values() for i in s.index]; assert len(ids)==len(set(ids))==150
    assert all(set(s[TARGET])==set(LABELS) for s in splits.values())

def test_no_drift_and_shift():
    s=data_splits(); assert not drift(s['reference'],s['new'])['trigger']
    assert drift(s['reference'],shifted(s['new'],1))['trigger']
    assert psi(s['reference'][FEATURES[0]],s['reference'][FEATURES[0]])==0
    assert np.isfinite(psi([1,1,1],[9,9,9]))

def test_shift_preserves_labels():
    ref=data_splits()['new']; cur=shifted(ref,1)
    assert list(ref.index)==list(cur.index) and (ref[TARGET]==cur[TARGET]).all()
    assert not ref[FEATURES].equals(cur[FEATURES]); assert batch_id(ref)!=batch_id(cur)
    with pytest.raises(ValueError): shifted(ref,2)

def test_routing():
    assert all(route(i,0,'test')=='A' and route(i,100,'test')=='B' for i in range(100))
    assert all(route(i,50,'test')==route(i,50,'test') for i in range(100))
    count=sum(route(i,30,'test')=='B' for i in range(10000)); assert 2700<count<3300

def test_input_validation():
    assert validate_features(dict.fromkeys(FEATURES,1.)).shape==(1,4)
    for x in [None,{},dict.fromkeys(FEATURES,float('nan')),dict.fromkeys(FEATURES,True),dict.fromkeys(FEATURES,-1)]:
        with pytest.raises(ValueError): validate_features(x)

def examples(correct_a,correct_b):
    rows=[]
    for g,correct in [('A',correct_a),('B',correct_b)]:
        for i in range(30):
            label=i%3; pred=label if i<correct else (label+1)%3
            prob=[.05,.05,.05]; prob[pred]=.9
            rows.append({'group':g,'label':label,'prediction':pred,'probabilities':prob})
    return rows

def test_promote_and_retain():
    assert ab_report(examples(10,30))['decision']=='promote'
    assert ab_report(examples(30,10))['decision']=='retain'
    assert ab_report(examples(29,30))['decision']=='retain'
    assert ab_report(examples(30,30))['p_value']==1.

def test_insufficient():
    assert ab_report([])['decision']=='insufficient'
    assert ab_report(examples(10,30)[:3])['decision']=='insufficient'
    assert ab_report(examples(10,30)[:3])['groups']['B']['roc_auc'] is None

def test_sqlite(tmp_path,monkeypatch):
    import storage
    monkeypatch.setattr(storage,'RUNTIME',tmp_path)
    storage.add('r1','exp','user','B','2',50,dict.fromkeys(FEATURES,1),2,[.1,.1,.8])
    assert storage.lookup('exp','user')['arm']=='B'
    storage.feedback('r1',2); storage.feedback('r1',2)
    with pytest.raises(ValueError): storage.feedback('r1',1)
    with pytest.raises(KeyError): storage.feedback('unknown',1)
    assert storage.labelled_rows('exp')[0]['label']==2


def test_ks_diagnostic():
    s=data_splits()
    same=drift(s['reference'],s['reference'])
    assert all(v=={'statistic':0.0,'p_value':1.0} for v in same['ks'].values())
    changed=drift(s['reference'],shifted(s['new'],1))
    assert set(changed['ks'])==set(FEATURES)
    assert all(0<=v['statistic']<=1 and 0<=v['p_value']<=1 for v in changed['ks'].values())
    assert changed['trigger'] == (changed['max_psi'] > changed['threshold'])


def test_report_exports(tmp_path):
    import json
    from iris_ml.reporting import export_report
    r=ab_report(examples(10,30))
    export_report(tmp_path,r,source='test')
    assert json.loads((tmp_path/'summary.json').read_text())['ab']==r
    assert 'Матрица ошибок B' in (tmp_path/'summary.md').read_text()
    for name in ['metrics.png','confusion.png']:
        assert (tmp_path/name).read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
    export_report(tmp_path,ab_report([]))
    assert json.loads((tmp_path/'summary.json').read_text())['ab']['decision']=='insufficient'


def test_experiment_isolation(tmp_path,monkeypatch):
    import storage
    monkeypatch.setattr(storage,'RUNTIME',tmp_path)
    for i,arm in enumerate(('A','B')):
        storage.add(f'r{i}',f'exp{i}','user',arm,str(i),50,dict.fromkeys(FEATURES,1),2,[.1,.1,.8])
    storage.feedback('r0',2)
    assert storage.lookup('exp0','user')['arm']=='A'
    assert storage.lookup('exp1','user')['arm']=='B'
    assert storage.labelled_rows('exp1')[0]['label'] is None
