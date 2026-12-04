"""Проверки экспорта результатов из SQLite."""
import json
from pathlib import Path
from filelock import FileLock
from iris_ml.data import FEATURES
from iris_ml.common import atomic_json
from scripts import export_report
import storage


def test_live_export_uses_active_experiment(tmp_path, monkeypatch):
    runtime=tmp_path/'runtime'
    runtime.mkdir()
    root=tmp_path/'project'
    root.mkdir()
    # Используем настоящий шаблон и отдельную базу запросов.
    import shutil
    shutil.copytree(Path(__file__).resolve().parents[1]/'templates', root/'templates')
    for module, name, value in [(export_report,'ROOT',root),(export_report,'RUNTIME',runtime),
                                (export_report,'LOCK',FileLock(str(runtime/'lock'))),(storage,'RUNTIME',runtime)]:
        monkeypatch.setattr(module,name,value)
    monkeypatch.setattr(export_report,'state',lambda: {'status':'ab_active','experiment':'current','production':'1','candidate':'2'})
    monkeypatch.setattr(export_report,'control',lambda: {'strength':1.,'share_b':30})
    atomic_json(runtime/'ab_report.json',{'experiment':'old','decision':'promote'})
    for exp in ['old','current']:
        for i in range(3):
            storage.add(f'{exp}-{i}',exp,str(i),'A','1',30,dict.fromkeys(FEATURES,1),i,[.8,.1,.1])
            storage.feedback(f'{exp}-{i}',i)
    export_report.run()
    report=root/'reports/live'
    data=json.loads((report/'summary.json').read_text())
    assert data['ab']['experiment']=='current'
    assert data['ab']['groups']['A']['n']==3
    assert data['ab']['decision']=='insufficient'
    assert 'old-' not in (report/'predictions.csv').read_text()
    assert (report/'metrics.png').exists() and (report/'confusion.png').exists()
