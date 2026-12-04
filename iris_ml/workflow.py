"""Управление циклом переобучения."""
import json
import mlflow
from config import LOCK, NAME, THRESHOLD, MIN_N, ALPHA, MIN_RECALL, state, control, update_state
from .common import RUNTIME, atomic_json
from .data import data_splits, shifted, batch_id
from .drift import drift
from .analysis import ab_report
from .registry import bootstrap, stage, get_reference, save_reference, client


def monitor():
    with LOCK:
        bootstrap()
        prod=stage('Production'); pending=stage('Staging'); s=state()
        strength=float(control()['strength']); current=shifted(data_splits()['new'],strength)
        fingerprint=batch_id(current)
        result=drift(get_reference(prod),current,THRESHOLD)
        result.update(strength=strength,batch=fingerprint,production=str(prod.version),pending=bool(pending))
        result['eligible']=bool(result['trigger'] and not pending and fingerprint not in s.get('evaluated',[]))
        atomic_json(RUNTIME/'drift.json',result)
        if result['eligible']:
            # Фиксируем данные для обучения.
            save_reference(current)
            update_state(status='drift_detected',batch=fingerprint,strength=strength,production=str(prod.version))
        elif not pending:
            update_state(status='already_evaluated' if result['trigger'] else 'no_drift',production=str(prod.version))
        print(json.dumps(result,indent=2)); return result


def finish():
    # Решение о версии принимаем по размеченным запросам.
    from storage import labelled_rows
    with LOCK:
        s=state()
        if s['status']!='ab_active': raise RuntimeError('No active A/B test')
        prod,pending=stage('Production'),stage('Staging')
        if not prod or not pending or str(prod.version)!=s['production'] or str(pending.version)!=s['candidate']:
            raise RuntimeError('Registry and state mismatch; inspect manually')
        rows=labelled_rows(s['experiment']); report=ab_report(rows,MIN_N,ALPHA,MIN_RECALL)
        report.update(experiment=s['experiment'],versions={'A':s['production'],'B':s['candidate']},strength=s['strength'])
        atomic_json(RUNTIME/'ab_report.json',report)
        if report['decision']=='insufficient': print('Insufficient data; experiment remains open'); return report
        with mlflow.start_run(run_id=pending.run_id):
            mlflow.log_dict(report,'ab_report.json')
            for g,m in report['groups'].items():
                mlflow.log_metrics({f'ab_{g}_{k}':v for k,v in m.items() if isinstance(v,(int,float))})
            mlflow.log_metric('ab_p_value',report['p_value'])
        decision=report['decision']; new_prod=s['production']
        client.set_model_version_tag(NAME,pending.version,'ab_decision',decision)
        if decision=='promote':
            client.transition_model_version_stage(NAME,pending.version,'Production',archive_existing_versions=True); new_prod=str(pending.version)
        else: client.transition_model_version_stage(NAME,pending.version,'Archived')
        update_state(status='promoted' if decision=='promote' else 'retained',production=new_prod,candidate=None,
                     evaluated=list(set(s['evaluated']+[s['batch']])))
        print(json.dumps(report,indent=2)); return report
