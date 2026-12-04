"""Хранение моделей и управление стадиями MLflow."""
import pandas as pd
import mlflow
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from config import NAME, URI, LOCK, state, update_state
from .common import RUNTIME
from .data import FEATURES, TARGET, SEED, data_splits, batch_id
from .metrics import evaluate

mlflow.set_tracking_uri(URI)
client = MlflowClient()


def stage(which):
    try:
        versions = client.get_latest_versions(NAME, stages=[which])
        if len(versions)>1: raise RuntimeError(f'Multiple models in {which}')
        return versions[0] if versions else None
    except mlflow.exceptions.MlflowException as e:
        if e.error_code=='RESOURCE_DOES_NOT_EXIST': return None
        raise


def load_model(version): return mlflow.sklearn.load_model(f'models:/{NAME}/{version}')


def save_reference(frame):
    key=batch_id(frame); path=RUNTIME/'references'/f'{key}.csv'
    path.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(path,index=True,index_label='source_id'); return key


def get_reference(mv):
    key=mv.tags['reference']; path=RUNTIME/'references'/f'{key}.csv'
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        mlflow.artifacts.download_artifacts(run_id=mv.run_id,artifact_path='reference/'+path.name,dst_path=str(path.parent))
    return pd.read_csv(path,index_col='source_id')


def log_model(model, frame, scores, key, experiment, extra=None):
    ref=save_reference(frame)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=key) as run:
        mlflow.log_params({'reference':ref,'seed':SEED,'model_class':type(model).__name__})
        mlflow.log_metrics({k:v for k,v in scores.items() if isinstance(v,(float,int))})
        mlflow.log_dict(scores,'metrics.json')
        mlflow.sklearn.log_model(model,'model',input_example=frame[FEATURES].head(3))
        mlflow.log_artifact(str(RUNTIME/'references'/f'{ref}.csv'),'reference')
        if extra: mlflow.log_artifacts(str(extra),'automl')
        return run.info.run_id,ref


def register(run_id, ref, target_stage, tags=None):
    # Повторный запуск не создает новую версию.
    try: existing=[v for v in client.search_model_versions(f"name='{NAME}'") if v.run_id==run_id]
    except mlflow.exceptions.MlflowException as e:
        if e.error_code!='RESOURCE_DOES_NOT_EXIST': raise
        existing=[]
    mv=existing[0] if existing else mlflow.register_model(f'runs:/{run_id}/model',NAME,await_registration_for=120)
    client.set_model_version_tag(NAME,mv.version,'reference',ref)
    for k,v in (tags or {}).items(): client.set_model_version_tag(NAME,mv.version,k,str(v))
    client.transition_model_version_stage(NAME,mv.version,target_stage,archive_existing_versions=True)
    return str(mv.version)


def bootstrap():
    # Создаем начальную модель, если реестр пуст.
    prod=stage('Production')
    if prod:
        print(f"Production version {prod.version} already exists")
        return str(prod.version)
    data=data_splits()
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=SEED))
    model.fit(data['reference'][FEATURES],data['reference'][TARGET])
    scores=evaluate(model,data['validation'])
    run,ref=log_model(model,data['reference'],scores,'baseline','iris-baseline')
    version=register(run,ref,'Production')
    update_state(status='ready',production=version,baseline_metrics=scores,evaluated=[])
    print(f'Production version {version} registered')
    return version


def stage_candidate():
    # Регистрируем только кандидата, прошедшего валидацию.
    with LOCK:
        s=state()
        if s['status']=='validation_rejected': print('Validation gate rejected candidate'); return
        if s['status']=='ab_active': print('Already registered'); return
        if s['status']!='candidate_validated': raise RuntimeError('No validated candidate')
        prod=stage('Production'); pending=stage('Staging')
        if str(prod.version)!=s['production'] or (pending and pending.run_id!=s['training_run']):
            raise RuntimeError('Registry changed during retraining')
        version=register(s['training_run'],s['reference'],'Staging',{'batch':s['batch'],'baseline_version':s['production'],'strength':s['strength']})
        experiment=f"v{s['production']}-v{version}"
        update_state(status='ab_active',candidate=version,experiment=experiment)
        print(f'Staging version {version}; experiment {experiment}')
