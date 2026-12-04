"""Подбор модели и проверка качества."""
import json
import time
import pandas as pd
import mlflow
from config import LOCK, state, update_state, MIN_F1, MIN_RECALL
from .common import RUNTIME, atomic_json
from .data import FEATURES, TARGET, SEED, shifted, data_splits
from .metrics import evaluate
from .registry import stage, load_model, log_model


def train():
    # Выбираем модель и проверяем ее на отдельной выборке.
    from pycaret.classification import ClassificationExperiment
    with LOCK:
        s=state(); prod=stage('Production')
        if s['status']=='candidate_validated' and s.get('training_run'): return s
        if s['status']!='drift_detected' or stage('Staging') or str(prod.version)!=s['production']:
            raise RuntimeError('No eligible frozen batch; run monitor first')
        current=pd.read_csv(RUNTIME/'references'/f"{s['batch']}.csv",index_col='source_id')
        validation=shifted(data_splits()['validation'],s['strength'])
        folder=RUNTIME/'models'/f"{s['batch']}_{int(time.time())}"; folder.mkdir(parents=True)
        exp=ClassificationExperiment()
        exp.setup(data=current[FEATURES+[TARGET]],target=TARGET,session_id=SEED,train_size=.8,fold=3,
                  normalize=True,log_experiment=True,experiment_name='iris-pycaret',n_jobs=1,html=False,verbose=False,log_plots=False)
        ranked=exp.compare_models(include=['lr','rf','et','gbc','knn','dt'],sort='F1',n_select=6,errors='raise',verbose=False)
        board=exp.pull().copy(); board.to_csv(folder/'leaderboard.csv')
        atomic_json(folder/'hyperparameters.json',[{'model':type(est).__name__,'params':{k:str(v) for k,v in est.get_params(deep=True).items()}} for est in ranked])
        best=ranked[0]
        final=exp.finalize_model(best)
        model,_=exp.save_model(final,str(folder/'best_model'),verbose=False)
        candidate=evaluate(model,validation); baseline=evaluate(load_model(prod.version),validation)
        accepted=(candidate['f1']>=MIN_F1 and candidate['recall']>=MIN_RECALL and candidate['f1']>=baseline['f1']-.05)
        result={'algorithm':type(best).__name__,'candidate':candidate,'baseline':baseline,'accepted':accepted,
                'batch':s['batch'],'strength':s['strength'],'sort':'PyCaret F1 (weighted)','leaderboard':board.reset_index().to_json(orient='records')}
        atomic_json(folder/'validation.json',result)
        if mlflow.active_run(): mlflow.end_run()
        run,ref=log_model(model,current,candidate,s['batch'],'iris-candidate',folder)
        result['run_id']=run; result['reference']=ref
        atomic_json(RUNTIME/'training.json',result)
        changes={'status':'candidate_validated' if accepted else 'validation_rejected','training_run':run,'reference':ref}
        if not accepted: changes['evaluated']=list(set(s['evaluated']+[s['batch']]))
        update_state(**changes); print(json.dumps(result,indent=2)); return result
