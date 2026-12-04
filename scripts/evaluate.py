"""Расчет метрик моделей на Iris."""
import sys
import json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from iris_ml.common import ROOT, atomic_json
from iris_ml.data import FEATURES, TARGET, SEED, data_splits, shifted
from iris_ml.drift import drift
from iris_ml.metrics import evaluate, predictions
from iris_ml.analysis import ab_report
from iris_ml.routing import route
from iris_ml.reporting import export_report
from sklearn.model_selection import train_test_split
from jinja2 import Environment, FileSystemLoader, select_autoescape
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def run():
    # Рассчитываем метрики и сохраняем отчет.
    out=ROOT/'reports'/'evaluation'; out.mkdir(parents=True,exist_ok=True)
    data=data_splits(); ref=data['reference']; current=shifted(data['new'],1.); val=shifted(data['validation'],1.); ab=shifted(data['ab'],1.)
    normal=drift(ref,data['new']); changed=drift(ref,current)
    baseline=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=SEED)).fit(ref[FEATURES],ref[TARGET])
    candidates={'Logistic Regression':LogisticRegression(max_iter=1000,random_state=SEED),
        'Random Forest':RandomForestClassifier(n_estimators=100,random_state=SEED,n_jobs=1),
        'Extra Trees':ExtraTreesClassifier(n_estimators=100,random_state=SEED,n_jobs=1),
        'Gradient Boosting':GradientBoostingClassifier(random_state=SEED),
        'KNN':KNeighborsClassifier(), 'Decision Tree':DecisionTreeClassifier(random_state=SEED)}
    xtrain, xhold = train_test_split(current,test_size=.2,stratify=current[TARGET],random_state=SEED)
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED)
    board=[]; models={}
    for name,est in candidates.items():
        model=make_pipeline(StandardScaler(),est); models[name]=model
        scores=cross_val_score(model,xtrain[FEATURES],xtrain[TARGET],cv=cv,scoring='f1_weighted',n_jobs=1)
        board.append({'model':name,'f1_weighted':float(scores.mean()),'std':float(scores.std())})
    board.sort(key=lambda r:r['f1_weighted'],reverse=True)
    winner=board[0]['model']; candidate=models[winner].fit(current[FEATURES],current[TARGET])
    a,b=evaluate(baseline,val),evaluate(candidate,val)
    accepted=b['f1']>=.75 and b['recall']>=.75 and b['f1']>=a['f1']-.05
    training={'algorithm':winner,'baseline':a,'candidate':b,'accepted':accepted,'leaderboard':board,'sort':'weighted F1'}
    rows=[]
    if changed['trigger'] and accepted:
        for idx,r in ab.iterrows():
            arm=route(f'iris-{idx}',30,'v1-v2'); model=baseline if arm=='A' else candidate
            p,prob=predictions(model,pd.DataFrame([r]))
            rows.append({'source_id':int(idx),'user_id':f'iris-{idx}','group':arm,'version':'local-A' if arm=='A' else 'local-B','features':{f:float(r[f]) for f in FEATURES},'prediction':int(p[0]),'probabilities':prob[0].tolist(),'label':int(r[TARGET])})
    report=ab_report(rows)
    result={'mode':'model evaluation','backend':'scikit-learn','counts':{k:len(v) for k,v in data.items()},'normal':normal,'drift':changed,'training':training,'ab':report}
    atomic_json(out/'result.json',result)
    pd.DataFrame(board).to_csv(out/'leaderboard.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'predictions.csv',index=False)
    env=Environment(loader=FileSystemLoader(ROOT/'templates'),autoescape=select_autoescape(['html']))
    html=env.get_template('dashboard.html').render(mode='Отчет оценки моделей',live=False,state={'status':report['decision'],'production':'A','candidate':'B' if accepted else None},control={'strength':1.,'share_b':30},drift=changed,training=training,report=report,counts={g:sum(r['group']==g for r in rows) for g in ('A','B')})
    (out/'dashboard.html').write_text(html,encoding='utf-8')
    export_report(out, report, changed, training, source='Оценка на Iris (scikit-learn)')
    print(json.dumps(result,ensure_ascii=False,indent=2)); return result

if __name__=='__main__': run()
