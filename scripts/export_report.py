"""Экспорт состояния пайплайна и результатов A/B."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from config import LOCK, state, control, MIN_N, ALPHA, MIN_RECALL
from iris_ml.common import ROOT, RUNTIME, read_json, atomic_json
from iris_ml.analysis import ab_report
from iris_ml.reporting import export_report
from storage import labelled_rows
from jinja2 import Environment, FileSystemLoader, select_autoescape


def run():
    # Снимок состояния формируем под общей блокировкой.
    with LOCK:
        s, c = state(), control()
        drift = read_json(RUNTIME/'drift.json', {})
        training = read_json(RUNTIME/'training.json', {})
        rows = labelled_rows(s['experiment']) if s.get('experiment') else []
        report = read_json(RUNTIME/'ab_report.json', {})
        if report.get('experiment') != s.get('experiment'):
            report = {}
        if s.get('status')=='ab_active':
            report = ab_report(rows, MIN_N, ALPHA, MIN_RECALL)
            report.update(experiment=s['experiment'], versions={'A':s['production'],'B':s['candidate']})
        folder = ROOT/'reports'/'live'
        folder.mkdir(parents=True,exist_ok=True)
        for name, value in [('drift',drift),('training',training),('ab_report',report),('state',s),('control',c)]:
            atomic_json(folder/(name+'.json'),value)
        pd.DataFrame(rows, columns=None if rows else ['request_id','experiment','user_id','group','version','prediction','label']).to_csv(folder/'predictions.csv',index=False)
        # Таблица алгоритмов относится к сохраненному обучению.
        board = training.get('leaderboard')
        if isinstance(board,str):
            from io import StringIO
            pd.read_json(StringIO(board),orient='records').to_csv(folder/'leaderboard.csv',index=False)
        elif isinstance(board,list):
            pd.DataFrame(board).to_csv(folder/'leaderboard.csv',index=False)
        else:
            (folder/'leaderboard.csv').unlink(missing_ok=True)
    env=Environment(loader=FileSystemLoader(ROOT/'templates'),autoescape=select_autoescape(['html']))
    html=env.get_template('dashboard.html').render(mode='Отчет пайплайна',live=False,state=s,control=c,drift=drift,training=training,report=report,counts={g:sum(r['group']==g for r in rows) for g in ('A','B')})
    (folder/'dashboard.html').write_text(html,encoding='utf-8')
    export_report(folder,report,drift,training,source='Журнал запросов Flask / SQLite')
    print(folder)


if __name__=='__main__':
    run()
