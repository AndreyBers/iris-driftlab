"""DAG мониторинга и переобучения модели."""
import json
import os
import subprocess
from pathlib import Path
from datetime import timedelta
import pendulum
from airflow.decorators import dag, task

ROOT=Path(os.environ['IRIS_PROJECT']) if 'IRIS_PROJECT' in os.environ else Path(__file__).resolve().parents[1]
PYTHON=os.environ.get('IRIS_ML_PYTHON',str(ROOT/'.venv/bin/python'))


def command(name):
    subprocess.run([PYTHON,str(ROOT/'pipeline.py'),name],cwd=ROOT,check=True)

@dag(dag_id='iris_drift_retraining',schedule='@daily',start_date=pendulum.datetime(2025,1,1,tz='UTC'),
     catchup=False,max_active_runs=1,default_args={'retries':0,'execution_timeout':timedelta(minutes=30)},tags=['iris','mlops'])
def iris_retraining():
    # Следующие задачи запускаются только при выполнении условий drift.
    @task.short_circuit(task_id='monitor_psi')
    def monitor():
        command('monitor')
        runtime=Path(os.environ.get('IRIS_RUNTIME',str(ROOT/'runtime')))
        return json.loads((runtime/'drift.json').read_text())['eligible']
    @task(task_id='pycaret_automl')
    def train(): command('train')
    @task(task_id='register_staging')
    def register(): command('register')
    monitor() >> train() >> register()

iris_retraining()
