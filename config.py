import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / '.env')
from iris_ml.common import ROOT, RUNTIME, atomic_json, read_json
from filelock import FileLock
RUNTIME.mkdir(parents=True, exist_ok=True)
LOCK = FileLock(str(RUNTIME/'pipeline.lock'), timeout=1)
NAME = os.getenv('IRIS_MODEL_NAME','iris-drift-classifier')
URI = os.getenv('MLFLOW_TRACKING_URI','http://127.0.0.1:5000')
THRESHOLD = float(os.getenv('IRIS_PSI_THRESHOLD','0.2'))
MIN_F1 = float(os.getenv('IRIS_MIN_F1','0.75'))
MIN_RECALL = float(os.getenv('IRIS_MIN_RECALL','0.75'))
MIN_N = int(os.getenv('IRIS_MIN_AB_N','10'))
ALPHA = float(os.getenv('IRIS_ALPHA','0.05'))
API_URL = os.getenv('IRIS_API_URL','http://127.0.0.1:8000')
CONTROL = RUNTIME/'control.json'
STATE = RUNTIME/'state.json'


def control(): return read_json(CONTROL, {'strength':0.,'share_b':30})
def state(): return read_json(STATE, {'status':'not_initialized','evaluated':[]})
def update_state(**changes):
    s=state(); s.update(changes); atomic_json(STATE,s); return s
