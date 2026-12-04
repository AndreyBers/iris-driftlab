"""Хранение запросов, предсказаний и меток."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from iris_ml.common import RUNTIME

@contextmanager
def db():
    # Инициализируем таблицу запросов.
    RUNTIME.mkdir(parents=True,exist_ok=True)
    conn=sqlite3.connect(RUNTIME/'traffic.sqlite',timeout=15)
    conn.row_factory=sqlite3.Row
    try:
        conn.execute('''CREATE TABLE IF NOT EXISTS predictions(
          request_id TEXT PRIMARY KEY, ts TEXT NOT NULL, experiment TEXT NOT NULL,
          user_id TEXT NOT NULL, arm TEXT NOT NULL, version TEXT NOT NULL,
          share_b INTEGER NOT NULL, features TEXT NOT NULL, prediction INTEGER NOT NULL,
          probabilities TEXT NOT NULL, label INTEGER, UNIQUE(experiment,user_id))''')
        yield conn; conn.commit()
    except: conn.rollback(); raise
    finally: conn.close()


def lookup(experiment,user_id):
    with db() as c:
        r=c.execute('SELECT * FROM predictions WHERE experiment=? AND user_id=?',(experiment,user_id)).fetchone()
        return dict(r) if r else None


def add(request_id,experiment,user_id,arm,version,share_b,features,prediction,probabilities):
    with db() as c:
        c.execute('INSERT INTO predictions VALUES(?,?,?,?,?,?,?,?,?,?,NULL)',(request_id,datetime.now(timezone.utc).isoformat(),experiment,user_id,arm,version,share_b,json.dumps(features),prediction,json.dumps(probabilities)))


def feedback(request_id,label):
    # Связываем фактическую метку с предсказанием.
    with db() as c:
        row=c.execute('SELECT label FROM predictions WHERE request_id=?',(request_id,)).fetchone()
        if not row: raise KeyError('unknown request')
        if row['label'] is not None and row['label']!=label: raise ValueError('conflicting ground truth')
        c.execute('UPDATE predictions SET label=? WHERE request_id=?',(label,request_id))


def labelled_rows(experiment):
    with db() as c:
        records=c.execute('SELECT * FROM predictions WHERE experiment=? ORDER BY ts',(experiment,)).fetchall()
    return [dict(r,group=r['arm'],probabilities=json.loads(r['probabilities']),features=json.loads(r['features'])) for r in records]
