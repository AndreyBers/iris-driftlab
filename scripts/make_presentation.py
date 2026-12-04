"""Формирование презентации проекта."""
from pathlib import Path
import json
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
R=json.loads((ROOT/'reports/evaluation/result.json').read_text())
prs=Presentation(); prs.slide_width=Inches(13.333); prs.slide_height=Inches(7.5)
NAVY='14243B'; TEAL='127E70'; LIGHT='EEF3F8'; WHITE='FFFFFF'; MUTED='60748A'; GOLD='B96620'; PALE='DCEEE9'; LINE='D5E0EB'
def rgb(v): return RGBColor.from_string(v)
def box(s,x,y,w,h,fill=WHITE,line=None):
    p=s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x),Inches(y),Inches(w),Inches(h)); p.fill.solid();p.fill.fore_color.rgb=rgb(fill);p.line.fill.background() if not line else None
    if line:p.line.color.rgb=rgb(line)
    return p
def tx(s,x,y,w,h,txt,size=20,color=NAVY,bold=False,align=None):
    shape=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)); f=shape.text_frame;f.clear();f.word_wrap=True;f.margin_left=Inches(.04);f.margin_right=Inches(.04);f.margin_top=Inches(.03);f.margin_bottom=Inches(.02)
    for i,line in enumerate(txt.split('\n')):
        p=f.paragraphs[0] if i==0 else f.add_paragraph();p.text=line;p.font.name='Aptos';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=rgb(color);p.space_after=Pt(5)
        if align:p.alignment=align
    return shape
def slide(title,sub=None):
    s=prs.slides.add_slide(prs.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=rgb(LIGHT)
    box(s,0,0,13.333,.14,TEAL);tx(s,.5,.28,12.3,.52,title,30,NAVY,True)
    if sub:tx(s,.55,.92,12.1,.39,sub,14,MUTED)
    box(s,.5,7.14,12.33,.012,LINE);tx(s,12.08,7.19,.7,.23,f'{len(prs.slides):02}',10,MUTED,align=PP_ALIGN.RIGHT)
    return s
def card(s,x,y,w,h,heading,body,accent=TEAL):
    box(s,x,y,w,h,WHITE,LINE);box(s,x,y,.07,h,accent);tx(s,x+.17,y+.15,w-.35,.4,heading,19,accent,True);tx(s,x+.17,y+.65,w-.35,h-.76,body,17,NAVY)
def pic(s,path,x,y,w,h):
    im=Image.open(path); scale=min(w/im.width,h/im.height); ww=im.width*scale;hh=im.height*scale
    s.shapes.add_picture(str(path),Inches(x+(w-ww)/2),Inches(y+(h-hh)/2),width=Inches(ww),height=Inches(hh))
def stat(s,x,y,w,num,label,accent=TEAL):
    box(s,x,y,w,1.42,WHITE,LINE);tx(s,x+.17,y+.17,w-.34,.7,num,32,accent,True);tx(s,x+.17,y+.94,w-.34,.4,label,14,MUTED)
# Титульный слайд.
s=prs.slides.add_slide(prs.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=rgb(NAVY)
box(s,.5,.65,.1,5.9,TEAL);tx(s,.83,.72,11.9,.45,'MLOPS  /  ЖИЗНЕННЫЙ ЦИКЛ МОДЕЛИ',17,'8CD7C8',True)
tx(s,.83,1.48,11.7,1.22,'Iris DriftLab',60,WHITE,True);tx(s,.85,2.88,11.4,1.35,'Автоматическое переобучение классификатора\nпри изменении распределения данных',29,WHITE)
tx(s,.85,4.62,11.5,.7,'Python  /  Airflow  /  PyCaret  /  MLflow  /  Flask',23,'A8BDD5',True)

s=slide('Задача и данные','Классификация трех видов Iris по четырем числовым признакам')
for i,(n,l) in enumerate([('48','Reference'),('48','Current'),('24','Validation'),('30','A/B')]):stat(s,.55+i*3.1,1.5,2.93,n,l)
card(s,.55,3.2,6.0,2.72,'Задача','Поддерживать качество классификации при изменении распределений признаков.\nОбновлять модель после проверки качества.')
card(s,6.72,3.2,6.06,2.72,'Данные','Длина и ширина чашелистика и лепестка.\nКлассы: setosa, versicolor, virginica.\nПараметр strength регулирует значения измерений.')
tx(s,.6,6.22,12.1,.55,'150 исходных записей, фиксированное разбиение без пересечений.',16,MUTED)

s=slide('Архитектура','При старте: MLflow, начальная Production-модель, Flask')
steps=[('Мониторинг','PSI / KS\nCLI или DAG'),('PyCaret','6 алгоритмов\nCV weighted F1'),('MLflow','Валидация\nStaging'),('Flask','A/B-трафик\nSQLite'),('Решение','Метрики\np-value')]
for i,(a,b) in enumerate(steps):
    x=.55+i*2.47;box(s,x,1.75,2.33,2.05,WHITE,LINE);tx(s,x+.11,1.92,2.12,.35,f'0{i+1}',16,TEAL,True);tx(s,x+.11,2.32,2.13,.45,a,22,NAVY,True);tx(s,x+.11,2.9,2.13,.73,b,15,MUTED)
card(s,.55,4.12,6.0,2.05,'PSI ≤ 0,2','Переобучение пропускается. Активная модель сохраняется.')
card(s,6.72,4.12,6.06,2.05,'PSI > 0,2','Фиксируется пакет данных, запускается подбор модели и проверка качества.',GOLD)

s=slide('Мониторинг Data Drift','PSI определяет запуск переобучения; KS оценивает различия распределений')
stat(s,.55,1.48,3.35,f"{R['normal']['max_psi']:.3f}",'strength=0');stat(s,4.08,1.48,3.35,f"{R['drift']['max_psi']:.3f}",'strength=1',GOLD)
for i,(f,v) in enumerate(R['drift']['psi'].items()):
    y=3.24+i*.62;tx(s,.62,y,2.25,.36,f,16);box(s,2.72,y+.06,3.2,.22,'DCE5EE');box(s,2.72,y+.06,3.2*v/1.5,.22,GOLD if v>.2 else TEAL);box(s,2.72+3.2*.2/1.5,y+.01,.025,.32,NAVY);tx(s,6.05,y,1,.36,f'{v:.3f}',15,NAVY,True)
box(s,7.65,1.48,5.13,4.85,WHITE,LINE);tx(s,7.82,1.65,4.8,.46,'KS по признакам',21,TEAL,True)
for x,t,w in [(7.83,'Признак',2.4),(10.2,'D',.9),(11.22,'p-value',1.25)]:tx(s,x,2.35,w,.35,t,15,MUTED,True)
for i,(f,k) in enumerate(R['drift']['ks'].items()):
    y=2.9+i*.62;tx(s,7.83,y,2.4,.4,f,15);tx(s,10.2,y,.9,.4,f"{k['statistic']:.3f}",15);tx(s,11.22,y,1.25,.4,f"{k['p_value']:.4f}",15)
tx(s,7.83,5.65,4.7,.45,'KS не меняет порог запуска.',15,MUTED)

s=slide('Airflow DAG','iris_drift_retraining  /  ежедневный и ручной запуск DAG')
for i,(a,b) in enumerate([('monitor_psi','Проверка Production\nPSI и KS\nПроверка нового пакета'),('pycaret_automl','Сравнение моделей\nВнешняя валидация\nСохранение результата'),('register_staging','Регистрация кандидата\nФиксация версий A/B')]):
    card(s,.55+i*4.15,1.55,3.98,2.65,a,b)
card(s,.55,4.55,6.0,1.94,'Условный запуск','ShortCircuit: если drift отсутствует, следующие задачи пропускаются.')
card(s,6.72,4.55,6.06,1.94,'Контроль состояния','DAG и Python CLI используют общие этапы. Повторный пакет и активный Staging блокируют новый цикл.')

s=slide('PyCaret AutoML','Шесть алгоритмов, три блока кросс-валидации, weighted F1')
for i,row in enumerate(R['training']['leaderboard']):
    y=1.5+i*.62;tx(s,.58,y,2.57,.4,row['model'],16,NAVY,i==0);box(s,3.0,y+.09,3.52,.23,'DCE5EE');box(s,3.0,y+.09,3.52*row['f1_weighted'],.23,TEAL if i==0 else '7894AE');tx(s,6.6,y,.92,.4,f"{row['f1_weighted']:.3f}",16,NAVY,True)
a,b=R['training']['baseline'],R['training']['candidate']
card(s,7.65,1.47,5.13,3.76,'Независимая валидация',f"Accuracy: {a['accuracy']:.2%} → {b['accuracy']:.2%}\nMacro F1: {a['f1']:.2%} → {b['f1']:.2%}\nКандидат проходит пороги качества.")
tx(s,.6,5.54,12.08,.67,'setup → compare_models → finalize_model → save_model\nЛогирование параметров и метрик в MLflow.',18,NAVY)
tx(s,.6,6.55,12.1,.36,'Численные результаты: оценка моделей на Iris (scikit-learn).',13,MUTED)

s=slide('MLflow Model Registry','Управление стадиями и эталонной выборкой')
card(s,.55,1.5,6.0,2.35,'Production','При старте обучается Logistic Regression, если Production отсутствует.\nПовторный запуск использует сохраненную версию.')
card(s,6.72,1.5,6.06,2.35,'Staging','Новая версия допускается после независимой валидации.\nМетрики, параметры и артефакты.',GOLD)
card(s,.55,4.15,6.0,2.25,'Promote','B становится Production, прежняя версия архивируется. Эталон обновляется.')
card(s,6.72,4.15,6.06,2.25,'Retain','A остается Production, B архивируется. Эталон остается прежним.',GOLD)

s=slide('Flask: маршрутизация A/B','Динамическая доля B, неизменное назначение существующего пользователя')
box(s,.55,1.5,6.0,2.25,WHITE,LINE);tx(s,.75,1.68,5.6,.45,'Распределение запросов',20,TEAL,True)
box(s,.76,2.32,5.58*.7,.55,'657B95');box(s,.76+5.58*.7,2.32,5.58*.3,.55,TEAL);tx(s,.8,2.4,3.5,.37,'A 70%',17,WHITE,True);tx(s,4.69,2.4,1.55,.37,'B 30%',17,WHITE,True)
tx(s,.76,3.09,5.58,.4,'Доля настраивается через панель и API.',15,MUTED)
card(s,6.72,1.5,6.06,2.25,'Маршрутизация','SHA-256 от user_id и ID эксперимента. SQLite хранит назначение и версию модели.')
card(s,.55,4.02,6.0,2.38,'POST /api/predict','Признаки и user_id. Возвращает request_id, группу, версию, прогноз и вероятности.')
card(s,6.72,4.02,6.06,2.38,'POST /api/feedback','Фактическая метка связывается с запросом. Повторная метка не увеличивает выборку.')

s=slide('Панель мониторинга','Состояние модели, распределения, показатели качества и A/B')
pic(s,ROOT/'docs/screenshots/dashboard.png',.55,1.25,6.35,5.77)
card(s,7.1,1.55,5.68,1.6,'Мониторинг','PSI, KS D и p-value по каждому признаку.')
card(s,7.1,3.36,5.68,1.6,'Управление','Настройка strength и доли B, состояние моделей и ссылки на сервисы.')
card(s,7.1,5.17,5.68,1.6,'Отчеты','HTML, Markdown, JSON, CSV и PNG.')

s=slide('Сравнение моделей A и B','30 размеченных наблюдений: 17 в A, 13 в B')
pic(s,ROOT/'reports/evaluation/metrics.png',.55,1.35,6.2,4.64)
pic(s,ROOT/'reports/evaluation/confusion.png',6.82,1.35,6.0,4.64)
tx(s,.6,6.04,12.1,.47,'Accuracy: 70,59% → 92,31%. Macro recall: 79,17% → 93,33%.',19,TEAL,True)
tx(s,.6,6.62,12.1,.32,'Источник: reports/evaluation, оценка моделей на Iris (scikit-learn).',13,MUTED)

s=slide('Статистическая проверка и решение','Перевод в Production только при доказанном улучшении')
stat(s,.55,1.47,3.9,'+21,72 п.п.','Прирост Accuracy');stat(s,4.72,1.47,3.9,'0,1961','Fisher exact p-value',GOLD);stat(s,8.88,1.47,3.9,'0,05','Уровень значимости')
card(s,.55,3.2,6.0,3.13,'Условия допуска','• Достаточное число наблюдений\n• Accuracy B выше A\n• Recall B не ниже A и 0,75\n• p-value < 0,05')
card(s,6.72,3.2,6.06,3.13,'Решение: RETAIN','Рост Accuracy не подтвержден статистически.\nМодель A сохраняет статус Production.\nРазмер выборки ограничивает мощность теста.',GOLD)

s=slide('Запуск и структура репозитория','Один requirements.txt, автоматическая инициализация модели')
box(s,.55,1.48,6.15,4.94,WHITE,LINE);tx(s,.75,1.67,5.75,.43,'Команды',20,TEAL,True)
for i,(a,b) in enumerate([('install','Создание .venv и установка'),('start','MLflow, Production, Flask'),('trigger','Запуск пайплайна'),('replay','Передача запросов и меток'),('finish','Решение по A/B'),('export','Отчеты и графики')]):
    y=2.25+i*.61;tx(s,.76,y,1.7,.38,a,17,TEAL,True);tx(s,2.47,y,3.9,.4,b,16)
box(s,6.9,1.48,5.88,4.94,WHITE,LINE);tx(s,7.1,1.67,5.48,.43,'Модули',20,TEAL,True)
for i,(a,b) in enumerate([('iris_ml/','Данные, drift, AutoML, Registry, A/B'),('dags/','Оркестрация'),('scripts/','Управление и экспорт'),('templates/','Панель'),('tests/','Автоматические проверки'),('reports/','Результаты')]):
    y=2.25+i*.61;tx(s,7.12,y,1.4,.38,a,16,TEAL,True);tx(s,8.58,y,3.96,.5,b,15)
tx(s,.61,6.58,12.1,.44,'python scripts/manage.py install     /     python scripts/manage.py start',16,GOLD,True)
output=ROOT/'docs'/'Iris_DriftLab_демонстрация.pptx';prs.save(output);print(output)
