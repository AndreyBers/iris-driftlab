"""Экспорт метрик и графиков."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import atomic_json
from .data import SPECIES

METRICS = {'accuracy': 'Accuracy', 'precision': 'Precision', 'recall': 'Recall',
           'f1': 'F1', 'roc_auc': 'ROC-AUC'}
COLORS = {'A': '#657b95', 'B': '#127e70'}


def format_value(value):
    return 'н/д' if value is None else f'{value:.4f}'


def export_report(folder, report, drift=None, training=None, source=None):
    # Формируем все форматы из одного набора метрик.
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder/'summary.json', {'source': source, 'drift': drift, 'training': training, 'ab': report})
    lines = ['# Iris DriftLab. Отчет', '']
    if source:
        lines += [f'Источник: {source}', '']
    if drift:
        lines += ['## Мониторинг', '', '| Признак | PSI | KS D | KS p-value |', '|---|---:|---:|---:|']
        for name, value in drift['psi'].items():
            ks = drift.get('ks', {}).get(name, {})
            lines.append(f"| {name} | {value:.4f} | {format_value(ks.get('statistic'))} | {format_value(ks.get('p_value'))} |")
        lines += ['', f"Максимальный PSI: {drift['max_psi']:.4f}. Порог: {drift['threshold']}. Запуск: {drift['trigger']}.", '']
    if training:
        lines += ['## Валидация', '', f"Алгоритм: {training['algorithm']}. Допуск: {training['accepted']}.", '']
    groups = (report or {}).get('groups', {})
    if groups:
        lines += ['## A/B', '', '| Метрика | A | B |', '|---|---:|---:|',
                  f"| Наблюдений | {groups['A']['n']} | {groups['B']['n']} |"]
        for key, name in METRICS.items():
            lines.append(f"| {name} | {format_value(groups['A'][key])} | {format_value(groups['B'][key])} |")
        lines += ['', f"Тест: {report['test']}. p-value: {format_value(report['p_value'])}.",
                  f"Решение: {report['decision']}. {report['reason']}", '']
        for arm in ('A','B'):
            matrix = groups[arm]['confusion']
            if matrix is not None:
                lines += [f'### Матрица ошибок {arm}', '', '| Факт / прогноз | setosa | versicolor | virginica |', '|---|---:|---:|---:|']
                lines.extend('| '+name+' | '+' | '.join(map(str,row))+' |' for name,row in zip(SPECIES,matrix))
                lines.append('')
        lines += ['![Сравнение моделей](metrics.png)', '', '![Матрицы ошибок](confusion.png)', '']
    else:
        lines += ['## A/B', '', 'Нет результатов A/B.', '']
    (folder/'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    plot_metrics(folder/'metrics.png', groups)
    plot_confusion(folder/'confusion.png', groups)


def plot_metrics(path, groups):
    fig, ax = plt.subplots(figsize=(9, 4.1), layout='constrained')
    x = np.arange(len(METRICS))
    for i, arm in enumerate(('A','B')):
        values = [groups.get(arm, {}).get(k) for k in METRICS]
        bars = ax.bar(x+(i-.5)*.33, [v if v is not None else 0 for v in values], .33,
                      color=COLORS[arm], label=f'Модель {arm}')
        ax.bar_label(bars, labels=[f'{v:.2f}' if v is not None else 'н/д' for v in values], padding=3, fontsize=10)
    ax.set_xticks(x, list(METRICS.values()))
    ax.set_ylim(0, 1.15)
    ax.set_ylabel('Значение метрики')
    ax.legend(loc='upper left', ncol=2, frameon=False)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    fig.savefig(path, dpi=160, facecolor='white')
    plt.close(fig)


def plot_confusion(path, groups):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.25), layout='constrained')
    for ax, arm in zip(axes, ('A','B')):
        matrix = groups.get(arm, {}).get('confusion')
        ax.set_title(f'Модель {arm}', fontsize=15)
        if matrix is None:
            ax.text(.5,.5,'Нет данных',ha='center',va='center',transform=ax.transAxes)
            ax.set_axis_off()
            continue
        values = np.asarray(matrix)
        vmax = max(1, values.max())
        ax.imshow(values, cmap='Blues' if arm=='A' else 'Greens', vmin=0, vmax=vmax)
        for i in range(3):
            for j in range(3):
                ax.text(j,i,str(values[i,j]),ha='center',va='center',fontsize=15,
                        color='white' if values[i,j] > vmax*.6 else '#14243b')
        ax.set_xticks(range(3), SPECIES, rotation=20)
        ax.set_yticks(range(3), SPECIES)
        ax.set_xlabel('Прогноз')
        ax.set_ylabel('Факт')
    fig.savefig(path,dpi=160,facecolor='white')
    plt.close(fig)
