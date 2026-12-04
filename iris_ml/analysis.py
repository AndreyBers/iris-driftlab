"""Статистическая проверка A/B."""
from scipy.stats import chi2_contingency, fisher_exact
from .data import LABELS
from .metrics import metrics


def ab_report(rows, min_n=10, alpha=.05, min_recall=.75):
    # Одно размеченное предсказание на пользователя.
    groups = {g:[r for r in rows if r['group']==g and r['label'] is not None] for g in ('A','B')}
    results = {g:metrics([r['label'] for r in rr], [r['prediction'] for r in rr], [r['probabilities'] for r in rr]) for g,rr in groups.items()}
    a,b = results['A'],results['B']
    table = [[sum(r['label']==r['prediction'] for r in groups[g]), sum(r['label']!=r['prediction'] for r in groups[g])] for g in ('A','B')]
    p, method = None, 'insufficient data'
    if a['n'] and b['n']:
        if any(sum(row[i] for row in table)==0 for i in (0,1)):
            p, method = 1., 'Fisher exact (constant outcome)'
        else:
            _, p_chi, _, expected = chi2_contingency(table, correction=False)
            if (expected >= 5).all(): p, method = float(p_chi), 'Chi-square'
            else: p, method = float(fisher_exact(table, alternative='two-sided').pvalue), 'Fisher exact'
    enough = a['n']>=min_n and b['n']>=min_n and all(set(r['label'] for r in groups[g])==set(LABELS) for g in groups)
    # Проверка значимости, accuracy и recall.
    passed = bool(enough and p is not None and p < alpha and b['accuracy']>a['accuracy'] and b['recall']>=max(min_recall,a['recall']))
    return {'groups':results, 'contingency':table,'p_value':p,'test':method,'alpha':alpha,'min_n':min_n,
            'enough':enough,'decision':'promote' if passed else ('retain' if enough else 'insufficient'),
            'reason': 'B is significantly better and recall gate passed' if passed else ('No proven improvement or recall gate failed' if enough else 'Not enough labelled observations / missing classes')}
