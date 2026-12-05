# Developed with assistance from OpenAI ChatGPT (GPT-6.2), 5 December 2026.
# ChatGPT assisted with rule design, implementation and evaluation.
import csv
from pathlib import Path
from collections import Counter
ROOT = Path(__file__).resolve().parent
LABELS = ['unacc','acc','good','vgood']

def ordered_rules(row):
    buying, maint, doors, persons, boot, safety = row
    if safety == 'low' or persons == '2': return 'unacc'
    if buying == 'vhigh' and maint in ('vhigh','high'): return 'unacc'
    if maint == 'vhigh' and buying == 'high': return 'unacc'
    if doors == '2' and persons == 'more' and boot == 'small': return 'unacc'
    if buying in ('low','med') and maint in ('low','med'):
        if safety == 'high' and boot != 'small' and doors != '2': return 'vgood'
        if safety == 'high' or boot == 'big': return 'good'
    return 'acc'

def weighted_rules(row):
    buying, maint, doors, persons, boot, safety = row
    if safety == 'low' or persons == '2': return 'unacc'
    cost = {'vhigh':0,'high':1,'med':2,'low':3}
    score = cost[buying] + cost[maint] + {'2':0,'3':1,'4':2,'5more':2}[doors] + {'4':1,'more':2}[persons] + {'small':0,'med':1,'big':2}[boot] + {'med':2,'high':4}[safety]
    if score < 7: return 'unacc'
    if score >= 13 and safety == 'high': return 'vgood'
    if score >= 11: return 'good'
    return 'acc'

def main():
    with (ROOT/'car.data').open() as f: rows = list(csv.reader(f))
    assert len(rows)==1728 and all(len(r)==7 and r[-1] in LABELS for r in rows)
    print('Class distribution:', Counter(r[-1] for r in rows))
    with (ROOT/'predictions.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['buying','maint','doors','persons','lug_boot','safety','actual','ordered','weighted'])
        for r in rows: w.writerow(r+[ordered_rules(r[:-1]),weighted_rules(r[:-1])])
    for fn in (ordered_rules,weighted_rules):
        matrix=Counter((r[-1],fn(r[:-1])) for r in rows)
        print('\n',fn.__name__,'accuracy',sum(matrix[l,l] for l in LABELS)/len(rows))
        print('Rows actual, columns predicted:', LABELS)
        for l in LABELS: print([matrix[l,k] for k in LABELS])
        fs=[]
        for l in LABELS:
            tp=matrix[l,l]; p=tp/max(1,sum(matrix[k,l] for k in LABELS)); r=tp/max(1,sum(matrix[l,k] for k in LABELS)); f=2*p*r/(p+r) if p+r else 0; fs.append(f)
            print(l, 'precision',round(p,4),'recall',round(r,4),'F1',round(f,4))
        print('Macro F1',sum(fs)/4)
if __name__=='__main__': main()
