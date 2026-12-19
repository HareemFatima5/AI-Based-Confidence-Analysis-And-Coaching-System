"""Transparent recording-level metrics and participant-cluster bootstrap."""
from __future__ import annotations
import math
import random
import re
import statistics as st
import unicodedata
from collections import defaultdict
from .manifest import CLASSES

def ratio(n,d): return n/d if d else None
def matrix(y,p,labels=CLASSES):
    return [[sum(a==i and b==j for a,b in zip(y,p)) for j in labels] for i in labels]
def classification(y,p,labels=CLASSES):
    if not y: return None
    if len(y)!=len(p) or any(v not in labels for v in (*y,*p)): raise ValueError("Invalid class inputs")
    cm=matrix(y,p,labels); n=len(y); supports=[sum(row) for row in cm]
    recalls=[]; precisions=[]; f1=[]
    for i in range(len(labels)):
        tp=cm[i][i]; predicted=sum(row[i] for row in cm)
        recalls.append(tp/supports[i] if supports[i] else 0.)
        precisions.append(tp/predicted if predicted else 0.)
        f1.append(2*tp/(supports[i]+predicted) if supports[i]+predicted else 0.)
    return {"n":n,"accuracy":sum(cm[i][i] for i in range(len(labels)))/n,
            "balanced_accuracy":st.mean(recalls[i] for i,v in enumerate(supports) if v),
            "macro_precision":st.mean(precisions),"macro_recall":st.mean(recalls),"macro_f1":st.mean(f1),
            "class_order":list(labels),"confusion_matrix":cm,"class_support":dict(zip(labels,supports)),
            "per_class":{k:{"precision":precisions[i],"recall":recalls[i],"f1":f1[i],"support":supports[i]} for i,k in enumerate(labels)}}
def regression(y,p):
    if not y: return None
    err=[b-a for a,b in zip(y,p)]
    return {"n":len(y),"mae":st.mean(abs(x) for x in err),"rmse":math.sqrt(st.mean(x*x for x in err)),"bias":st.mean(err)}
def quantile(values,q):
    s=sorted(values); i=q*(len(s)-1); j=int(i)
    return s[j]+(s[min(j+1,len(s)-1)]-s[j])*(i-j)
def cluster_ci(records, metric, *, iterations=1000, seed=42):
    """records=(participant, truth, predicted); bootstrap entire participants."""
    groups=defaultdict(list)
    for g,y,p in records: groups[g].append((y,p))
    keys=sorted(groups)
    if len(keys)<2 or iterations<=0: return None
    rng=random.Random(seed); values=[]
    for _ in range(iterations):
        pairs=[pair for g in rng.choices(keys,k=len(keys)) for pair in groups[g]]
        v=metric([a for a,b in pairs],[b for a,b in pairs])
        if v is not None and math.isfinite(v): values.append(v)
    return {"low":quantile(values,.025),"high":quantile(values,.975),"resamples":len(values),"participants":len(keys)} if values else None

def words(s):
    s=unicodedata.normalize("NFKC",s).casefold().replace("’","'")
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*",s,re.UNICODE)
def edit_counts(reference,hypothesis):
    """Minimum-edit distance; deterministic ties prefer substitution, deletion, insertion."""
    ref,hyp=words(reference),words(hypothesis)
    if not ref: return None
    # Keep one row of (cost, substitutions, deletions, insertions).
    prev=[(i,0,0,i) for i in range(len(hyp)+1)]
    for i,a in enumerate(ref,1):
        curr=[(i,0,i,0)]
        for j,b in enumerate(hyp,1):
            c,s,d,ins=prev[j-1]
            if a==b: curr.append((c,s,d,ins));continue
            cc,ss,dd,ii=prev[j]; dc,ds,ddd,di=curr[j-1]
            candidates=[(c+1,s+1,d,ins),(cc+1,ss,dd+1,ii),(dc+1,ds,ddd,di+1)]
            curr.append(min(candidates,key=lambda x:x[0]))
        prev=curr
    cost,s,d,i=prev[-1]
    return {"words":len(ref),"edits":cost,"substitutions":s,"deletions":d,"insertions":i,"wer":cost/len(ref)}
def agreement(rows, same_raters=False):
    from itertools import combinations
    pairs=[(a,b) for r in rows for a,b in combinations(r.raw_raters.values(),2)]
    result={"recordings_with_multiple_ratings":sum(len(r.raw_raters)>=2 for r in rows),
            "within_recording_pairs":len(pairs),
            "pairwise_exact_agreement":ratio(sum(a==b for a,b in pairs),len(pairs)),
            "mean_pairwise_absolute_difference":st.mean(abs(a-b) for a,b in pairs) if pairs else None}
    # ICC(2,1) assumes the same raters rated all included recordings, interval-like scale.
    if same_raters:
        columns=sorted({k for r in rows for k in r.raw_raters})
        table=[[r.raw_raters[k] for k in columns] for r in rows if len(columns)>=2 and all(k in r.raw_raters for k in columns)]
        n,k=len(table),len(columns)
        icc=None
        if n>=2 and k>=2:
            rowm=[st.mean(r) for r in table]; colm=[st.mean(c) for c in zip(*table)]; gm=st.mean(rowm)
            msr=k*sum((x-gm)**2 for x in rowm)/(n-1)
            msc=n*sum((x-gm)**2 for x in colm)/(k-1)
            mse=sum((table[i][j]-rowm[i]-colm[j]+gm)**2 for i in range(n) for j in range(k))/((n-1)*(k-1))
            denom=msr+(k-1)*mse+k*(msc-mse)/n
            icc=(msr-mse)/denom if denom>0 else None
        result.update(icc_2_1=icc,icc_complete_recordings=n,icc_raters=k)
    return result
