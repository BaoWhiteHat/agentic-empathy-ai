"""Agreement calculations for independently prompted automated annotation passes."""
from collections import Counter


def agreement(first,second):
    if len(first)!=len(second) or not first:raise ValueError('Invalid annotation pairs')
    n=len(first);a=Counter(first);b=Counter(second)
    observed=sum(x==y for x,y in zip(first,second))/n
    expected=sum(a[k]*b[k] for k in a.keys()|b.keys())/(n*n)
    return {'n':n,'agreement':observed,'cohen_kappa':(observed-expected)/(1-expected) if expected<1 else None,
            'constant_label_limitation':expected==1}


def report(records):
    result={'category':agreement([r['annotations']['A']['category'] for r in records],
                                  [r['annotations']['B']['category'] for r in records])}
    for capability in ('retrieval','memory','personalization'):
        result[capability]=agreement([capability in r['annotations']['A']['required_capabilities'] for r in records],
                                     [capability in r['annotations']['B']['required_capabilities'] for r in records])
    return result
