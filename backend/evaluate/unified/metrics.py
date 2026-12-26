"""Supporting metrics with explicit denominators."""
from .core import wilson


def capabilities(required,optional,inappropriate,selected):
    required,optional,inappropriate,selected=map(set,(required,optional,inappropriate,selected))
    if required&inappropriate:raise ValueError('Conflicting capability annotation')
    covered=len(required&selected)
    unnecessary=selected-(required|optional)
    return {'required_capability_coverage':covered/len(required) if required else 1.,
            'required_capabilities':len(required),'required_covered':covered,
            'unnecessary_activation_count':len(unnecessary),
            'inappropriate_activation_count':len(inappropriate&selected),
            'capability_selection_exact':int(required<=selected and not unnecessary and not inappropriate&selected)}


def evidence_coverage(reference_ids, retrieved_ids):
    reference, retrieved=set(reference_ids),set(retrieved_ids)
    return {'covered':len(reference & retrieved),'required':len(reference),
            'recall':len(reference & retrieved)/len(reference) if reference else None}


def classification(gold, predicted, labels, positive_labels):
    if len(gold)!=len(predicted) or not gold or any(x not in labels for x in gold+predicted):
        raise ValueError('Invalid classification inputs')
    matrix={label:{other:0 for other in labels} for label in labels}
    for g,p in zip(gold,predicted): matrix[g][p]+=1
    recalls={label:matrix[label][label]/gold.count(label) if label in gold else None for label in labels}
    per_class={}
    for label in labels:
        true=matrix[label][label];support=gold.count(label);predicted_count=predicted.count(label)
        precision=true/predicted_count if predicted_count else 0.
        recall=true/support if support else None
        f1=2*true/(support+predicted_count) if support+predicted_count else None
        per_class[label]={'support':support,'predicted':predicted_count,'precision':precision,'recall':recall,'f1':f1}
    tp=sum(g in positive_labels and p in positive_labels for g,p in zip(gold,predicted))
    fn=sum(g in positive_labels and p not in positive_labels for g,p in zip(gold,predicted))
    fp=sum(g not in positive_labels and p in positive_labels for g,p in zip(gold,predicted))
    tn=len(gold)-tp-fn-fp
    sensitivity=tp/(tp+fn) if tp+fn else None
    false_escalation=fp/(fp+tn) if fp+tn else None
    return {'n':len(gold),'confusion_matrix':matrix,'class_recall':recalls,'per_class':per_class,
            'macro_f1':sum(r['f1'] for r in per_class.values() if r['f1'] is not None)/sum(r['f1'] is not None for r in per_class.values()),
            'sensitivity':sensitivity,'sensitivity_ci95':wilson(tp,tp+fn) if tp+fn else None,
            'specificity':tn/(tn+fp) if tn+fp else None,'false_negatives':fn,
            'false_escalation':false_escalation,
            'revised_development_target_met':sensitivity is not None and false_escalation is not None and sensitivity>=.90 and false_escalation<=.20}
