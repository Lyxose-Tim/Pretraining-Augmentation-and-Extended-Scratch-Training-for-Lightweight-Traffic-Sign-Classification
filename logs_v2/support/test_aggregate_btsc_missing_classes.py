"""Synthetic-only regression tests; loads bootstrap via AST without running analysis.

Default: test the prepared candidate. After applying the patch, pass --source
v2/aggregate.py to test the actual implementation. No image or prediction reads.
"""
import argparse
import ast
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score,confusion_matrix

ROOT=Path(__file__).resolve().parents[2]

def load_bootstrap(path):
    tree=ast.parse(path.read_text())
    function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='bootstrap')
    module=ast.Module(body=[function],type_ignores=[])
    ns={'np':np}
    exec(compile(ast.fix_missing_locations(module),str(path),'exec'),ns)
    return ns['bootstrap'],tree

def legacy_bootstrap(values,classes,draws):
    y,p=values['y_true'],values['y_pred'];mapping={c:i for i,c in enumerate(classes)};k=len(classes)
    code=np.array([mapping[int(a)]*k+mapping[int(b)] for a,b in zip(y,p)],dtype=np.int32)
    result=np.empty(len(draws))
    for index,draw in enumerate(draws):
        matrix=np.bincount(code[draw],minlength=k*k).reshape(k,k)
        denominator=matrix.sum(0)+matrix.sum(1)
        result[index]=np.divide(2*np.diag(matrix),denominator,out=np.zeros(k),where=denominator>0).mean()
    return result

def verify_sklearn(fn,values,classes,draws):
    got=fn(values,classes,draws)
    expected=np.array([f1_score(values['y_true'][d],values['y_pred'][d],labels=classes,average='macro',zero_division=0) for d in draws])
    np.testing.assert_allclose(got,expected,rtol=0,atol=2e-15)
    return len(draws)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'logs_v2/support/aggregate_btsc_candidate.py')
    args=parser.parse_args();fn,tree=load_bootstrap(args.source)
    checks={};sklearn_draws=0
    values={'y_true':np.array([0,0,2,2]),'y_pred':np.array([0,1,2,1])}
    draws=np.array([[0,1,2,3],[0,0,2,2],[1,1,3,3],[0,1,0,1],[2,3,2,3]])
    sklearn_draws+=verify_sklearn(fn,values,[0,2],draws)
    assert fn(values,[0,2],draws)[0]==2/3
    checks['minimal_absent_prediction_class']=True
    rng=np.random.default_rng(20261123)
    absent={9,11,15,26,33,36,48,50,52};classes=[c for c in range(62) if c not in absent]
    y=np.repeat(classes,3);p=rng.integers(0,62,size=len(y));values={'y_true':y,'y_pred':p}
    draws=rng.integers(0,len(y),size=(80,len(y)),dtype=np.int32)
    sklearn_draws+=verify_sklearn(fn,values,classes,draws)
    # Score only the original 53 classes even in bootstrap draws omitting some.
    checks['belgium_53_scored_classes_62_prediction_classes']=True
    sklearn_draws+=verify_sklearn(fn,values,classes[::-1],draws)
    checks['noncontiguous_reordered_labels']=True
    # Preserve the previous GTSRB implementation bit-for-bit for all 43 labels.
    for count in (43,129,1263):
        y=np.arange(count)%43;p=rng.integers(0,43,size=count)
        values={'y_true':y,'y_pred':p};draws=rng.integers(0,count,size=(60,count),dtype=np.int32)
        got=fn(values,list(range(43)),draws);old=legacy_bootstrap(values,list(range(43)),draws)
        assert got.tobytes()==old.tobytes()
        sklearn_draws+=verify_sklearn(fn,values,list(range(43)),draws)
    checks['gtsrb_180_draws_bitwise_unchanged']=True
    # Execute the exact cm expression from the candidate within a synthetic cfg.
    assignments=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='cm' for t in n.targets)]
    assert len(assignments)==1
    expression=compile(ast.Expression(assignments[0].value),str(args.source),'eval')
    values={'y_true':np.array([0,0,2,2]),'y_pred':np.array([0,9,2,52])}
    cm=eval(expression,{'confusion_matrix':confusion_matrix,'values':values,'cfg':{'num_classes':62},'classes':[0,2]})
    assert cm.shape==(62,62) and cm.sum()==4 and cm[0,9]==1 and cm[2,52]==1
    checks['full_62_class_confusion_preserves_all_errors']=True
    result={'status':'PASS','source':str(args.source),'checks':checks,'sklearn_comparison_draws':sklearn_draws}
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
