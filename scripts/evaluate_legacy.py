#!/usr/bin/env python
import argparse, csv, hashlib, json, sys, time
from pathlib import Path
import torch, yaml
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, recall_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets.gtsrb import GTSRB
from models.models import make_model
ROOT=Path(__file__).resolve().parents[1]
def sha256(path):
 h=hashlib.sha256()
 with open(path,"rb") as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def code_fingerprint():
 h=hashlib.sha256()
 for p in [ROOT/"scripts/evaluate_legacy.py",ROOT/"datasets/gtsrb.py",ROOT/"models/models.py",ROOT/"configs/base.yaml"]: h.update(p.read_bytes())
 return h.hexdigest()
def metrics(y,p):
 return {"accuracy":float(accuracy_score(y,p)),"macro_f1":float(f1_score(y,p,labels=list(range(43)),average="macro",zero_division=0)),"class14_recall":float(recall_score(y,p,labels=[14],average="macro",zero_division=0)),"class14_f1":float(f1_score(y,p,labels=[14],average="macro",zero_division=0)),"class14_support":int(sum(int(v)==14 for v in y)),"n":len(y)}
def main():
 ap=argparse.ArgumentParser(); ap.add_argument("--allowlist",required=True); ap.add_argument("--variants",default="V000,V100,V111"); ap.add_argument("--seeds",default="42"); ap.add_argument('--model',default='mobilenet_v3_small'); ap.add_argument('--config'); a=ap.parse_args()
 cfg=yaml.safe_load(open(a.config or ROOT/"configs/base.yaml")); allow=json.loads(Path(a.allowlist).read_text()); excluded={x["test"]["sample_id"] for x in allow["overlaps"]}; outdir=ROOT/"results/aggregate/predictions"; outdir.mkdir(parents=True,exist_ok=True); ds=GTSRB(ROOT/"data/manifests/test.csv",cfg,False); dl=DataLoader(ds,batch_size=128,shuffle=False,num_workers=4); device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); records=[]
 for variant in a.variants.split(","):
  for seed in [int(x) for x in a.seeds.split(",")]:
   rid=f"{variant}_s{seed}"; ckpath=ROOT/"results/runs"/rid/"checkpoints/best.pt"
   if not ckpath.exists(): raise FileNotFoundError(ckpath)
   ckhash=sha256(ckpath); model=make_model(a.model, bool(cfg.get('pretrained', False)), int(cfg.get('num_classes',43))); ck=torch.load(ckpath,map_location=device,weights_only=False); model.load_state_dict(ck["model"]); model.to(device).eval(); rows=[]; started=time.time()
   with torch.inference_mode():
    for x,yy,meta in dl:
     prob=torch.softmax(model(x.to(device)),1).cpu().numpy(); pp=prob.argmax(1)
     for j in range(len(yy)):
      sample=str(meta["sample_id"][j]); true=int(yy[j]); rows.append({"sample_id":sample,"group_id":None,"true_label":true,"predicted_label":int(pp[j]),"probabilities":[float(v) for v in prob[j]],"condition":"clean","corruption_seed":None,"training_seed":seed,"variant":variant,"checkpoint_hash":ckhash,"dataset":"GTSRB","dataset_view":"test_official_full"})
   predpath=outdir/f"{rid}.jsonl"; predpath.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows)); y=[r["true_label"] for r in rows]; p=[r["predicted_label"] for r in rows]; y2=[r["true_label"] for r in rows if r["sample_id"] not in excluded]; p2=[r["predicted_label"] for r in rows if r["sample_id"] not in excluded]; summary={"run_id":rid,"variant":variant,"seed":seed,"checkpoint_hash":ckhash,"code_fingerprint":code_fingerprint(),"prediction_file":str(predpath),"dataset_views":{"test_official_full":metrics(y,p),"test_nonoverlap_sensitivity":metrics(y2,p2)},"excluded_test_sample_ids":sorted(excluded),"excluded_count":len(excluded),"elapsed_seconds":time.time()-started}; (outdir/f"{rid}.summary.json").write_text(json.dumps(summary,indent=2)); records.append(summary)
 out=ROOT/"results/aggregate/test_results_extended.csv"; fields=["variant","seed","run_id","checkpoint_hash","dataset_view","test_accuracy","test_macro_f1","class14_recall","class14_f1","class14_support","n","excluded_count","allowlist_sha256","evaluation_code_fingerprint"]
 existing=[]
 if out.exists():
  with open(out,newline="") as f: existing=list(csv.DictReader(f))
 keys={(r.get("run_id"),r.get("dataset_view"),r.get("checkpoint_hash")) for r in existing}
 for s in records:
  for view,m in s["dataset_views"].items():
   row={"variant":s["variant"],"seed":s["seed"],"run_id":s["run_id"],"checkpoint_hash":s["checkpoint_hash"],"dataset_view":view,"test_accuracy":m["accuracy"],"test_macro_f1":m["macro_f1"],"class14_recall":m["class14_recall"],"class14_f1":m["class14_f1"],"class14_support":m["class14_support"],"n":m["n"],"excluded_count":s["excluded_count"] if view!="test_official_full" else 0,"allowlist_sha256":allow["allowlist_sha256"],"evaluation_code_fingerprint":s["code_fingerprint"]}; key=(row["run_id"],row["dataset_view"],row["checkpoint_hash"]);
   if key not in keys: existing.append(row); keys.add(key)
 tmp=out.with_suffix(".tmp");
 with open(tmp,"w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(existing); f.flush()
  import os; os.fsync(f.fileno())
 import os; os.replace(tmp,out); print(json.dumps({"output":str(out),"runs":records},indent=2))
if __name__=="__main__": main()
