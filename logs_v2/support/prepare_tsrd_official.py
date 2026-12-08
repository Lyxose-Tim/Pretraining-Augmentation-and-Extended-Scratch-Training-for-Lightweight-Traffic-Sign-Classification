"""Fetch the official TSRD train/test archives and audit the preregistered split."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv,hashlib,io,json,os,stat,sys,time,urllib.parse,urllib.request,zipfile
from collections import Counter,defaultdict
from PIL import Image
ROOT=Path('/root/experiments/traffic_signs');sys.path.insert(0,str(ROOT))
from v2.common import atomic_json,atomic_text,atomic_csv,record_step,utc,sha
DEST=Path('/root/rivermind-data/tsrd');BASE='https://nlpr.ia.ac.cn/PAL/TRAFFICDATA/'
FILES=['tsrd-train.zip','TSRD-Test.zip','TSRD-Train Annotation.zip','TSRD-Test Annotation.zip']
def fetch(name):
    target=DEST/name;url=BASE+urllib.parse.quote(name)
    request=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
    if not target.exists():
        with urllib.request.urlopen(request,timeout=60) as response,target.with_suffix('.zip.partial').open('wb') as out:
            if response.status!=200:raise RuntimeError('Expected full HTTP response')
            expected=response.headers.get('Content-Length');count=0
            while True:
                block=response.read(1024*1024)
                if not block:break
                out.write(block);count+=len(block)
            if expected and count!=int(expected):raise RuntimeError('Incomplete download '+name)
            out.flush();os.fsync(out.fileno())
        os.replace(target.with_suffix('.zip.partial'),target)
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None:raise RuntimeError('ZIP CRC failed '+name)
        for m in z.infolist():
            out=(DEST/m.filename).resolve()
            if not out.is_relative_to(DEST.resolve()) or stat.S_ISLNK(m.external_attr>>16):raise RuntimeError('Unsafe member')
        # Separate official split archives: train/test reuse some basenames.
        split_dir='train' if name=='tsrd-train.zip' else 'test' if name=='TSRD-Test.zip' else None
        z.extractall(DEST/'images'/split_dir if split_dir else DEST)
    print('Downloaded and verified',name,target.stat().st_size,flush=True)
    return {'url':url,'archive':str(target),'bytes':target.stat().st_size,'sha256':sha(target),'crc':'PASS'}
def main():
    started=utc();DEST.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(BASE+'recognition.html',timeout=30) as response:page=response.read()
    (DEST/'recognition.html').write_bytes(page)
    with ThreadPoolExecutor(max_workers=4) as pool:sources=list(pool.map(fetch,FILES))
    atomic_json(ROOT/'logs_v2/support/tsrd_download_sources.json',{'started_at_utc':started,'sources':sources,'page':BASE+'recognition.html','page_sha256':sha(DEST/'recognition.html')})
    audit(started,sources)

def audit(started,sources):
    splits={};details={};bad=[]
    for split,archive,annotation,expected in [('train','tsrd-train.zip','TsignRecgTrain4170Annotation.txt',4170),('test','TSRD-Test.zip','TsignRecgTest1994Annotation.txt',1994)]:
        with zipfile.ZipFile(DEST/archive) as z:
            members=[m.filename for m in z.infolist() if not m.is_dir() and Path(m.filename).suffix.lower() in ('.png','.jpg','.jpeg','.bmp','.ppm')]
        mapping={Path(n).name:n for n in members}
        if len(mapping)!=len(members):raise RuntimeError('Nonunique image basenames')
        rows=[];ann_names=[];classes=Counter();sizes=[];pixel_hashes=defaultdict(list);dimension_mismatches=[];roi_mismatches=[]
        for fields in csv.reader((DEST/annotation).open(newline=''),delimiter=';'):
            if not fields:continue
            name=fields[0];width,height,x1,y1,x2,y2,label=map(int,fields[1:8]);ann_names.append(name)
            if name not in mapping:raise RuntimeError('Missing annotation image '+name)
            if int(name.split('_',1)[0])!=label:raise RuntimeError('Filename class mismatch '+name)
            path=DEST/'images'/split/mapping[name]
            try:
                with Image.open(path) as im:im.verify()
                with Image.open(path) as im:
                    im.load()
                    if im.size!=(width,height):dimension_mismatches.append({'sample':name,'annotation_size':[width,height],'actual_size':list(im.size)})
                    rgb=im.convert('RGB');pixel_sha=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
            except Exception as error:bad.append({'path':str(path),'error':repr(error)});continue
            if not(0<=x1<=x2<=width and 0<=y1<=y2<=height):roi_mismatches.append(name)
            sample_id=split+'/'+name;pixel_hashes[pixel_sha].append(sample_id)
            rows.append({'sample_id':sample_id,'path':str(path),'label':label,'group_id':'','sha256':sha(path)})
            classes[label]+=1;sizes.append((width,height))
        if bad:raise RuntimeError('Unreadable images '+str(bad))
        if len(rows)!=expected or len(set(ann_names))!=expected or set(ann_names)!=set(mapping):raise RuntimeError('Image/annotation count or coverage mismatch')
        if not set(classes).issubset(set(range(58))) or (split=='train' and set(classes)!=set(range(58))):raise RuntimeError('Invalid class range '+split)
        splits[split]=rows
        details[split]={'images':len(rows),'classes':len(classes),'absent_classes':sorted(set(range(58))-set(classes)),'class_counts':dict(sorted(classes.items())),'annotation':str(DEST/annotation),'annotation_sha256':sha(DEST/annotation),'image_dimensions_match_annotations':not dimension_mismatches,'dimension_mismatches':dimension_mismatches,'roi_bounds_valid':not roi_mismatches,'roi_mismatches':roi_mismatches,'all_images_readable':True,'class_labels_match_filename_prefix':True,'within_split_duplicate_file_hashes':sum(n>1 for n in Counter(r['sha256'] for r in rows).values()),'within_split_duplicate_pixel_hashes':sum(len(ids)>1 for ids in pixel_hashes.values()),'pixel_hashes':pixel_hashes}
    overlap=set(r['sha256'] for r in splits['train'])&set(r['sha256'] for r in splits['test'])
    pixel_overlap=set(details['train']['pixel_hashes'])&set(details['test']['pixel_hashes'])
    overlap_details=[{'sha256':h,'train':[r['sample_id'] for r in splits['train'] if r['sha256']==h],'test':[r['sample_id'] for r in splits['test'] if r['sha256']==h]} for h in sorted(overlap)]
    pixel_details=[{'pixel_sha256':h,'train':details['train']['pixel_hashes'][h],'test':details['test']['pixel_hashes'][h]} for h in sorted(pixel_overlap)]
    for d in details.values():del d['pixel_hashes']
    if overlap or pixel_overlap:
        atomic_json(ROOT/'logs_v2/support/tsrd_overlap_review.json',{'file_overlap':overlap_details,'pixel_overlap':pixel_details,'splits':details})
        # S19.0 requires the official split; no TSRD decontamination threshold is preregistered.
        # Preserve the official benchmark and disclose contamination; do not claim leakage-free generalization.
    out=ROOT/'data/manifests_v2';cols=['sample_id','path','label','group_id','sha256']
    for split,rows in splits.items():atomic_csv(out/f'tsrd_{split}.csv',cols,rows)
    meta={'status':'PASS','started_at_utc':started,'finished_at_utc':utc(),'dataset':'tsrd','num_classes':58,'official_page':BASE+'recognition.html','official_page_local':str(DEST/'recognition.html'),'official_page_sha256':sha(DEST/'recognition.html'),'sources':sources,'license_status':'Official page explicitly permits traffic-sign recognition/detection researchers to download without submitting application forms; no named standardized license or redistribution permission was found on the page.','split_policy':'Official train/test archives unchanged; no validation split; no hyperparameter tuning.','train_images':len(splits['train']),'test_images':len(splits['test']),'bad_images':0,'splits':details,'train_test_file_sha256_overlap':len(overlap),'train_test_pixel_sha256_overlap':len(pixel_overlap),'affected_train_samples':sum(len(x['train']) for x in overlap_details),'affected_test_samples':sum(len(x['test']) for x in overlap_details),'overlap_test_fraction':sum(len(x['test']) for x in overlap_details)/len(splits['test']),'overlap_limitation':'Official split is retained exactly as preregistered. Cross-split duplicates mean E17 is only a descriptive official-benchmark result, not evidence of leakage-free cross-dataset generalization.','split_policy_basis':'S19.0 requires an official train/test split, class count and source. No TSRD deduplication threshold or STOP rule was preregistered; the BelgiumTSC-specific deduplication rule does not automatically redefine TSRD.','raw_archive_crosscheck':'logs_v2/support/tsrd_raw_archive_overlap_verification.json','train_manifest_sha256':sha(out/'tsrd_train.csv'),'test_manifest_sha256':sha(out/'tsrd_test.csv')}
    atomic_json(ROOT/'results_v2/pilot/tsrd_meta.json',meta)
    record_step('S19.0',started,['python -B logs_v2/support/prepare_tsrd_official.py'],['data/manifests_v2/tsrd_train.csv','data/manifests_v2/tsrd_test.csv','results_v2/pilot/tsrd_meta.json',str(DEST/'recognition.html')],'PASS',meta)
    print(json.dumps({k:v for k,v in meta.items() if k not in ('sources','splits')},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
