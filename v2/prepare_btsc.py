"""Download the two preregistered official BelgiumTSC archives and audit G7."""
import concurrent.futures
import csv
import hashlib
import os
from pathlib import Path
import stat
import time
import urllib.request
import zipfile
from PIL import Image
from .common import ROOT,atomic_json,atomic_csv,record_step,sha,utc

DEST=Path('/root/rivermind-data/btsc')
BASE='https://btsd.ethz.ch/shareddata/BelgiumTSC/'

def fetch(split,deadline):
    name='BelgiumTSC_'+split+'.zip';target=DEST/name
    if not target.exists():
        temp=target.with_suffix('.zip.partial')
        request=urllib.request.Request(BASE+name,headers={'User-Agent':'Mozilla/5.0'})
        with urllib.request.urlopen(request,timeout=60) as response,temp.open('wb') as stream:
            if response.status!=200:raise RuntimeError('Expected full HTTP 200 response, got '+str(response.status))
            expected=response.headers.get('Content-Length');count=0
            while True:
                if time.monotonic()>deadline:raise TimeoutError('G7 30 minute download budget exceeded.')
                block=response.read(1024*1024)
                if not block:break
                stream.write(block);count+=len(block)
            stream.flush();os.fsync(stream.fileno())
        if expected and count!=int(expected):raise RuntimeError('Archive size mismatch.')
        with zipfile.ZipFile(temp) as archive:
            if archive.testzip() is not None:raise RuntimeError('ZIP CRC failed.')
        os.replace(temp,target)
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:raise RuntimeError('ZIP CRC failed.')
        for member in archive.infolist():
            out=(DEST/member.filename).resolve()
            if not out.is_relative_to(DEST.resolve()) or stat.S_ISLNK(member.external_attr>>16):raise RuntimeError('Unsafe archive entry.')
        for member in archive.infolist():
            out=DEST/member.filename
            if out.exists():
                if out.is_file() and out.stat().st_size!=member.file_size:raise RuntimeError('Existing extracted file differs.')
                continue
            archive.extract(member,DEST)
    print('Downloaded and CRC verified',split,target.stat().st_size,flush=True)
    return {'url':BASE+name,'archive':str(target),'bytes':target.stat().st_size,'sha256':sha(target),'crc':'PASS'}

def main():
    started=utc();deadline=time.monotonic()+1800;DEST.mkdir(parents=True,exist_ok=True)
    evidence={};splits={};bad=[];counts={}
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures={s:pool.submit(fetch,s,deadline) for s in ('Training','Testing')}
            for split,future in futures.items():evidence[split]=future.result()
        for split in ('Training','Testing'):
            folder=DEST/split
            classes=sorted(p for p in folder.iterdir() if p.is_dir() and p.name.isdigit())
            counts[split]=len(classes)
            if len(classes)!=62 or {int(p.name) for p in classes}!=set(range(62)):raise RuntimeError('G7 class count/range mismatch: '+split)
            rows=[]
            for cls in classes:
                for image in sorted(cls.glob('*.ppm')):
                    try:
                        with Image.open(image) as im:im.verify()
                        with Image.open(image) as im:im.load()
                    except Exception as error:bad.append({'path':str(image),'error':repr(error)});continue
                    rows.append({'sample_id':split+'/'+cls.name+'/'+image.name,'path':str(image),'label':int(cls.name),'group_id':'','sha256':sha(image)})
            if not rows:raise RuntimeError('No PPM images in '+split)
            splits[split]=rows
        if bad:raise RuntimeError('Unreadable images: '+str(len(bad)))
        test_hashes={r['sha256'] for r in splits['Testing']};overlap={r['sha256'] for r in splits['Training']}&test_hashes
        removed=[r for r in splits['Training'] if r['sha256'] in overlap]
        train=[r for r in splits['Training'] if r['sha256'] not in overlap]
        cols=['sample_id','path','label','group_id','sha256'];out=ROOT/'data/manifests_v2'
        atomic_csv(out/'btsc_train.csv',cols,train);atomic_csv(out/'btsc_test.csv',cols,splits['Testing'])
        meta={'started_at_utc':started,'finished_at_utc':utc(),'sources':evidence,'train_classes':counts['Training'],'test_classes':counts['Testing'],
              'bad_images':len(bad),'train_images_original':len(splits['Training']),'train_images':len(train),'test_images':len(splits['Testing']),
              'train_test_overlap_before':len(overlap),'removed_train_sample_ids':[r['sample_id'] for r in removed],
              'train_test_overlap_after':0,'train_manifest_sha256':sha(out/'btsc_train.csv'),'test_manifest_sha256':sha(out/'btsc_test.csv')}
        atomic_json(out/'btsc_meta.json',meta)
        from .remaining_gates import g7
        code=g7()
        record_step('S14.1',started,['python -B -m v2.prepare_btsc'],['data/manifests_v2/btsc_meta.json','logs_v2/gates/G7.md'],'PASS' if code==0 else 'BLOCKED',meta)
        print(meta,flush=True);return code
    except Exception as error:
        details={'error':repr(error),'sources':evidence,'bad_images':bad,'classes':counts}
        record_step('S14.1',started,['python -B -m v2.prepare_btsc'],[str(DEST)],'BLOCKED',details)
        raise
if __name__=='__main__':raise SystemExit(main())
