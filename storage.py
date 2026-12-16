from pathlib import Path
import csv
import hashlib
import json
import os
import platform
import shutil
import numpy as np


def _json_default(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, Path): return str(value)
    raise TypeError(f'Unsupported JSON type: {type(value)}')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with tmp.open('w',encoding='utf-8',newline='\n') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False,default=_json_default)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(tmp,path)


def write_csv(path, rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with tmp.open('w',encoding='utf-8-sig',newline='') as stream:
        if fields:
            writer=csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader(); writer.writerows(rows)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(tmp,path)


def freeze(output, cfg, sources, runtime=None):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    hashes={name:digest(path) for name,path in sources.items()}
    runtime=runtime or {'python':platform.python_version(),'numpy':np.__version__}
    payload={'config':cfg,'source_sha256':hashes,'runtime':runtime}
    fingerprint=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    manifest=output/'manifest.json'
    if manifest.exists():
        old=read_json(manifest)
        if old['fingerprint']!=fingerprint:
            raise RuntimeError('Config, source or runtime changed. Use a NEW output directory.')
        for name,expected in hashes.items():
            if digest(output/'source_snapshot'/name)!=expected:
                raise RuntimeError('Frozen source snapshot is damaged: '+name)
    else:
        snapshot=output/'source_snapshot'; snapshot.mkdir(exist_ok=True)
        for name,path in sources.items():
            (snapshot/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,snapshot/name)
        save_json(output/'config_snapshot.json',cfg)
        save_json(manifest,{**payload,'fingerprint':fingerprint})
    return fingerprint


def verify_complete(path, fingerprint):
    path=Path(path); record=read_json(path)
    if record['fingerprint']!=fingerprint: raise RuntimeError('Incompatible completed job.')
    for name,expected in record['sha256'].items():
        if digest(path.parent/name)!=expected: raise RuntimeError('Integrity failure: '+str(path.parent/name))
    return record
