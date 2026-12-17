#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
from pathlib import Path

DESCRIPTION=("Write readable descriptions of the binary files of a finished DIAL-Det job folder: for every checkpoint its metadata, "
             "tensor inventory with a hash per tensor, tensor statistics and every tensor value as text, for every training folder its history and "
             "SHA256SUMS, for evidence arrays a JSON copy, and a JSON copy of every other array file (.npz). The binary files are read and never changed.")
NUMBERS=("every value is the shortest decimal text that reads back to the stored value, checked for every tensor when the file is written; "
         "a value that is not finite is null; rows are the first dimension and the other dimensions follow in C order")
SKIP=".previous_"
LONGEST=8

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n")

def tensors(value,prefix=""):
    import torch
    if torch.is_tensor(value):
        yield prefix,value
    elif isinstance(value,dict):
        for key,item in value.items():
            yield from tensors(item,f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(value,(list,tuple)):
        for number,item in enumerate(value):
            yield from tensors(item,f"{prefix}.{number}")

def plain(value):
    import torch
    if torch.is_tensor(value):
        return None
    if isinstance(value,dict):
        kept={str(key):plain(item) for key,item in value.items()}
        return {key:item for key,item in kept.items() if item is not None}
    if isinstance(value,(list,tuple)):
        kept=[item for item in map(plain,value) if item is not None]
        if len(kept)>LONGEST:
            return {"list_of":len(kept),"sha256_of_json":hashlib.sha256(json.dumps(kept,sort_keys=True).encode()).hexdigest()}
        return kept
    if isinstance(value,float) and value!=value:
        return None
    return value

def describe(tensor):
    import torch
    values=tensor.detach().to(torch.float64).flatten() if tensor.numel() else None
    finite=values[torch.isfinite(values)] if values is not None else None
    number=lambda x:None if x is None else float(x)
    some=finite is not None and finite.numel()>0
    return {"elements":int(tensor.numel()),"minimum":number(finite.min() if some else None),"maximum":number(finite.max() if some else None),
            "mean":number(finite.mean() if some else None),"standard_deviation":number(finite.std(unbiased=False) if some else None),
            "l2_norm":number(torch.linalg.vector_norm(finite) if some else None),"zeros":int((values==0).sum()) if values is not None else 0,
            "not_finite":int(values.numel()-finite.numel()) if values is not None else 0}

def values_text(array):
    import numpy as np
    if array.dtype.kind not in "fiu":
        return json.dumps(array.tolist())
    flat=np.ascontiguousarray(array).reshape(-1)
    text=flat.astype(str)
    if array.dtype.kind=="f":
        finite=np.isfinite(flat)
        if not np.array_equal(text[finite].astype(array.dtype),flat[finite]):
            raise ValueError("a value does not read back from its text")
        text=np.where(finite,text,"null")
    elif not np.array_equal(text.astype(array.dtype),flat):
        raise ValueError("a value does not read back from its text")
    if array.ndim==0:
        return str(text[0])
    if array.ndim==1:
        return "["+",".join(text)+"]"
    return "[\n"+",\n".join("["+",".join(row)+"]" for row in text.reshape(array.shape[0],-1))+"\n]"

def write_values(path,relative,synthetic,found):
    with path.open("w") as stream:
        stream.write("{\n"+",\n".join(f"{json.dumps(key)}: {json.dumps(value)}" for key,value in (("schema","dialdet-tensor-values-v1"),("file",relative.as_posix()),
                     ("is_synthetic",synthetic),("numbers",NUMBERS)))+',\n"tensors": {\n')
        for number,(name,tensor) in enumerate(found):
            array=tensor.detach().cpu().numpy()
            stream.write(("" if number==0 else ",\n")+f'{json.dumps(name)}: {{"shape": {json.dumps(list(array.shape))}, "dtype": {json.dumps(str(array.dtype))}, "values": {values_text(array)}}}')
        stream.write("\n}\n}\n")

def export_checkpoint(path,target,relative,synthetic,values=True):
    import numpy as np
    import torch
    content=torch.load(path,map_location="cpu",weights_only=True)
    if not isinstance(content,dict):
        raise ValueError(f"{relative}: a checkpoint of this job is a dictionary")
    found=list(tensors(content))
    rows=[{"name":name,"shape":"x".join(map(str,tensor.shape)) or "scalar","dtype":str(tensor.dtype).replace("torch.",""),**describe(tensor),
           "sha256":hashlib.sha256(np.ascontiguousarray(tensor.detach().cpu().numpy()).tobytes()).hexdigest()} for name,tensor in found]
    model=[row for row in rows if row["name"].startswith("model_state.")]
    described=plain({key:value for key,value in content.items() if key not in ("history","model_state","optimizer_state")})
    metadata={"schema":"dialdet-checkpoint-description-v1","file":relative.as_posix(),"bytes":path.stat().st_size,"sha256":digest(path),
              "is_synthetic":synthetic,"keys":sorted(map(str,content)),"model_parameters":sum(row["elements"] for row in model),
              "model_tensors":len(model),"all_tensors":len(rows),"epochs_in_history":len(content.get("history") or []),
              "lists":f"a list of more than {LONGEST} entries is given as its length and the SHA-256 of its JSON text","content":described}
    write_json(target/"checkpoint_metadata.json",metadata)
    write_json(target/"tensor_inventory.json",{"schema":"dialdet-tensor-inventory-v1","file":relative.as_posix(),"is_synthetic":synthetic,
                                              "sha256":"of the tensor's values as stored: C order, the byte order of the machine that wrote this file, here "+__import__("sys").byteorder+"-endian",
                                              "values":"tensor_values.json" if values else None,
                                              "tensors":[{key:row[key] for key in ("name","shape","dtype","elements","sha256")} for row in rows]})
    if values:
        write_values(target/"tensor_values.json",relative,synthetic,found)
    with (target/"tensor_statistics.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]) if rows else ["name"])
        writer.writeheader()
        writer.writerows(rows)
    return {"file":relative.as_posix(),"bytes":metadata["bytes"],"sha256":metadata["sha256"],"model_parameters":metadata["model_parameters"],
            "all_tensors":len(rows),"readable":target.name}

def export_training(folder,target,job,synthetic,values=True):
    entries=[]
    names=sorted(path.name for path in folder.iterdir() if path.is_file())
    for name in names:
        if name.endswith(".pt"):
            try:
                entries.append(export_checkpoint(folder/name,target/name[:-3],(folder/name).relative_to(job),synthetic,values))
            except (ValueError,RuntimeError,KeyError,EOFError) as error:
                entries.append({"file":(folder/name).relative_to(job).as_posix(),"bytes":(folder/name).stat().st_size,"sha256":digest(folder/name),"not_described":str(error)})
    history=folder/"history.json"
    if history.is_file():
        write_json(target/"training_history.json",{"schema":"dialdet-training-history-v1","source":history.relative_to(job).as_posix(),
                                                   "is_synthetic":synthetic,"epochs":json.loads(history.read_text())})
    (target/"SHA256SUMS").write_text("".join(f"{digest(folder/name)}  {name}\n" for name in names))
    return entries

def export_evidence(path,target,synthetic):
    import numpy as np
    with np.load(path,allow_pickle=False) as arrays:
        write_json(target,{"schema":"dialdet-evidence-copy-v1","is_synthetic":synthetic,"file":path.name,"sha256":digest(path),
                           "arrays":{name:{"shape":list(arrays[name].shape),"dtype":str(arrays[name].dtype),"values":arrays[name].tolist()} for name in arrays.files}})

def is_synthetic(job):
    for name in ("tables/tables.json","SYNTHETIC_ONLY.json"):
        try:
            value=json.loads((job/name).read_text())
        except (OSError,ValueError):
            continue
        if isinstance(value,dict) and (value.get("is_synthetic") is True or value.get("synthetic_only") is True):
            return True
    return False

def run_is_synthetic(folder):
    for name in ("PIPELINE.json","RUN_MANIFEST.json"):
        try:
            value=json.loads((folder.parent/name).read_text())
        except (OSError,ValueError):
            continue
        if isinstance(value,dict) and value.get("is_synthetic") is True:
            return True
    return False

def export_folder(task):
    folder,output,job,synthetic,values=task
    synthetic=synthetic or run_is_synthetic(folder)
    return export_training(folder,output/folder.relative_to(job),job,synthetic,values)

def main(arguments=None):
    p=argparse.ArgumentParser(description=DESCRIPTION)
    p.add_argument("job",type=Path,help="job folder, the one that holds runs/")
    p.add_argument("--output",required=True,type=Path,help="new folder for the readable files; it mirrors the paths of the job folder")
    p.add_argument("--evidence",type=int,default=0,help="also copy the first N evidence arrays of every evidence folder to JSON")
    p.add_argument("--no-values",action="store_true",help="leave out tensor_values.json, the text of every tensor value (about three times the size of the checkpoints)")
    p.add_argument("--jobs",type=int,default=1,help="training folders described at the same time")
    p.add_argument("--only",action="append",default=[],help="limit to paths below this folder of the job, for example runs/crowdhuman_r50_fpn_focal/seed1; may be given several times")
    args=p.parse_args(arguments)
    job,output=args.job.resolve(),args.output.resolve()
    if not (job/"runs").is_dir():
        p.error("the job folder must hold runs/")
    if output.exists():
        p.error("--output must be a new folder")
    wanted=lambda relative:not args.only or any(relative.as_posix()==name.strip("/") or relative.as_posix().startswith(name.strip("/")+"/") for name in args.only)
    checkpoints,evidence=[],0
    folders=sorted({path.parent for path in job.rglob("*.pt") if SKIP not in str(path) and wanted(path.parent.relative_to(job))})
    synthetic=is_synthetic(job) or any(run_is_synthetic(folder) for folder in folders)
    if folders:
        from importlib.util import find_spec
        if find_spec("torch") is None:
            p.error("Install PyTorch for checkpoint inspection or use --only to select an array folder")
    tasks=[(folder,output,job,synthetic,not args.no_values) for folder in folders]
    if args.jobs>1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for entries in pool.map(export_folder,tasks):
                checkpoints+=entries
    else:
        for task in tasks:
            checkpoints+=export_folder(task)
    if args.evidence>0:
        for folder in sorted(path for path in job.rglob("evidence") if path.is_dir() and SKIP not in str(path) and wanted(path.relative_to(job))):
            for path in sorted(folder.glob("*.npz"))[:args.evidence]:
                export_evidence(path,output/folder.relative_to(job)/(path.stem+".json"),synthetic)
                evidence+=1
    others=0
    for path in sorted(path for path in job.rglob("*.npz") if path.parent.name!="evidence" and SKIP not in str(path) and wanted(path.parent.relative_to(job))):
        export_evidence(path,output/path.parent.relative_to(job)/(path.stem+".json"),synthetic)
        others+=1
    write_json(output/"CHECKPOINTS.json",{"schema":"dialdet-checkpoint-index-v1","job_folder":str(job),"is_synthetic":synthetic,"training_folders":len(folders),
                                         "checkpoints":len(checkpoints),"bytes":sum(entry["bytes"] for entry in checkpoints),"evidence_copies":evidence,"other_array_copies":others,"numbers":None if args.no_values else NUMBERS,
                                         "per_checkpoint":["checkpoint_metadata.json","tensor_inventory.json","tensor_statistics.csv"]+([] if args.no_values else ["tensor_values.json"]),
                                         "not_described":sum("not_described" in entry for entry in checkpoints),
                                         "per_training_folder":["training_history.json","SHA256SUMS"],"files":checkpoints})
    print(f"{len(checkpoints)} checkpoints of {len(folders)} training folders described in {output}"+(f"; {evidence} evidence arrays copied" if evidence else "")+(f"; {others} other array files copied" if others else ""))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
