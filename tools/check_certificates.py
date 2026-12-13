#!/usr/bin/env python3
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

DESCRIPTION=("Replay every certificate file of a job folder with the independent checker of this repository, "
             "the risk collection included, whose files hold the certificate beside the status. A record of an image that fell back holds no certificate "
             "and is counted apart. The checker needs no encoder and no LP solver. Exit code 1 when a certificate is rejected or cannot be read.")

def check(task):
    repo,paths=task
    sys.dont_write_bytecode=True
    if repo not in sys.path:
        sys.path.insert(0,repo)
    from dialdet.certificate import check_certificate
    results=[]
    for path in paths:
        try:
            record=json.loads(Path(path).read_text())
            if "schema" not in record and "certificate" in record:
                if record["certificate"] is None:
                    results.append((path,record.get("status"),None,str(record.get("fallback_reason"))))
                    continue
                record=record["certificate"]
            checked=check_certificate(record)
            results.append((path,record.get("status"),bool(checked["valid"]),"; ".join(checked["errors"])))
        except (OSError,ValueError,KeyError,TypeError,ArithmeticError) as error:
            results.append((path,None,False,f"{type(error).__name__}: {error}"))
    return results

def main(arguments=None):
    p=argparse.ArgumentParser(description=DESCRIPTION)
    p.add_argument("job",type=Path,help="job folder, the one that holds runs/")
    p.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[1],help="repository whose checker is run; default: the one that holds this tool")
    p.add_argument("--report",type=Path,help="write the counts and every rejected file to this JSON file")
    p.add_argument("--jobs",type=int,default=1)
    args=p.parse_args(arguments)
    job,repo=args.job.resolve(),str(args.repo.resolve())
    paths=sorted(str(path) for folder in job.rglob("certificates") if folder.is_dir() and ".previous_" not in str(folder) for path in folder.glob("*.json"))
    if not paths:
        p.error("no certificates/ folder with JSON files below the job folder")
    size=max(1,min(500,len(paths)//max(1,args.jobs*4)))
    tasks=[(repo,paths[start:start+size]) for start in range(0,len(paths),size)]
    if args.jobs>1:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results=[row for rows in pool.map(check,tasks) for row in rows]
    else:
        results=[row for task in tasks for row in check(task)]
    groups={}
    for path,status,valid,_ in results:
        parts=Path(path).relative_to(job).parts
        name="/".join(parts[:2]) if parts[0]=="runs" else parts[0]
        group=groups.setdefault(name,{"files":0,"valid":0,"fallback_without_certificate":0})
        group["files"]+=1
        group["valid"]+=valid is True
        group["fallback_without_certificate"]+=valid is None
    rejected=[{"file":Path(path).relative_to(job).as_posix(),"errors":errors} for path,_,valid,errors in results if valid is False]
    report={"schema":"dialdet-certificate-check-v1","job_folder":str(job),"checker":"dialdet.certificate.check_certificate","files":len(results),
            "certificates":sum(valid is not None for _,_,valid,_ in results),"valid":sum(valid is True for _,_,valid,_ in results),
            "fallback_without_certificate":sum(valid is None for _,_,valid,_ in results),"rejected":len(rejected),"status":dict(sorted(Counter(str(status) for _,status,_,_ in results).items())),
            "groups":dict(sorted(groups.items())),"rejected_files":rejected}
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(f"{report['valid']} of {report['certificates']} certificates pass the independent checker"+(f"; {len(rejected)} rejected" if rejected else "")
          +(f"; {report['fallback_without_certificate']} records of images that fell back hold none" if report["fallback_without_certificate"] else ""))
    for entry in rejected[:20]:
        print(f"  {entry['file']}: {entry['errors']}")
    return 1 if rejected else 0

if __name__=="__main__":
    raise SystemExit(main())
