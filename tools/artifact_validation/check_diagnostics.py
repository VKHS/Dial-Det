"""Structural checks for synthetic diagnostic rows."""
import json
import math
from pathlib import Path

STATUSES=('rounded_optimum','certified','uncertified','fallback')
BUDGETS=(10,25,50,100,200)
RESULTS=('optimum','returned_optimal','true_gap_ratio')
FLAGS=('exact_requested','optimum_solved','offline_milp_attempted','offline_milp_solved')
def exact_issues(c):
    found=[]
    def need(ok,msg):
        if not ok:found.append(msg)
    results=[key in c for key in RESULTS]; fallback=c.get('status')=='fallback'; equal=not fallback and c.get('lower')==c.get('upper')
    if 'exact_requested' in c:
        solved=c.get('optimum_solved') is True; asked=c.get('exact_requested') is True; tried=c.get('offline_milp_attempted') is True
        need(all(isinstance(c.get(key),bool) for key in FLAGS),'exact-status flags incomplete')
        need(all(results) if solved else not any(results),'exact-solution fields do not follow optimum_solved')
        need(('optimum_source' in c)==solved,'optimum_source does not follow optimum_solved')
        need(asked or not (solved or tried),'exact result without an exact request')
        need(tried or c.get('offline_milp_solved') is not True,'offline solve without an attempt')
        need(tried==(asked and not fallback and not equal),'offline attempt does not follow the request and the bounds')
        if solved:
            need(c.get('optimum_source')==('equal_certificate_bounds' if equal else 'milp'),'optimum_source does not fit the bounds')
            need(equal or c.get('offline_milp_solved') is True,'optimum without a solved offline problem')
            if 'offline_incumbent' in c and 'optimum' in c:need(c['optimum']>=c['offline_incumbent'],'optimum below the offline incumbent')
            if 'optimum' in c and 'upper' in c:need(c['optimum']<=c['upper'],'optimum above the certified upper bound')
            if 'optimum_proof' in c or 'optimum_tolerance_grid_units' in c:
                proof,tolerance=c.get('optimum_proof'),c.get('optimum_tolerance_grid_units')
                need(proof in ('integer_bounds','milp_tolerance'),'unknown optimum_proof')
                need(isinstance(tolerance,int) and not isinstance(tolerance,bool) and (tolerance==0)==(proof=='integer_bounds'),'optimum tolerance does not fit optimum_proof')
                if 'optimum' in c and 'upper' in c:need((proof=='integer_bounds')==(c['optimum']==c['upper']),'optimum_proof does not fit the certified upper bound')
        else:
            need('optimum_proof' not in c and 'optimum_tolerance_grid_units' not in c,'optimum_proof without an established optimum')
        if 'offline_incumbent' in c and 'upper' in c:need(c['offline_incumbent']<=c['upper'],'offline incumbent above the certified upper bound')
        need(solved or not (asked and equal),'equal bounds not recorded as the optimum')
    else:
        fields=results+['optimum_solved' in c]
        need(all(fields) or not any(fields),'incomplete exact-solution fields')
    if all(results):
        need(c['true_gap_ratio']>=0 and c['returned_optimal']==(c['true_gap_ratio']==0),'exact-solution fields disagree')
        if equal:need(c['returned_optimal'] is True and c.get('optimum_solved') is True and c['optimum']==c['lower'],'equal bounds not marked optimal')
    return found
def read(path, mode="full"):
    out=[]; seen=set(); issues=[]
    with Path(path).open() as stream:lines=list(stream)
    for i,line in enumerate(lines,1):
        if not line.strip():continue
        try:
            r=json.loads(line,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            id=str(r['image_id']); k=int(r['K']); w=r['workload']; d=r['identity']; c=r['certificate']; m=r['miss_bound']; x=r['exchanges']
            def check(ok,msg):
                if not ok:issues.append(f'{i} {id}: {msg}')
            check(id not in seen,'duplicate image ID in file');seen.add(id)
            marked=id.startswith(('SCHEMA_EXAMPLE','SYNTHETIC')) or r.get('synthetic') is True or r.get('not_experimental_evidence') is True
            check(marked, 'expected a synthetic diagnostic row')
            check(k==100,'expected focal diagnostic K=100')
            check(r['status'] in STATUSES and r['status']==c['status'],'status mismatch')
            n=w['N']; sizes=w['component_sizes']; check(0<=n<=500,'candidate count outside 0..500')
            check(sum(sizes)==n and len(sizes)==w['components'] and max(sizes,default=0)==w['largest'] and all(s>0 for s in sizes),'component partition mismatch')
            check(w['split']==any(s>256 for s in sizes),'split flag mismatch')
            check(0<=w['overlap_edges']+w['rescue_edges']<=n*(n-1)//2 and 0<=w['retained_edges']<=w['overlap_edges']+w['rescue_edges'],'edge count mismatch')
            for lo,hi in [('same_joined','same_pairs'),('objects_fragmented','objects_multi'),('bridging','selected'),('merges','distinct_support'),('splits','same_support')]:check(0<=d[lo]<=d[hi],f'identity {lo}/{hi} invalid')
            check(d['same_support']==d['same_joined'],'same_support differs from same_joined')
            check(len(d['object_recall'])==d['objects_multi'] and all(0<=z<=1 for z in d['object_recall']),'object recall invalid')
            check(len(d['log_mass_errors'])<=n and all(math.isfinite(z) and z>=0 for z in d['log_mass_errors']),'log mass errors invalid')
            check(0<=x['robust']<=x['exchanges'],'exchange count invalid')
            check(0<=m['C']<=m['Q']<=k and m['Q']-m['C']<=m['bound']<=m['Q'],'matching bound invalid')
            check(m['nonvacuous']==(m['bound']<m['Q']),'nonvacuous flag mismatch')
            if c['status']!='fallback':
                check(c['lower']<=c['upper'] and c['gate_ratio']>=0,'invalid certificate bounds')
                if c['status']=='rounded_optimum':check(c['lower']==c['upper'],'rounded optimum not equal')
                if c['status']=='certified':check(c['gate_ratio']<=.015+1e-12,'gate exceeded')
                if c['status']=='uncertified':check(c['gate_ratio']>.015,'uncertified below gate')
            for message in exact_issues(c):check(False,message)
            if 'oracle_exact_solved' in r:check(isinstance(r['oracle_exact_solved'],bool) and r['oracle_exact_solved']==('both_exact' in r.get('oracle',{})),'oracle exact flag does not follow the oracle outcomes')
            required_budgets = BUDGETS if mode in ('full','budgets') else ()
            for bk in sorted(set(required_budgets) | {int(v) for v in r['budgets']}):
                b=r['budgets'].get(str(bk))
                if b is None:check(False,f'missing budget {bk}');continue
                check(b['Q']==min(bk,b['H']) and 0<=b['C']<=min(b['selected'],b['Q']) and 0<=b['C_local']<=b['Q'] and 0<=b['selected']<=min(bk,n) and b['H']<=n,f'budget {bk} invalid counts')
                check(b['full']==(b['selected']==bk) and b['binding']==(b['H']>bk),f'budget {bk} flag mismatch')
                check(0<=b['refilled']<=b['freed'] and b['admissions']>=0 and b['replacements']>=0 and b['admissions']*b['replacements']==0,f'budget {bk} recovery invalid')
                if bk==k:check((b['Q'],b['C'],b['selected'])==(m['Q'],m['C'],d['selected']),'primary budget mismatch')
            for family in ('oracle','corruption'):
                for name,o in r.get(family,{}).items():check(0<=o['C']<=o['Q']==m['Q'],f'{family} {name} invalid')
            if 'oracle' in r and 'learned' in r['oracle']:check(r['oracle']['learned']=={'Q':m['Q'],'C':m['C']},'learned oracle differs from deployed matching')
            for key in ('fragmentation@0','bridging@0'):
                if key in r.get('corruption',{}):check(r['corruption'][key]=={'Q':m['Q'],'C':m['C']},'zero corruption differs from deployed matching')
            for stage,val in (r.get('stage_seconds') or {}).items():check(val is None or math.isfinite(val) and val>=0,f'invalid timing {stage}')
            out.append(r)
        except (KeyError,ValueError,TypeError,AttributeError,OverflowError) as e:issues.append(f'{i}: invalid row: {e}')
    return out,issues
