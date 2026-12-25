
import pandas as pd, numpy as np, json, os, sys, glob, zipfile
D=sys.argv[1]
z=zipfile.ZipFile(f'{D}/GSS_stata.zip'); print(z.namelist())
dta=[n for n in z.namelist() if n.lower().endswith('.dta')][0]
z.extract(dta,D); path=os.path.join(D,dta)
rdr=pd.io.stata.StataReader(path)
vlab=rdr.variable_labels(); vals=rdr.value_labels()
lblname={}
try:
    lblname=rdr._lbllist and dict(zip(rdr._varlist, rdr._lbllist))
except Exception as e: print('lbl err',e)
df=pd.read_stata(path,convert_categoricals=False,convert_missing=False)
df.columns=[c.lower() for c in df.columns]
print(df.shape)
wcol='wtssps' if 'wtssps' in df.columns else 'wtssall'
print('weight',wcol, df[wcol].notna().groupby(df.year).mean().tail(12).to_dict())
df.to_pickle(f'{D}/gss_cum.pkl')
years=sorted(df.year.unique())
need=[2016,2018,2021,2022,2024]
cand=[]
for v in df.columns:
    s=df[v]
    if s.dtype.kind not in 'fi': continue
    nn=s.notna().groupby(df.year).sum()
    asked=[int(y) for y,n in nn.items() if n>=300]
    if not all(y in asked for y in need): continue
    if len(asked)<8: continue
    nun=s.dropna().nunique()
    if nun<2 or nun>11: continue
    ln=lblname.get(v, lblname.get(v.upper(), None)) if lblname else None
    vl=vals.get(ln,{}) if ln else {}
    cand.append(dict(var=v,label=vlab.get(v,vlab.get(v.upper(),'')),years=asked,nvals=int(nun),valuelabels={str(int(k)):str(x) for k,x in vl.items() if isinstance(k,(int,float,np.integer)) and k>=0} ))
print('candidates',len(cand))
json.dump(cand,open(f'{D}/candidates.json','w'),indent=0)
# party groups
pid=df['partyid']
grp=pd.Series('other',index=df.index)
grp[pid.isin([0,1])]='dem'; grp[pid.isin([2,3,4])]='ind'; grp[pid.isin([5,6])]='rep'
rows=[]
w=df[wcol].fillna(df.get('wtssall',1)).fillna(1.0)
for cd in cand:
    v=cd['var']; s=df[v]
    ok=s.notna()&(s>=0)
    sub=pd.DataFrame({'year':df.year[ok],'g':grp[ok],'x':s[ok].astype(int),'w':w[ok]})
    for gname,gdf in [('all',sub)]+[(g,sub[sub.g==g]) for g in ['dem','ind','rep']]:
        t=gdf.groupby(['year','x']).w.sum().unstack(fill_value=0)
        n=gdf.groupby('year').size()
        p=t.div(t.sum(1),axis=0)
        for y in p.index:
            for x in p.columns:
                rows.append((v,int(y),gname,int(x),float(p.loc[y,x]),int(n.loc[y])))
out=pd.DataFrame(rows,columns=['var','year','group','code','prop','n'])
out.to_csv(f'{D}/gss_props.csv.gz',index=False)
print(out.shape)
