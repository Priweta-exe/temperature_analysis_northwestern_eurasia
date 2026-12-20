"""Protocol §7: tails of annual anomalies and matched within-year correlations."""
import numpy as np
import pandas as pd
from coast import read, save, weights, counts

MONTHS = np.arange(1,13)
REF = [0,*range(4,12)]
METRICS = ['Cold','Warm','R11','R9']
METHODS = ['Centered','Detrended']


def metrics(z,x,f,detrend):
    n = f.sum(1)
    t = x-(f@x/n)[:,None]
    a = z[None,:,:] - (f@z/n[:,None])[:,None,:]
    if detrend:
        beta = (f*t)@z/np.sum(f*t*t,axis=1)[:,None]
        a -= beta[:,None,:]*t[:,:,None]
    annual = a.mean(2)
    order = np.argsort(annual,axis=1)
    cum = np.take_along_axis(f,order,axis=1).cumsum(1)
    # Inclusive linear quantile tails: ranks floor(.1*(n-1)) from both ends.
    rank = (n-1)//10
    def extreme(k,op):
        pos = (cum>k[:,None]).argmax(1)
        edge = annual[np.arange(len(n)),order[np.arange(len(n)),pos]]
        w = f*op(annual,edge[:,None])
        return np.einsum('ij,ijk->ik',w,a)/w.sum(1)[:,None]/12
    cold = extreme(rank,np.less_equal)
    warm = extreme(n-1-rank,np.greater_equal)
    def corr(u,v):
        def cross(p,q):
            return np.einsum('ij,ijk,ijk->ik',f,p,q)
        return cross(u,v)/np.sqrt(cross(u,u)*cross(v,v))
    r11 = corr(a,annual[:,:,None]*12-a)
    r9 = corr(a[:,:,1:4],a[:,:,REF].mean(2,keepdims=True))
    return dict(Cold=cold,Warm=warm,R11=r11,R9=r9)


def run():
    data = read("anomalies")
    sites = read("station_results")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([19402025,8])))
    draws = np.vstack([np.ones(86),counts(5,rng)]).astype(int)
    station,years,results,contrasts = [],[],[],[]
    for key,g in sites.groupby("Dataset",sort=False):
        w = weights(pd.factorize(g.Cell)[0])
        series = dict(tuple(data[data.Dataset==key].groupby("STAID")))
        reps = len(draws) if key=='NB' else 1
        total = {method:{name:np.zeros((reps,3 if name=='R9' else 12)) for name in METRICS}
                 for method in METHODS}
        for j,s in enumerate(g.itertuples()):
            df = series[s.STAID].sort_values(["Year","Month"])
            z = df.TG_C.values.reshape(-1,12)
            dates = df.Year.values[::12]
            assert len(dates)==s.Full_years
            x = dates-1980
            meta = dict(Dataset=key,STAID=s.STAID)
            tail = pd.DataFrame(dict(**meta,Year=dates))
            for method,col in zip(METHODS,['Centered_C','Anomaly_C']):
                a = df[col].values.reshape(-1,12)
                annual = a.mean(1)
                q = np.quantile(annual,[.1,.9])
                cold,warm = annual<=q[0],annual>=q[1]
                tail[method] = annual
                tail[method+'_group'] = np.select([cold,warm],['Cold','Warm'],default='Middle')
                calc = metrics(z,x,draws[:reps,dates-1940],method=='Detrended')
                for name,values in calc.items():
                    total[method][name] += w[j]*values
                ref = a[:,REF].mean(1)
                np.testing.assert_allclose(calc['R9'][0],np.corrcoef(np.c_[a[:,1:4],ref].T)[:3,3],atol=1e-8)
                for name,mask in [('Cold',cold),('Warm',warm)]:
                    np.testing.assert_allclose(calc[name][0],a[mask].mean(0)/12,atol=1e-8)
                for m in range(12):
                    station.append(dict(**meta,Method=method,Month=m+1,Years=len(dates),
                        Cold_n=cold.sum(),Warm_n=warm.sum(),SD=a[:,m].std(ddof=1),
                        **{name:v[0,m] for name,v in calc.items() if name!='R9'},
                        R9=calc['R9'][0,m-1] if 1<=m<=3 else np.nan))
                    tail[f'{method}_{m+1}'] = a[:,m]/12
            years.append(tail)
            if j%80==0:
                print(key,j,flush=True)
        def report(dest,description,values):
            valid = np.isfinite(values[1:])
            lo,hi = np.quantile(values[1:][valid],[.025,.975]) if valid.any() else (np.nan,np.nan)
            dest.append(dict(Dataset=key,**description,Estimate=values[0],Low=lo,High=hi,
                             Repeats=reps-1,Failed=(~valid).sum()))
        for method,d in total.items():
            for name,values in d.items():
                for m,v in enumerate(values.T,start=2 if name=='R9' else 1):
                    report(results,dict(Method=method,Metric=name,Month=m),v)
                if name in ['Warm','Cold']:
                    report(results,dict(Method=method,Metric=name,Month=0),values.sum(1))
                for i,k in [(2,3),(2,4),(3,4)]+([] if name=='R9' else [(1,2),(1,12),(2,12)]):
                    off = 2 if name=='R9' else 1
                    report(contrasts,dict(Method=method,Metric=name,Comparison=f'{i} vs {k}'),
                           values[:,i-off]-values[:,k-off])
        for name in METRICS:
            for m,v in enumerate((total['Detrended'][name]-total['Centered'][name]).T,
                                 start=2 if name=='R9' else 1):
                report(contrasts,dict(Method='Change',Metric=name,Comparison=f'Month {m}'),v)
    save('annual_station',station)
    save('annual_years',pd.concat(years))
    save('annual_summary',results)
    save('annual_contrasts',contrasts)


if __name__=='__main__':
    run()
