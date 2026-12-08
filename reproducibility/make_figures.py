"""Rebuild the figures only from archived A2 numeric records; no solver, fitting or training calls."""
from pathlib import Path
import json,re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter,LogLocator
ROOT=Path(__file__).resolve().parent
BASE=(ROOT/'data_for_figures') if (ROOT/'data_for_figures').exists() else (ROOT.parent/'source/A2_memory_complexity/results').resolve()
OUT=ROOT/'figures'; OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.0,'axes.labelsize':9.0,'axes.titlesize':10.0,'legend.fontsize':8.0,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})
navy='#21334a'; blue='#276e91'; teal='#2d9280'; copper='#b86b3a'; gray='#8b969f'; red='#a24848'
def save(name):
    plt.savefig(OUT/(name+'.pdf'),dpi=250,pad_inches=.08)
    plt.savefig(OUT/(name+'.svg'),dpi=250,pad_inches=.08)
    plt.close()

def param(name):
    d=dict(re.findall(r'(epsilon|Delta|lambda|gamma|beta)-([0-9.]+?)(?=_|$)',name))
    return {k:float(v) for k,v in d.items()}

hk=pd.read_csv(BASE/'hankel.csv'); hk50=hk[hk.n==50]; era=pd.read_csv(BASE/'era.csv'); lr=pd.read_csv(BASE/'learned.csv'); per=pd.DataFrame(json.load(open(BASE/'persystem.json'))); pm=pd.DataFrame(json.load(open(BASE/'pseudomode.json'))); ob=pd.read_csv(BASE/'obstruction.csv')
# 1) singular spectrum representative two sets; thresholds physically meaningful
sv=np.load(BASE/'hankel_sv.npz')
sets=hk50[['set','gam','lam','beta']].drop_duplicates()
sels=[('slow, cold',sets.sort_values(['gam','beta'],ascending=[True,False]).iloc[0]['set']),('fast, hot',sets.sort_values(['gam','beta'],ascending=[False,True]).iloc[0]['set'])]
fig,ax=plt.subplots(figsize=(6.6,3.4));
for (lab,s),col in zip(sels,[blue,copper]):
 vals=sv[f'{s}|50']; ax.plot(range(1,41),vals[:40],'-o',ms=2.1,lw=1.3,label=lab+' ('+r'$\gamma$'+f'={param(s)["gamma"]:g}'+')',c=col)
for dl,sty in [(0.003,'--'),(0.01,':')]:ax.axhline(50*dl,color=gray,lw=1.2,ls=sty,label=r'$n\delta$'+f', '+r'$\delta$'+f'={dl:g}')
ax.set_yscale('log');ax.set_ylim(1e-10,None);ax.set_xlabel('Singular-value index');ax.set_ylabel('Singular value of $H_{50}$');ax.legend(frameon=False,ncol=2,loc='upper right');ax.grid(alpha=.12,which='both');fig.tight_layout();save('f03_spectra')

# 2) dstar count / bath dependence; two panels
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(6.8,3.2),gridspec_kw={'width_ratios':[1,1.4]})
ct=hk50.groupby('delta').dstar.value_counts().unstack(fill_value=0).sort_index(ascending=False)
x=np.arange(len(ct)); ax1.plot(x,ct.get(2,pd.Series(index=ct.index,data=0)).values,'o-',color=blue,lw=1.8,label=r'$d_\mathrm{LB}=2$'); ax1.plot(x,ct.get(1,pd.Series(index=ct.index,data=0)).values,'s--',color=copper,lw=1.4,label=r'$d_\mathrm{LB}=1$')
ax1.set_xticks(x,[f'{v:g}' for v in ct.index]);ax1.set_xlabel(r'Tolerance $\delta$');ax1.set_ylabel('Parameter sets (of 144)');ax1.set_ylim(0,155);ax1.legend(frameon=False,fontsize=8);ax1.grid(alpha=.15)
mat=hk50[(hk50.delta==.003)&(hk50.src=='D2')].groupby(['gam','beta']).dstar.mean().unstack().sort_index()
im=ax2.imshow(mat.values,cmap='YlGnBu',vmin=1,vmax=2,origin='lower',aspect='auto');ax2.set_xlabel(r'Inverse temperature $\beta$');ax2.set_ylabel(r'Bath cutoff $\gamma$');ax2.set_xticks(range(len(mat.columns)),[f'{v:g}' for v in mat.columns]);ax2.set_yticks(range(len(mat.index)),[f'{v:g}' for v in mat.index]); cb=fig.colorbar(im,ax=ax2,fraction=.045,pad=.025);cb.set_label('Mean $d_{LB}$');fig.tight_layout();save('f04_bounds')

# 3) ERA 4 distinct summary distributions and outliers in right side panel
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(6.75,3.25))
for dm in [1,2,3,4]:
 x=era[era.dM==dm].era_td_all.replace(0,np.nan).dropna().values
 lo,md,hi=np.quantile(x,[.1,.5,.9]); ax1.plot([dm,dm],[lo,hi],color=blue,lw=4,alpha=.65);ax1.scatter([dm],[md],c=copper,s=28,zorder=4)
 y=era[era.dM==dm].era_dF_max_all.values
 ax2.scatter(np.full(len(y),dm)+np.linspace(-.12,.12,len(y)),np.clip(y,1e-10,None),s=3.5,alpha=.33,c=blue)
ax1.set_yscale('log');ax1.set_ylim(1e-9,1);ax1.set_xlabel(r'Memory index $d_M$');ax1.set_ylabel('Mean trace-norm deviation');ax1.set_title('10th--90th percentiles and median')
ax2.set_yscale('log');ax2.set_xlabel(r'Memory index $d_M$');ax2.set_ylabel(r'Max map error $\|\widehat S-S\|_F$');ax2.set_title('Individual linear-realization errors');
for a in (ax1,ax2):a.set_xticks([1,2,3,4]);a.grid(alpha=.12,which='both')
fig.tight_layout();save('f05_era')

# 4) learned offgrid binned by seed and set (pair across 32 sets)
x=lr[lr.part=='offgrid'].groupby(['set','dM']).td_all.mean().reset_index();piv=x.pivot(index='set',columns='dM',values='td_all');
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(6.85,3.1))
for idx,(s,row) in enumerate(piv.iterrows()):ax1.plot(row.index,row.values,color=gray,lw=.7,alpha=.28)
med=piv.median();ax1.plot(med.index,med.values,'o-',lw=1.7,ms=5,c=navy,label='Across-set median');ax1.set_ylabel('Mean trace distance');ax1.set_xlabel(r'Memory register dimension $d_M$');ax1.set_xticks([1,2,3,4]);ax1.grid(alpha=.15);ax1.legend(frameon=False)
ref=piv[2]; ratio=piv.div(ref,axis=0); 
for dm,col in [(1,copper),(3,teal),(4,blue)]:
 dat=ratio[dm];ax2.scatter([dm]*len(dat),dat,alpha=.27,s=9,c=col);ax2.scatter(dm,dat.mean(),c=navy,marker='_',s=160,zorder=5)
ax2.axhline(1,color=gray,ls='--',lw=1);ax2.set_ylabel(r'Error ratio relative to $d_M=2$');ax2.set_xticks([1,3,4]);ax2.set_xlabel(r'Memory register dimension $d_M$');ax2.grid(alpha=.15)
fig.tight_layout();save('f06_cptp')

# 5) per system comparisons
p=per.pivot(index='set',columns='cls',values='td_all')
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(6.85,3.15));
a=p['Free-linear dM2'];b=p['CP dM2'];c=p['CP dM1']
for aa,bb,lab,col in [(a,b,'linear vs CPTP',blue),(b,c,'CPTP: $d_M=2$ vs 1',copper)]:
 ax1.scatter(aa,bb,label=lab,c=col,s=23,alpha=.8)
lims=[min(a.min(),b.min(),c.min())*.7,max(a.max(),b.max(),c.max())*1.3];ax1.plot(lims,lims,'--',c=gray,lw=1);ax1.set_xscale('log');ax1.set_yscale('log');ax1.set_xlabel('Reference comparator error');ax1.set_ylabel('Alternative realization error');ax1.legend(frameon=False,fontsize=7);ax1.grid(alpha=.15,which='both')
vals=[a.values,b.values,c.values];lbs=['Linear\n$d_M=2$','CPTP\n$d_M=2$','CPTP\n$d_M=1$']
for j,dat in enumerate(vals):
 ax2.scatter(np.full(len(dat),j)+np.linspace(-.1,.1,len(dat)),dat,c=[gray,teal,copper][j],s=12,alpha=.55)
 ax2.scatter(j,np.median(dat),marker='_',c=navy,s=200,zorder=5)
ax2.set_yscale('log');ax2.set_xticks(range(3),lbs);ax2.set_ylabel('Error across 12 parameter sets');ax2.grid(alpha=.15,which='both');fig.tight_layout();save('f07_per_system')

# 6) pseudomode paired best, and ratiometric by gamma
best=pm.loc[pm.groupby('set').pseudomode_td_mean.idxmin()].sort_values('set').reset_index(drop=True)
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(6.85,3.15))
pr=best.learned_cptpme_dM2_td_mean;pmv=best.pseudomode_td_mean
ax1.scatter(pr,pmv,c=[blue if p>l else copper for p,l in zip(pmv,pr)],s=35,edgecolor='white',lw=.4)
low=min(pr.min(),pmv.min())*.7;high=max(pr.max(),pmv.max())*1.25;ax1.plot([low,high],[low,high],'--',c=gray);ax1.set(xscale='log',yscale='log',xlabel='Learned embedding mean error',ylabel='Best tested pseudomode mean error');ax1.grid(alpha=.14,which='both');
# ratios allow wins negative log10
rat=np.log10(pmv/pr);yy=np.arange(len(rat));ax2.axvline(0,c=gray,lw=1);ax2.scatter(rat,yy,c=[blue if r>0 else copper for r in rat],s=28);ax2.set_yticks(yy,[f'{i+1:02d}' for i in yy]);ax2.set_xlabel(r'$\log_{10}(e_{\rm PM}/e_{\rm learned})$');ax2.set_ylabel('Held-out parameter-set index');ax2.grid(axis='x',alpha=.14);fig.tight_layout();save('f08_pseudomode')

# 7) obstruction measured/floor and budget dependence
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(6.85,3.25))
ax1.scatter(ob.floor,ob.measured,c=ob.M,cmap='viridis',s=25,alpha=.85);lim=[min(ob.floor.min(),ob.measured.min())*.8,max(ob.floor.max(),ob.measured.max())*1.2];ax1.plot(lim,lim,ls='--',c=gray);ax1.set(xlabel='Analytic integral lower bound',ylabel='Measured correlation mismatch');ax1.grid(alpha=.15)
ax2.scatter(ob.Omega_w,ob.measured/ob.floor,c=ob.M,cmap='viridis',s=25);ax2.axhline(1,ls='--',c=gray);ax2.set(xlabel=r'Weighted mode budget $\Omega_w$',ylabel='Measured / certified bound');ax2.grid(alpha=.15);fig.tight_layout();save('f09_obstruction')

# Source table summary for traceability
stats={'dstar_counts':hk50.groupby(['delta','dstar']).size().to_dict(), 'era_median':era.groupby('dM').era_td_all.median().to_dict(), 'offgrid_mean_by_dM':lr[lr.part=='offgrid'].groupby('dM').td_all.mean().to_dict(), 'best_pseudomode_sets':len(best), 'best_pseudomode_learned_wins':int((pr<pmv).sum()),'obstruction_check':int(ob.ok.sum()),'obstruction_count':len(ob),'per_system_medians':p.median().to_dict()}
# JSON tuple keys conversion
stats['dstar_counts']={f'{d:g}/{m}':int(v) for (d,m),v in stats['dstar_counts'].items()}
(ROOT/'figure_source_summary.json').write_text(json.dumps(stats,indent=2))
print(json.dumps(stats,indent=2)); print('Figures:', sorted(f.name for f in OUT.iterdir()))
