import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Arial','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#788593','axes.labelcolor':'#142b39','text.color':'#142b39','xtick.major.size':3,'ytick.major.size':3,'axes.titleweight':'bold','pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':.65})
from pathlib import Path
import sys
fig=Path(sys.argv[2])
fig.mkdir(parents=True,exist_ok=True)
get=lambda k:pd.read_csv(Path(sys.argv[1])/f'Figure{k}.csv')
db=['MIMIC-IV','eICU'];C=['#155978','#ba4d24'];colors=['#63609c','#156485','#c0611e','#99364f']
labs=['Low','Normal','Mild','High']
def done(f,k):
 for ext in ['pdf','svg']:f.savefig(fig/f'Figure{k}.{ext}',bbox_inches='tight',pad_inches=.12)
 plt.close(f)
def start(ax,j,lab,ymax,letter=None):
 ax.set_title((letter or 'AB'[j])+'   '+db[j],loc='left',pad=10)
 ax.set_axisbelow(True);ax.grid(axis='y',lw=.5,color='#d4dde2');ax.set_ylim(0,ymax)
 if j==0:ax.set_ylabel(lab)
def legend(f,ax,cols=2):
 f.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.51,1.015),frameon=False,ncol=cols,fontsize=10)
f,axes=plt.subplots(1,2,figsize=(8.8,5.15));f.subplots_adjust(wspace=.22,top=.86,bottom=.34)
for j,ax in enumerate(axes):
 z=get('2_'+'AB'[j]);start(ax,j,'Cumulative incidence (%)',70);xx=[24,36,48,60,72];ax.set_xticks(xx);ax.set_xlim(24,72)
 ax.set_xlabel('Time since ICU admission (h)')
 ax.text(0,-.335,'Admissions at risk',weight='bold',transform=ax.transAxes,fontsize=9)
 for k,g in z.groupby('historical_group'):
  ax.step(g.hour,g.recurrence_CIF*100,where='post',color=colors[k],label=labs[k],lw=1.6,ls=[':','-','--','-.'][k])
  ax.fill_between(g.hour,g.CI95_low*100,g.CI95_high*100,step='post',color=colors[k],alpha=.13,lw=0)
  y=-.43-.092*k
  ax.text(-.09,y,labs[k],ha='right',transform=ax.transAxes,color=colors[k],fontsize=8.2)
  for h in xx:ax.text((h-24)/48,y,f'{int(g.loc[g.hour==h,"at_risk"].iloc[0]):,}',ha='center',transform=ax.transAxes,fontsize=8.5)
f.subplots_adjust(wspace=.52);f.legend(*axes[0].get_legend_handles_labels(),title='Early mean respiratory rate',ncol=4,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.07));done(f,'2')
def paired(ax,x,y,l,h,i,label,w=.32):
 pos=np.asarray(x)+(i-.5)*w
 ax.bar(pos,y,w*.94,color=C[i],label=label,alpha=.93)
 ax.errorbar(pos,y,yerr=[y-l,h-y],color='#162733',lw=1,capsize=3,fmt='none')
 return pos
f,ax=plt.subplots(figsize=(7,3.75));f.subplots_adjust(top=.82)
for i,(iv,g) in enumerate(get('S2_A').groupby('contrast',sort=False)):
 pos=paired(ax,[0,1],g.estimate,g.lo,g.hi,i,iv.replace('Hours ','')+' h',.28)
 for x,y,hi in zip(pos,g.estimate,g.hi):ax.text(x,hi+.06,f'{y:.2f}',ha='center',weight='bold')
ax.set_xticks([0,1],db);ax.set_xlim(-.5,1.5);ax.set_ylim(0,2.85);ax.axhline(1,ls='--',lw=.8,color='.35');ax.set_ylabel('Adjusted cause-specific hazard ratio\nper 5 breaths/min higher early mean RR');legend(f,ax);done(f,'S2')
f,axes=plt.subplots(1,2,figsize=(10.5,4.5));f.subplots_adjust(top=.78,wspace=.17)
for j,(name,a) in enumerate(get('S3').groupby('database',sort=False)):
 ax=axes[j];start(ax,j,'Standardized mortality after hour 48 (%)',21)
 for i,(label,g) in enumerate(a.groupby('adjustment',sort=False)):
  pos=paired(ax,range(4),g.mortality_percent,g.CI95_lower,g.CI95_upper,i,['Clinical data through hour 24','Clinical data updated at hour 48'][i])
  for x,y,h in zip(pos,g.mortality_percent,g.CI95_upper):ax.text(x+(i-.5)*.055,h+.45,f'{y:.1f}',ha='center',color=C[i],weight='bold',fontsize=9.6)
 ax.set_xticks(range(4),['Neither','Early only','Later only','Both'],fontsize=9);ax.set_xlabel('Windows with sustained tachypnea')
legend(f,ax);done(f,'S3')
f,ax=plt.subplots(figsize=(7.5,3.9));f.subplots_adjust(top=.83)
for i,(label,g) in enumerate(get('S4').groupby('database',sort=False)):
 x=g.layer+(i-.5)*.085
 ax.errorbar(x,g.OR,yerr=[g.OR-g.CI95_lower,g.CI95_upper-g.OR],marker='os'[i],linewidth=1.6,color=C[i],label=label,capsize=4,ls=['-','--'][i])
 for xx,y,lo,hi in zip(x,g.OR,g.CI95_lower,g.CI95_upper):
  ax.text(xx+(-.09 if i==0 else .09),hi+.036 if i==0 else lo-.042,f'{y:.2f}',va='bottom' if i==0 else 'top',ha='center',weight='bold',color=C[i])
ax.set_xticks(range(1,5),[f'Model {i}' for i in range(1,5)]);ax.set_ylim(.90,2.09);ax.axhline(1,ls=':',color='.3');ax.set_xlim(.71,4.29);ax.set_ylabel('Adjusted odds ratio for death\nper 5 breaths/min higher early mean RR');legend(f,ax);done(f,'S4')
f,axes=plt.subplots(2,2,figsize=(10.4,7.4));f.subplots_adjust(top=.86,hspace=.56,wspace=.21)
for i,(label,g) in enumerate(get('S5').groupby('panel')):
 ax=axes.flat[i];start(ax,i%2,['Incidence by hour 72 (%)','Difference (percentage points)'][i//2],80 if i<2 else 30,label)
 for k,(name,z) in enumerate(g.groupby('rule',sort=False)):
  pos=paired(ax,range(len(z)),z.estimate,z.lower95,z.upper95,k,['Hourly median','First valid reading each hour'][k])
  for xx,y,h in zip(pos,z.estimate,z.upper95):
   ax.text(xx+(k-.5)*.077,h+(1.7 if i<2 else .68),f'{y:.1f}' if i<2 else f'{y:.2f}',ha='center',color=C[k],fontsize=9.7,weight='bold')
 ax.set_xticks(range(4) if i<2 else range(2),labs if i<2 else ['36 h','72 h'],fontsize=9)
 ax.set_xlabel('Early mean respiratory rate' if i<2 else 'Time since ICU admission')
legend(f,axes.flat[0]);done(f,'S5')
f,axes=plt.subplots(1,2,figsize=(10.4,4.6));f.subplots_adjust(wspace=.19,top=.79)
for j,(label,g) in enumerate(get('S6').groupby('cohort',sort=False)):
 ax=axes[j];start(ax,j,'Probability of sustained tachypnea (%)',22)
 for i,(s,z) in enumerate(g.groupby('earlier RR')):
  x=np.arange(4)+(i-.5)*.33;y=z['probability %'].values
  if i==0:last=y
  else:
   for idx in range(4):ax.plot([idx-.165,idx+.165],[last[idx],y[idx]],color='#8196a1',lw=1.6,zorder=1)
  ax.errorbar(x,y,yerr=[y-z['95% lower'],z['95% upper']-y],color=C[i],fmt='os'[i],label=f'Early mean RR {s} breaths/min',capsize=3,linewidth=1.1)
  for xx,yy,h in zip(x,y,z['95% upper']):ax.text(xx+(i-.5)*.04,h+.45,f'{yy:.1f}',ha='center',color=C[i],weight='bold',fontsize=9.5)
 ax.set_xticks(range(4),['Same low\ncategory','Lower\ncategory','Advanced\nin both','Higher\ncategory'],fontsize=9);ax.set_xlabel('Change in respiratory support category')
legend(f,axes[0]);done(f,'S6')

f,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
for j in range(2):
    z=get('1_'+'AB'[j])
    ax=axes[j]
    ax.set_title(db[j])
    ax.plot(z.prior_rr,z.odds_ratio,color=C[j])
    ax.fill_between(z.prior_rr,z.ci_low,z.ci_high,alpha=.2,color=C[j])
    ax.axhline(1,color='gray',ls='--')
    ax.set(xlabel='Early mean RR (breaths/min)',ylabel='Adjusted OR')
z=get('1_C')
ax=axes[2]
for i,r in z.iterrows():
    ax.plot([r.ci_low,r.ci_high],[i,i],color=C[i//2])
    ax.scatter(r.odds_ratio,i,color=C[i//2])
ax.set_yticks(range(len(z)),[r.database+(' all normal' if int(r.stable) else ' any abnormal') for r in z.itertuples()])
ax.axvline(1,color='gray',ls='--')
ax.set_xlabel('Adjusted OR per 5 breaths/min')
done(f,'1')
f,axes=plt.subplots(1,2,figsize=(12,6),layout='constrained')
for j,ax in enumerate(axes):
    z=get('S1_'+'AB'[j])
    ax.set_title(db[j])
    for i,r in z.iterrows():
        if pd.isna(r.odds_ratio):
            ax.text(1.01,i,'NE')
        else:
            ax.plot([r.ci_low,r.ci_high],[i,i],color=C[j])
            ax.scatter(r.odds_ratio,i,color=C[j])
    ax.set_yticks(range(len(z)),z.label)
    ax.invert_yaxis()
    ax.axvline(1,color='gray',ls='--')
    ax.set_xlabel('Adjusted OR per 5 breaths/min')
done(f,'S1')
