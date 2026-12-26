"""Grafik dari CSV dan matriks aktual. Tanpa gambar dataset."""
import json
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

root=Path(__file__).resolve().parents[1]
results=root/'results'
work=results/'optimization'/sha256((results/'audit/dataset_manifest.csv').read_bytes()).hexdigest()[:12]
figs=results/'figures/optimization'
metrics=results/'metrics'
figs.mkdir(exist_ok=True)
colors=['#663e29','#28745c','#bc8139','#649a8c']
cmap=LinearSegmentedColormap.from_list('daun',['#fff8e7','#97bca3','#155341'])
plt.rcParams.update({'figure.facecolor':'#fff9ee','axes.facecolor':'#fff9ee',
    'axes.spines.top':False,'axes.spines.right':False,'text.color':colors[0],
    'axes.prop_cycle':plt.cycler(color=colors)})


def finish(fig,path):
    fig.tight_layout()
    fig.savefig(path,dpi=125,bbox_inches='tight')
    plt.close(fig)


def run_plots(folder):
    """Matriks memakai validasi untuk seleksi dan test untuk final."""
    final='07_final' in folder.parts
    m=pd.read_csv(folder/'matrix.csv',index_col=0)
    opt=folder.parent.name
    fig,ax=plt.subplots(figsize=(7,6))
    ax.imshow(m,cmap=cmap,vmin=0,vmax=3)
    for i,j in zip(*np.nonzero(m.values)):
        ax.text(j,i,str(m.iloc[i,j]),ha='center',va='center',color='white' if m.iloc[i,j]>1 else 'black')
    split='uji' if final else 'validasi'
    ax.set(xticks=range(20),xticklabels=m.columns,yticks=range(20),yticklabels=m.index,
           xlabel='Prediksi',ylabel='Label asli',title=f'{opt} • Matriks kebingungan ({split})')
    ax.tick_params(labelsize=8)
    finish(fig,folder/'confusion_matrix.png')
    h=pd.read_csv(folder/'training_history.csv')
    fig,axes=plt.subplots(1,2,figsize=(9,3))
    for a,k,t in zip(axes,['accuracy','loss'],['Akurasi','Loss']):
        for pre,l in [('','Latih'),('val_','Validasi')]:
            a.plot(np.arange(1,len(h)+1),h[pre+k],label=l)
        a.set(title=f'{opt} • {t}',xlabel='Epoch')
        a.legend(frameon=False)
    finish(fig,folder/'training_performance.png')


def chart(table,title,name):
    ax=table.plot.bar(figsize=(9,4),rot=0,width=.8)
    ax.set(title=title,ylabel='Persen',xlabel='',ylim=(0,100))
    ax.legend(ncol=4,frameon=False,loc='upper center',fontsize=9)
    ax.grid(axis='y',alpha=.18)
    finish(ax.figure,figs/(name+'.png'))


def publish():
    import shutil
    for p in work.glob('*/*/*/matrix.csv'):
        if not (p.parent/'training_performance.png').exists():
            run_plots(p.parent)
    sel=pd.read_csv(work/'selection.csv')
    final=pd.read_csv(work/'final.csv')
    for table,name in [(sel,'optimization'),(final,'final')]:
        table.to_csv(metrics/(name+'.csv'),index=False)
    demo=final[final.seed==42].set_index('optimizer')
    base=pd.read_csv(metrics/'revised_results.csv').set_index('optimizer')
    for name,table,title in [('historis',pd.read_csv(metrics/'historical_results.csv').set_index('optimizer'),
        'Historis • jumlah data dan epoch berbeda'),('baseline',base,'Baseline • 10 epoch'),
        ('final',demo,'Final • konfigurasi individual, seed 42')]:
        cols=['test_accuracy','test_precision','test_recall','test_f1'] if name=='final' else [
            'test_accuracy','weighted_precision','weighted_recall','weighted_f1_score']
        chart(table[cols].set_axis(['Akurasi','Presisi','Recall','F1'],axis=1)*100,title+' • data uji',name)
    chart(pd.DataFrame({'Baseline':base.test_accuracy,'Final':demo.test_accuracy})*100,
          'Akurasi uji • split tetap, seed 42','perubahan')
    stages={}
    for opt,g in sel.groupby('optimizer',sort=False):
        stages[opt]=[g[g.stage==s].f1.max()*100 for s in ['baseline','01_extended','02_preprocessing','03_aug','05_tuning','04_fine']]
    chart(pd.DataFrame(stages,index=['Baseline','30 epoch','Praproses','Augmentasi','Tuning','Fine-tuning']),
          'F1 tertimbang validasi • kandidat tertinggi tiap tahap','tahapan')
    classes={}
    for opt,r in demo.iterrows():
        folder=work/r.location
        for name in ['confusion_matrix','training_performance']:
            shutil.copyfile(folder/(name+'.png'),figs/f'{opt}_{name}.png')
        rep=json.loads((folder/'report.json').read_text())
        for label in list(rep)[:20]:
            classes[opt,label]=rep[label]
    per=pd.DataFrame(classes).T
    per.index.names=['optimizer','kelas']
    per.to_csv(metrics/'per_class.csv')
    ax=per['f1-score'].unstack(0).plot.bar(figsize=(11,4),rot=0)
    ax.set(title='F1 per kelas • data uji, seed 42',ylabel='F1',xlabel='Aksara',ylim=(0,1.22))
    ax.legend(ncol=3,frameon=False,loc='upper center')
    finish(ax.figure,figs/'kelas.png')


if __name__=='__main__':
    publish()
