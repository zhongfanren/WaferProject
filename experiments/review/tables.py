"""Build the revision's TeX tables and sensitivity plot from the review CSVs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('results/review')
DEST = Path('paper/revision')
MAIN = ['Fixed','Class-F1','Dual-CLT','Shared-CLT','Shared-CRC','Path-CRC','Work-CRC','Any-CRC']
PATHS = ['Shared-CRC','Path-CRC','Work-CRC']
BATCHES = [64,256]


def read(name):
    return pd.concat([pd.read_csv((ROOT/'batch64' if b==64 else ROOT)/(name+'.csv')).assign(batch=b)
                      for b in BATCHES],ignore_index=True)


def tab(name, fmt, head, lines):
    body = [r'\begin{tabular}{@{}'+fmt+'@{}}',r'\toprule',head+r' \\',r'\midrule']
    for row in lines:
        body.append(' & '.join(map(str,row))+r' \\' if row else r'\midrule')
    body += [r'\bottomrule',r'\end{tabular}']
    (DEST/(name+'.tex')).write_text('\n'.join(body)+'\n',encoding='utf8')


def build():
    DEST.mkdir(parents=True, exist_ok=True)
    all_rows = read('main')
    rows = all_rows.query("profile=='equal' and alpha==0.005")
    cls = read('classes')
    repeated = read('resplits')
    sizes = pd.read_csv(ROOT/'sizes.csv')
    lines, sensitivity, seeds, counts, weight, size_rows = [], [], [], [], [], []
    for b in BATCHES:
        subset = rows[rows.batch==b]
        if lines:
            lines.append([])
            sensitivity.append([])
            seeds.append([])
            weight.append([])
            size_rows.append([])
        for name in MAIN:
            s = subset[subset.method==name]
            assert len(s)==5
            avg = s.mean(numeric_only=True)
            lines.append([b,name,rf'{avg.risk:.5f} $\pm$ {s.risk.std():.5f}',f'{100*avg.any_miss:.2f}',
                          f'{avg.recall:.4f}',f'{avg.precision:.4f}',f'{avg["flags"]:.3f}',
                          f'{avg.fp:.1f}',f'{avg.fn:.1f}',f'{100*avg.review:.2f}',s.over.sum()])
        for name in PATHS:
            s = repeated[(repeated.batch==b)&(repeated.method==name)]
            assert len(s)==500
            per = s.groupby('seed').over.sum()
            sensitivity.append([b,name,f'{s.risk.mean():.5f}',f'{s.risk.quantile(.95):.5f}',
                                f'{100*s.over.mean():.1f}',f'{per.min()}--{per.max()}'])
            sub = sizes[(sizes.batch==b)&(sizes.method==name)]
            size_rows.append([b,name]+[f'{s.risk.mean():.4f}/{s["flags"].mean():.2f}' for _,s in sub.groupby('n')])
        for seed,s in subset.groupby('seed'):
            seeds.append([b,seed]+[f'{s[s.method==name].risk.item():.5f}' for name in MAIN[:-1]]
                         +[f'{s[s.method=="Any-CRC"].any_miss.item():.5f}'])
        for pr in ['equal','manual']:
            s = all_rows.query("method=='Work-CRC' and batch==@b and alpha==0.005 and profile==@pr")
            f = cls.query("method=='Work-CRC' and batch==@b and profile==@pr").groupby('k').fn.sum()
            weight.append([b,pr,f'{s.risk.mean():.5f}',f'{s.unweighted.mean():.5f}',int(s.over.sum()),
                           f[5], f[6], f[7],f[:5].sum()])
    tab('primary','rlrrrrrrrrr',r'Batch & Rule & $R$ (mean $\pm$ SD) & $A$ (\%) & Recall & Precision & $C$ & FP & FN & Flagged (\%) & Over',lines)
    tab('resplit','rlrrrr',r'Batch & Rule & Mean & 95th & Over (\%) & Range',sensitivity)
    tab('seed','rrrrrrrrrr',r'Batch & Seed & Fixed & Class-F1 & Dual-CLT & Shared-CLT & Shared-CRC & Path-CRC & Work-CRC & Any-CRC',seeds)
    tab('weights','rlrrrrrrr',r'Batch & Weights & $R_w$ & $R$ & Over & Near-full & Scratch & Random & Other',weight)
    tab('size','rlrrrr',r'Batch & Rule & 277 & 693 & 1,387 & 2,775',size_rows)
    names = ['Center','Donut','Edge-Loc','Edge-Ring','Loc','Near-full','Scratch','Random']
    for k,label in enumerate(names):
        c = cls.query("profile=='equal' and k==@k")
        counts.append([label,c.query("batch==64 and method=='Fixed'").positives.sum()]+
                      [c[(c.method==n)&(c.batch==b)].fn.sum() for b in BATCHES
                       for n in ['Fixed','Dual-CLT','Shared-CRC','Work-CRC']])
    tab('class','lrrrrrrrrr',r'Class & Positives & Fixed & Dual & Shared & Work & Fixed & Dual & Shared & Work',counts)

    plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig, axes = plt.subplots(2,2,figsize=(7,3.75),sharex=True,sharey='row')
    for col,b in enumerate(BATCHES):
        ax, cost = axes[:,col]
        ax.set_title(f'Batch {b}',weight='bold')
        ax.plot(range(5),np.ones(5),ls=':',c='.35',lw=1.2,label='Budget')
        for name,mark,color in zip(['Dual-CLT']+PATHS,'s^oD',['#97344b','#276b9e','#d58013','#007764']):
            means = all_rows.query("batch==@b and profile=='equal' and method==@name").groupby('alpha').mean(numeric_only=True)
            for a,vals in [(ax,means.risk/means.index),(cost,means['flags'])]:
                a.plot(range(5),vals,marker=mark,c=color,lw=1.35,ms=4,label=name)
                a.grid(axis='y',alpha=.18)
        cost.set_xticks(range(5),['.001','.0025','.005','.01','.02'])
        cost.set_xlabel(r'Budget $\alpha$')
    axes[0,0].set_ylabel(r'Mean $R$ / $\alpha$')
    axes[1,0].set_ylabel('Labels per map')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False)
    fig.tight_layout(rect=(0,.07,1,1))
    fig.savefig(DEST/'budgets.pdf',bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    build()
