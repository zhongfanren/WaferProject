"""Build the internal evidence dashboard and the editable repricing workbook."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import fontManager
import xlsxwriter

out=Path('results/ijpr')
d=pd.read_csv(out/'extension.csv').query('primary')
m=d.query('miss==10 and review==.25 and alpha==.005 and capacity==.1').copy()
m['over']=(m.load>.1)|(m.risk>.005)
m['bundle']=10*m.fn+m.fp_map+.25*m.load
panels=['Mixed64','Mixed256','Lots']
titles=['MixedWM38 · 64','MixedWM38 · 256','WM811K · 按批次']
methods=['Single','Bayes','Margin','Entropy','Split','Fixed','Economic']
labels=['自动 · 单约束','成本排序复核','边际不确定性','熵排序复核','拆半校准','固定 0.5','无约束经济规则']
colors=['#12645e','#ab5a26','#31598d']
g=m.groupby(['panel','method']).mean(numeric_only=True)
rob=pd.read_csv(out/'robustness.csv')
font=Path('C:/Windows/Fonts/msyh.ttc')
if font.exists():
    fontManager.addfont(str(font))
    fontManager.addfont(str(font.parent/'msyhbd.ttc'))
plt.rcParams.update({'font.family':'Microsoft YaHei' if font.exists() else 'Noto Sans CJK SC',
                     'font.size':9,'axes.unicode_minus':False,'pdf.fonttype':42,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
                     'text.color':'#172f42','xtick.color':'#375566','ytick.color':'#375566'})

def page(i,title,sub):
    f=plt.figure(figsize=(8.27,11.69))
    f.text(.07,.95,'生产决策研究    /    晶圆图复核分配',size=10,color=colors[0],weight='bold')
    f.text(.93,.95,f'{i:02d}    /    04',ha='right',size=10)
    f.text(.07,.896,title,weight='bold',size=19)
    f.text(.07,.858,sub,size=9.1)
    f.text(.07,.034,'内部研究记录    ·    制图与数据分析辅助工具为 OpenAI Codex（GPT-6）    ·    数值来自本地模型实验',size=8,color='#567078')
    return f

def table(f,box,cols,rows,highlight=(),sizes=None):
    ax=f.add_axes(box)
    ax.axis('off')
    tbl=ax.table(cellText=rows,colLabels=cols,bbox=[0,0,1,1],colWidths=sizes,cellLoc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    for (r,c),cell in tbl.get_celld().items():
        cell.set_linewidth(.65)
        cell.set_edgecolor('white')
        cell.set_facecolor('#19394a' if r==0 else '#d3ece3' if r in highlight else '#f0f4f6' if r%2 else '#e7eff2')
        if r==0:
            cell.get_text().set_color('white')

def write_pdf():
    with PdfPages(out/'Evidence.pdf') as pdf:
        f=page(1,'有限复核能力下，一千张图要付出多少成本？','情景假设为漏报每类 10、误报每类 1、整图复核 0.25。限额为自动漏标 0.5%、复核 10%。')
        ax=f.add_axes([.24,.61,.65,.19])
        y=np.arange(3)
        for j,method in enumerate(['Single','Bayes']):
            cost=[g.loc[(p,method),'cost']*1000 for p in panels]
            bars=ax.barh(y+j*.34,cost,height=.3,color=['#9cb3bf',colors[0]][j],label=labels[j])
            ax.bar_label(bars,fmt='%.1f',padding=4)
        ax.set_yticks(y+.17,titles)
        ax.set_xlim(0,880)
        ax.invert_yaxis()
        ax.legend(loc='lower center',bbox_to_anchor=(.48,1.02),ncol=2,frameon=False)
        ax.grid(axis='x',alpha=.2)
        rows=[]
        for p in panels:
            a,b=g.loc[(p,'Single')],g.loc[(p,'Bayes')]
            rows.append([p,f'{(a.fn-b.fn)*10000:.1f}',f'{(a.fp-b.fp)*1000:.1f}',f'{-b.load*250:.1f}',
                         f'{(a.cost-b.cost)*1000:.1f}',f'{1-b.cost/a.cost:.1%}',f'{.25+(a.cost-b.cost)/b.load:.3f}'])
        f.text(.07,.535,'净节省的来源  /  每千张图，正数为节省',weight='bold',size=12)
        table(f,[.07,.383,.86,.126],['样本','漏报项','误报项','复核项','净节省','降幅','临界单价'],rows)
        f.text(.07,.333,'临界单价是复核一次所能接受的最高价格，以一次标签误报的成本为单位。',size=10)
        f.text(.07,.286,'三组节省主要来自少开无效的缺陷排查任务。固定 0.5 在两组混合图上更便宜，\n但三组中都未达到自动漏标目标。复核模型假设整图复核能纠正标签错误。',linespacing=1.7)
        f.text(.07,.198,'统计口径',size=12,weight='bold')
        f.text(.07,.106,'Mixed64 与 Mixed256 使用相同的去重数据划分，批量和训练精度不同。Lots 表示先等概率选取\n有标签的批次，再在该批次内等概率选一张图。每组 5 次重训，各次测试集存在重叠。\n新方法与自动单约束采用相同分数和总置信要求。表中成本是情景量，不能解释为工厂实测节省。',linespacing=1.7)
        pdf.savefig(f);plt.close(f)

        f=page(2,'规则对照与超限记录','风险与复核率均以全部到达图为分母。FN、FP 和成本按每千张图计。超限列为任一指标超限的测试次数。')
        rows=[]
        for p in panels:
            for method,name in zip(methods,labels):
                z=g.loc[(p,method)]
                rows.append([p,name,f'{z.risk:.3%}',f'{z.load:.2%}',f'{z.fn*1000:.1f}',f'{z.fp*1000:.1f}',f'{1000*z.cost:.1f}',f'{round(z.over*5)}/5'])
        table(f,[.06,.229,.88,.60],['样本','规则','漏标风险','复核率','FN','FP','成本','超限'],rows,[2,9,16],[.14,.20,.13,.12,.09,.1,.12,.1])
        f.text(.07,.175,'例外与解释',weight='bold',size=12)
        f.text(.07,.082,'成本排序复核在 Lots 的种子 101 上漏标率为 0.761%。两组混合图在种子 82 上复核率略高于 10%。\nMixed256 的种子 62 上，复核比自动单约束更贵。无约束经济规则在三组中均超过复核容量。\n复核量约束作用于长期比例。有限测试集和单班次都可能超限。',linespacing=1.6)
        pdf.savefig(f);plt.close(f)

        f=page(3,'预算、复核能力与人工可靠性','上图固定复核能力 10%，下图固定自动漏标预算 0.5%。各点分别校准，线段仅用于连接观测点。')
        b=d.query("method=='Bayes' and miss==10 and review==.25")
        for j,(col,cond,title) in enumerate([('alpha','capacity==.1','自动漏标预算'),('capacity','alpha==.005','复核能力上限')]):
            ax=f.add_axes([.155,.602-.273*j,.73,.18])
            for p,c in zip(panels,colors):
                sub=b.query(cond).query('panel==@p').groupby(col).cost.mean()
                ax.plot(100*sub.index,sub.values*1000,'o-',color=c,label=p)
            ax.set_xticks(100*sub.index,[f'{i:g}%' for i in 100*sub.index])
            ax.set_ylabel('每千张图的成本')
            ax.set_xlabel(title)
            ax.grid(alpha=.25)
            if j==0: ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3,frameon=False)
        f.text(.07,.241,'若复核也会漏标，需要从总预算中提前扣除多少？',weight='bold',size=11)
        rows=[]
        for p in panels:
            sub=rob.query("panel==@p and method=='protected'").groupby('error').front_cost.mean()
            rows.append([p]+[f'{v*1000:.0f}' for v in sub.values])
        table(f,[.07,.112,.86,.108],['复核漏标上界','0%','0.5%','1%','2%','3%'],rows,sizes=[.23]+[.154]*5)
        f.text(.07,.073,'表内仅计自动端错误与复核费用，未计人工残余错误损失。自动风险预算按 0.005 减上界乘 0.1 重新校准。',size=8)
        pdf.savefig(f);plt.close(f)

        f=page(4,'逐次成本差与稳健性检查','成本差取复核减自动单约束。横条为固定模型与阈值后，对测试图或整批次做 1,000 次配对重采样的百分位区间。')
        ax=f.add_axes([.26,.415,.635,.395])
        ci=pd.read_csv(out/'paired_extension.csv').query("against=='Single'")
        for i,(_,r) in enumerate(ci.iterrows()):
            color=colors[panels.index(r.panel)]
            ax.plot([1000*r.lower,1000*r.upper],[i,i],lw=2,color=color)
            ax.plot(1000*r['mean'],i,'o',color=color)
        ax.set_yticks(range(len(ci)),[f'{r.panel}    {r.seed}' for r in ci.itertuples()])
        ax.axvline(0,color='#4b606a',ls='--')
        ax.invert_yaxis()
        ax.set_xlabel('每千张图的成本差  /  左侧为复核节省')
        ax.grid(axis='x',alpha=.2)
        rows=[]
        for p in panels:
            stats=rob.query("panel==@p").groupby('method').front_cost.mean()
            rows.append([p,f"{1000*g.loc[(p,'Bayes'),'cost']:.1f}"]+[f'{stats[k]*1000:.1f}' for k in ('split25','split50','split75')])
        f.text(.07,.329,'校准样本共用或拆分  /  每千张图的成本',weight='bold',size=11)
        table(f,[.07,.181,.86,.12],['样本','共用','拆分 25%','拆分 50%','拆分 75%'],rows)
        f.text(.07,.09,'百分比为留给复核阈值的样本比例，其余用于漏标校准。每个模型随机拆分 100 次。\n样本不足时，自动判读会报出全部标签。区间不含重训和再校准的波动，各次也不是独立试验。',linespacing=1.7)
        pdf.savefig(f);plt.close(f)

if __name__=='__main__':
    write_pdf()
