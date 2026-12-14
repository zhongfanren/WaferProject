from .report import out,panels,labels,methods,g,m,xlsxwriter
from openpyxl import load_workbook

with xlsxwriter.Workbook(out/'Reprice.xlsx') as book:
    sheet=book.add_worksheet('成本重估')
    raw=book.add_worksheet('逐次记录')
    def fmt(**kw):
        return book.add_format(dict(font_name='Microsoft YaHei',font_size=10,valign='vcenter',**kw))
    bar=fmt(bg_color='#163745',font_color='white',bold=True,align='center')
    inputfmt=fmt(bg_color='#FCEABD',font_color='#094887',num_format='0.000',bold=True)
    note=fmt(font_color='#31586B',bg_color='#EDF4F7')
    amount=fmt(num_format='0.00',font_color='#036A60')
    rate=fmt(num_format='0.000%')
    dec=fmt(num_format='0.00000')
    for ws in [sheet,raw]:
        ws.hide_gridlines(2)
        ws.set_default_row(21)
        ws.set_column(0,10,17)
        ws.set_column(1,1,20)
        ws.set_landscape()
        ws.fit_to_pages(1,1 if ws==sheet else 0)
    sheet.merge_range('A1:K1','晶圆图判读  /  固定策略的成本重估    ·    仅编辑黄色格',bar)
    for i,(k,v,s) in enumerate([
        ('漏报每类',10.,'一次漏掉真实缺陷标签的损失。以下费用应使用同一单位。'),
        ('误报每类',1.,'一次错误标签触发排查的损失。基础情景设为 1。'),
        ('整片复核',.25,'每张送人工的复核资源成本，无论标签数量。'),
        ('复核纠错比例',1.,'0 至 1。假定按此比例消除原本的漏报和误报，且不产生新错误。'),
        ('到达图数',1000,'改价不重新校准，概率和判定沿用现有策略。Lots 按批次等权。')],start=2):
        sheet.write(i,0,k,note)
        sheet.write(i,1,v,inputfmt)
        sheet.merge_range(i,2,i,10,s,note)
    sheet.data_validation('B3:B5',dict(validate='decimal',criteria='>=',value=0))
    sheet.data_validation('B6',dict(validate='decimal',criteria='between',minimum=0,maximum=1))
    sheet.data_validation('B7',dict(validate='integer',criteria='>=',value=1))
    sheet.write_row(8,0,['样本','方法','自动漏标率','复核率','自动漏报/图','自动误报/图','复核前漏报/图¹','复核前误报/图¹','总成本','对自动净节省','复核临界价'],bar)
    sheet.freeze_panes(9,2)
    for i,p in enumerate(panels):
        base=10+7*i
        a=g.loc[(p,'Single')]
        for j,(k,label) in enumerate(zip(methods,labels)):
            r=base+j
            z=g.loc[(p,k)]
            sheet.write_row(r-1,0,[p,label])
            for c,f in enumerate(['risk','load','fn','fp','recover','clear'],start=2):
                sheet.write(r-1,c,z[f],rate if c<4 else dec)
            formula=f'=$B$7*($B$3*(E{r}+(1-$B$6)*G{r})+$B$4*(F{r}+(1-$B$6)*H{r})+$B$5*D{r})'
            sheet.write_formula(f'I{r}',formula,amount,z.cost*1000)
            sheet.write_formula(f'J{r}',f'=I{base}-I{r}',amount,(a.cost-z.cost)*1000)
            if z.load>0:
                sheet.write_formula(f'K{r}',f'=$B$5+J{r}/($B$7*D{r})',amount,.25+(a.cost-z.cost)/z.load)
    sheet.conditional_format('J10:J30',dict(type='cell',criteria='<',value=0,format=fmt(font_color='#AB4616')))
    sheet.merge_range('A32:K32','¹ 仅统计送人工的图若按原阈值自动判读时的错误，以全部到达图数为分母。所有比率均为五次均值。',note)
    sheet.merge_range('A33:K33','临界价按相同面板的自动单约束计算。固定 0.5 与无约束经济规则是未承诺达标的对照。',note)
    sheet.merge_range('A34:K34','表中自动漏标率不含人工残余错误。改变复核纠错比例只影响成本，不产生新的统计保证。',note)
    raw.write_row(0,0,['样本','方法','种子','漏标率','复核率','自动漏报/图','自动误报/图','送审前漏报/图','送审前误报/图','原成本/图','任一超限'],bar)
    raw.freeze_panes(1,2)
    for i,row in enumerate(m[m.method.isin(methods)].itertuples(),1):
        raw.write_row(i,0,[row.panel,labels[methods.index(row.method)],row.seed,row.risk,row.load,row.fn,row.fp,row.recover,row.clear,row.cost,int(row.over)])
    raw.autofilter(0,0,i,10)
    raw.set_column(3,9,17,dec)
wb=load_workbook(out/'Reprice.xlsx',data_only=True)
for r in range(10,31):
    w=wb.worksheets[0]
    assert abs(w[f'I{r}'].value-1000*(10*w[f'E{r}'].value+w[f'F{r}'].value+.25*w[f'D{r}'].value))<1e-8
print('Cost cells verified.')
