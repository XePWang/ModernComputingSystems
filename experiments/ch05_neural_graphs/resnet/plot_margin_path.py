"""Produce the margin and slope panels from 129 measured values on each path."""
import json
from pathlib import Path
import sys

def render(data):
    out=[r'\begin{tikzpicture}[x=1cm,y=1cm,font=\small,>=stealth]']
    for j,(p,title) in enumerate(zip(data,['嘴角','白毛'])):
        out.append(r'\begin{scope}[xshift='+str(7.1*j)+'cm]')
        out.append(r'\node at (2.8,3.29){'+title+'};')
        for column,lo,hi,base,ticks,name in [(1,1.6,4.4,0,[2,3,4],r'm'),(2,-8,4,-3.8,[-8,-4,0,4],r"m'")]:
            def y(v):return base+2.7*(v-lo)/(hi-lo)
            for v in ticks:
                out.append(r'\draw[ink!28] (0,%f) node[left,ink]{\footnotesize$%s$}--(5.6,%f);'%(y(v),v,y(v)))
            out.append(r'\draw[->] (0,%f)--(0,%f)node[left]{$%s$};'%(base,base+2.9,name))
            out.append(r'\draw[->] (0,%f)--(5.87,%f)node[right]{$t$};'%(base,base))
            for t,lab in [(0,'0'),(.5,'1/2'),(1,'1')]:
                out.append(r'\draw (%f,%f)--++(0,-.09)node[below]{\footnotesize$%s$};'%(t*5.6,base,lab))
            if column==2:out.append(r'\draw[dashed] (0,%f)--(5.6,%f);'%(y(0),y(0)))
            pts=' '.join('(%.6f,%.6f)'%(row[0]*5.6,y(row[column])) for row in p['samples'])
            out.append(r'\draw['+('teal,thick' if column==1 else 'copper,semithick')+'] plot coordinates {'+pts+'};')
        out.append(r'\end{scope}')
    return '\n'.join(out+[r'\end{tikzpicture}'])+'\n'

if __name__=='__main__':
    data=json.loads(Path(__file__).with_name('margin_path-observed.json').read_text())
    print(render(data),end='')