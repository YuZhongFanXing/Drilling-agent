"""Conservative domain correction; accepts canonical terms, never reference answers."""
import re
from pypinyin import lazy_pinyin, Style
from rapidfuzz.fuzz import ratio

class DomainCorrector:
    def __init__(self, terms, threshold=1.0, margin=.08, min_chars=3):
        self.terms=sorted(set(t.strip() for t in terms if t.strip()),key=lambda t:(-len(t),t))
        self.threshold=threshold; self.margin=margin; self.min_chars=min_chars
        self.pinyin={t:self.key(t) for t in self.terms}
    @staticmethod
    def key(s):return ' '.join(lazy_pinyin(s,style=Style.NORMAL))
    def correct(self,text):
        protected=set()
        for term in self.terms:
            for m in re.finditer(re.escape(term),text):protected.update(range(m.start(),m.end()))
        candidates=[]
        for run in re.finditer(r'[\u4e00-\u9fff]+',text):
            for start in range(run.start(),run.end()):
                for length in sorted(set(map(len,self.terms))):
                    end=start+length
                    if length<self.min_chars or end>run.end() or any(i in protected for i in range(start,end)):continue
                    source=text[start:end]; key=self.key(source)
                    ranked=sorted(((ratio(key,self.pinyin[t])/100,t) for t in self.terms if len(t)==length),reverse=True)
                    if not ranked:continue
                    score,target=ranked[0];second=ranked[1][0] if len(ranked)>1 else 0
                    if score>=self.threshold and score-second>=self.margin:
                        candidates.append({'start':start,'end':end,'source':source,'target':target,'score':score,'margin':score-second})
        selected=[];occupied=set()
        for c in sorted(candidates,key=lambda c:(c['score'],len(c['target'])),reverse=True):
            if any(i in occupied for i in range(c['start'],c['end'])):continue
            selected.append(c);occupied.update(range(c['start'],c['end']))
        result=text
        for c in sorted(selected,key=lambda c:c['start'],reverse=True):result=result[:c['start']]+c['target']+result[c['end']:]
        return result,sorted(selected,key=lambda c:c['start'])
