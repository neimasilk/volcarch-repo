"""Amendment A1 (README, 2026-12-22): how well the text-only strong-sign stratum separates documents with radiometric
dates (E225 pilot), and the simulated behaviour of 60-120 documents drawn from it. Reads local texts (git-ignored)."""
import csv,json,re,collections,random
from pathlib import Path
R=Path(__file__).resolve().parents[2]; T=R/'data/raw/e225_corpus/text_e237'; P=R/'experiments/E225_gray_literature_mining/results'
rd=lambda f:list(csv.DictReader(open(P/f,encoding='utf-8')))
# strong signal = something only a laboratory date (or a table of them) normally prints; no model output is used
LAB=r"(?:Wk|Beta|ANU|ANUA|OZ[A-Z]?|NZA|SANU|GrN|GrA|Poz|UGa|BGS|IAEA|SUA|KIA|UCIAMS|D-AMS|PLD|SNU|TKa|CAMS|Ua|OxA|IAAA|UBA|GX|NTU|P3G|ARP)\s*[-–]?\s*\d{3,6}"
STRONG=re.compile(r"\d[\d.,]*\s*(?:±|\+/-|\+-|\+\s?-)\s*\d+\s*(?:cal\.?\s*)?(?:B\.?\s?P|BP|tahun|years|yrs|ka|SM|BC|AD)|\b"+LAB+r"|radio\s*karbon|radiocarbon|\bC-?\s?14\b|\b14\s?C\b|karbon\s*14|\bcal\.?\s?BP\b|termoluminesen|thermolumin|\bOSL\b|luminescence",re.I)
strat={}; 
for p in T.glob('*.json'):
    try: pg=json.loads(p.read_text(encoding='utf-8'))['pages']
    except Exception: continue
    if sum(map(len,pg))<1000: continue
    strat[p.stem+'.pdf']=int(any(STRONG.search(t) for t in pg))
print('readable so far',len(strat),'strong',sum(strat.values()))
rx=re.compile(r'c-?14|14c|radio|ams|osl|\btl\b|thermo|termo|lumin|u-series|uran',re.I)
per=collections.Counter(r['doc']+'.pdf' for r in rd('e225_records.csv') if r['verified']=='1' and rx.search(r['method'] or ''))
files={}
for r in rd('download_log.csv'):
    if r['file'] in strat: files.setdefault(r['file'],r['arm'])
for arm in 'AB':
    d=[f for f,a in files.items() if a==arm]; s=[f for f in d if strat[f]]
    print('arm',arm,'docs',len(d),'strong',len(s),'strong with dates',sum(per[f]>0 for f in s),'weak with dates',sum(per[f]>0 for f in d if not strat[f]),'records strong/weak',sum(per[f] for f in s),sum(per[f] for f in d if not strat[f]))
s=[per[f] for f in files if strat[f] and files[f]=='A']; rng=random.Random(2)
for n in(40,60,80):
    x=sorted(sum(rng.choice(s) for _ in range(n)) for _ in range(4000)); y=sorted(sum(rng.choice(s)>0 for _ in range(n)) for _ in range(4000))
    print(n,'strong docs -> dates 5/50/95%',x[200],x[2000],x[3800],'| dated docs',y[200],y[2000],y[3800])
def test(n,true,B=4000):
    ob=[]
    for _ in range(B):
        ks=[rng.choice(s) for _ in range(n)]; N=sum(ks); f=0
        for k in ks:
            if k: p=rng.betavariate(true*3,(1-true)*3); f+=sum(rng.random()<p for _ in range(k))
        if N: ob.append(f/N)
    ob.sort(); return round(ob[len(ob)//20],2),round(ob[-len(ob)//20],2),round(sum(o>=.8 for o in ob)/len(ob),2)
for n in(60,80,100,120):
    print(n,{t:test(n,t) for t in(.9,.8,.65,.5)})
