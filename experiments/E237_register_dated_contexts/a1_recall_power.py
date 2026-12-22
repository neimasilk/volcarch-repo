"""Amendment A1 (README, 2026-12-22): what a recall sample of 60 random readable documents can tell, simulated from the
E225 pilot (its random arm A). Re-run: python -X utf8 a1_recall_power.py"""
# What can a recall sample of 60 random readable documents tell us? Uses the E225 pilot (arm A = random) as the world.
import csv,re,random,collections
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'E225_gray_literature_mining/results'
rd=lambda f:list(csv.DictReader(open(R/f,encoding='utf-8')))
arms=rd('pilot_arms.csv'); dl=rd('download_log.csv'); txt={r['file']:r for r in rd('text_log.csv')}; rec=rd('e225_records.csv')
pat=re.compile(r'\b(cover|sampul|front matter|back matter|preface|prakata|appendix|lampiran)\b',re.I)
A={r['frame_row']:r for r in arms if r['arm']=='A'}
print('arm A',len(A),'non-article titles',sum(bool(pat.search(r['title'])) for r in A.values()))
fa=[r for r in dl if r['arm']=='A']
read=[r['file'] for r in fa if r['file'] and txt.get(r['file'],{}).get('readable') in('1','True','yes')]
if not read: print(collections.Counter(t['readable'] for t in txt.values()))
print('arm A readable',len(read),'of which non-article',sum(bool(pat.search(A[r['frame_row']]['title'])) for r in fa if r['file'] in set(read)))
unread=[r for r in fa if r['file'] not in set(read)]
print('arm A unreadable/no pdf',len(unread),'non-article',sum(bool(pat.search(A[r['frame_row']]['title'])) for r in unread))
rx=re.compile(r'c-?14|14c|radio|ams|osl|\btl\b|thermo|termo|lumin|u-series|uran',re.I)
per=collections.Counter()
for r in rec:
    if r['doc']+'.pdf' in set(read) and rx.search(r['method'] or '') and r['verified'] in('1','True','yes'): per[r['doc']+'.pdf']+=1
if not per:
    print(collections.Counter(r['verified'] for r in rec).most_common(4), collections.Counter(r['method'] for r in rec).most_common(12), rec[0]['doc'], read[:2])
print('docs with >=1 radiometric record',len(per),'records',sum(per.values()),'per-doc',sorted(per.values(),reverse=True))
pop=[per.get(d,0) for d in read]; rng=random.Random(1)
def sim(sampler,true,B=4000):
    out=[];nd=[]
    for _ in range(B):
        s=sampler(); N=sum(s); nd.append(N)
        if N==0: out.append(None); continue
        # doc-level heterogeneity: each doc's hit rate ~ Beta with mean true, concentration 3 (misses cluster by document)
        f=0
        for k in s:
            if k: p=rng.betavariate(true*3,(1-true)*3); f+=sum(rng.random()<p for _ in range(k))
        out.append(f/N)
    v=sorted(x for x in out if x is not None); nd.sort()
    return nd[B//20],nd[B//2],nd[-B//20], v[int(.05*len(v))],v[int(.95*len(v))], sum(x>=.8 for x in v)/B, sum(x is None for x in out)/B
dated=[k for k in pop if k]
S0=lambda:[rng.choice(pop) for _ in range(60)]
print('scheme: n dates 5/50/95%, observed recall 5-95%, P(obs>=0.80), P(no dates)')
for t in(.9,.8,.65): print('60 random   true',t,[round(x,2) for x in sim(S0,t)])
for m in(30,40,60):
    S=lambda:[rng.choice(dated) for _ in range(m)]
    for t in(.9,.65): print(f'{m} dated docs true',t,[round(x,2) for x in sim(S,t)])
