import argparse, csv, json, math, random, hashlib
from pathlib import Path
from datetime import datetime, timezone
P=Path(__file__).resolve().parent
def load(n): return json.loads((P/n).read_text())
def predict(model,text):
    score=model['bias']+sum(model['weights'].get(t,0) for t in text.lower().split())
    return 1/(1+math.exp(-max(-60,min(60,score))))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',default='Model_Configuration_Starter.json'); ap.add_argument('--out',default='runs'); args=ap.parse_args()
    configs=json.loads(Path(args.config).read_text()); models=load('base_models.json'); source=P/'Clean_Data_Matrix.csv'
    with source.open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    for mid, model in models.items():
        cfg=configs[mid]; train=[x for x in rows if x['model_id']==mid and x['split']=='train']; val=[x for x in rows if x['model_id']==mid and x['split']=='validation']; labels=model['labels']
        def evaluate():
            return [(x['record_id'],x['label'],labels[int(predict(model,x['text'])>=0.5)]) for x in val]
        start=datetime.now(timezone.utc).isoformat(); before=evaluate(); rng=random.Random(cfg['seed'])
        for epoch in range(cfg['epochs']):
            rng.shuffle(train)
            for x in train:
                error=int(x['label']==labels[1])-predict(model,x['text']); delta=cfg['learning_rate']*error
                for token in x['text'].lower().split():
                    if token in model['weights']: model['weights'][token]+=delta
                model['bias']+=delta
        after=evaluate(); accuracy=sum(a==b for _,a,b in after)/len(after)
        (out/f'{mid}_weights.json').write_text(json.dumps(model,indent=2))
        with (out/f'{mid}_predictions.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['record_id','expected_label','predicted_label']);w.writerows(after)
        log={'model_id':mid,'started_utc':start,'finished_utc':datetime.now(timezone.utc).isoformat(),'config':cfg,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'training_count':len(train),'validation_count':len(val),'baseline_accuracy':sum(a==b for _,a,b in before)/len(before),'accuracy':accuracy,'status':'PASS' if accuracy>=0.9 else 'REVIEW'}
        (out/f'{mid}_execution.json').write_text(json.dumps(log,indent=2));print(json.dumps(log))
if __name__=='__main__': main()
