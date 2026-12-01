"""Static KARMA: per-post metrics from raw result JSONs (same procedure as
implicit-KG-exploration/BERT_evaluation.py + create_dataset_eval.py).
usage: python evaluate_static.py STATIC_DIR OUT_DIR [--sbert]
(STATIC_DIR = KARMA_camera ready/static, or the implicit-KG-exploration repo)"""
import sys, json, ast, glob, os
import pandas as pd, numpy as np
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
repo, out = sys.argv[1], sys.argv[2]; USE_SBERT = '--sbert' in sys.argv
os.makedirs(out, exist_ok=True)
DATA = f'{repo}/data'   # static/data/paper_subsection.csv: the evaluated subset and its references
RES = f'{repo}/results_final' if glob.glob(f'{repo}/results_final/implicit_results_*.json') else f'{repo}/results' if glob.glob(f'{repo}/results/implicit_results_*.json') else f'{repo}/result'
ref = pd.concat([pd.read_csv(f'{DATA}/{f}.csv', usecols=['unique_id','text_implied','lingua'])
                 for f in ['paper_subsection']]).drop_duplicates('unique_id').set_index('unique_id')
sm = SmoothingFunction().method4; rs = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
if USE_SBERT:
    from sentence_transformers import SentenceTransformer, util
    st = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
def refs_of(s):
    try: r = ast.literal_eval(s)
    except Exception: r = []
    return [x for x in r if isinstance(x, str) and x.strip()]
def bleu(c, R): return float(np.mean([sentence_bleu([r.split()], c.split(), smoothing_function=sm) for r in R])) if c and R else 0.0
def rouge(c, R): return float(np.mean([rs.score(r, c)['rougeL'].fmeasure for r in R])) if c and R else 0.0
def sbert(c, R):
    if not c or not R: return 0.0
    return float(util.cos_sim(st.encode(c, convert_to_tensor=True), st.encode(R, convert_to_tensor=True)).mean())
def pick(steps, mode):
    s = {int(x['step']): x for x in steps if str(x.get('step','')).lstrip('-').isdigit()}
    if 0 not in s: return None
    b = float(s[0]['confidence']); cand = [(k, float(v['confidence'])) for k, v in s.items() if k]
    if not cand: return 0, s
    m = max(c for _, c in cand)
    if m < b: return 0, s
    ks = [k for k, c in cand if c == m]
    return (max(ks) if mode == 'max' else min(ks)), s
rows = []
for f in sorted(glob.glob(f'{RES}/implicit_results_*.json')):
    model = os.path.basename(f)[len('implicit_results_'):-5]
    for it in json.load(open(f, encoding='utf-8')):
        uid = str(it['id'])
        if uid not in ref.index: continue
        r = ref.loc[uid]; R = refs_of(r.text_implied)
        pm = pick(it['steps'], 'max'); pn = pick(it['steps'], 'min')
        if pm is None: continue
        texts = {'base': pm[1][0]['explanation'], 'max': pm[1][pm[0]]['explanation'], 'min': pn[1][pn[0]]['explanation']}
        row = dict(model=model, id=uid, lang=r.lingua, n_steps=len(pm[1]) - 1, step_max=pm[0], step_min=pn[0])
        for v, t in texts.items():
            row[f'bleu_{v}'] = bleu(t, R); row[f'rouge_{v}'] = rouge(t, R)
            if USE_SBERT: row[f'sbert_{v}'] = sbert(t, R)
        rows.append(row)
df = pd.DataFrame(rows); df.to_csv(f'{out}/static_per_post.csv', index=False)
mets = [m for m in ['sbert', 'bleu', 'rouge'] if f'{m}_base' in df]
agg = df.groupby(['model', 'lang']).agg(N=('id', 'count'), **{f'{m}_{v}': (f'{m}_{v}', 'mean') for m in mets for v in ['base','max','min']}).round(3)
agg.to_csv(f'{out}/static_summary.csv'); print(agg.to_string())
