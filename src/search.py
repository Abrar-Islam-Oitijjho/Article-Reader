import argparse
import os
import faiss
import pickle
from sentence_transformers import SentenceTransformer
import numpy as np
import json

def build_index(regions_json_path, index_out="index/faiss_index.pkl", model_name=None):
    os.makedirs(os.path.dirname(index_out), exist_ok=True)
    with open(regions_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    texts = []
    meta = []
    for page, regions in data.items():
        for r in regions:
            txt = r.get('text','')
            if not txt.strip():
                continue
            texts.append(txt)
            meta.append({'page': page, 'bbox': r.get('bbox'), 'region_id': r.get('region_id')})
    if model_name is None:
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, show_progress_bar=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings).astype('float32'))
    # save
    with open(index_out, 'wb') as f:
        pickle.dump({'index': index, 'meta': meta, 'texts': texts, 'model_name': model_name}, f)
    print("Saved index to", index_out)

def search_index(index_path, query, k=5):
    with open(index_path, 'rb') as f:
        d = pickle.load(f)
    index = d['index']
    meta = d['meta']
    texts = d['texts']
    model = SentenceTransformer(d.get('model_name','sentence-transformers/all-MiniLM-L6-v2'))
    q_emb = model.encode([query])
    D, I = index.search(q_emb.astype('float32'), k)
    results = []
    for dist, idx in zip(D[0], I[0]):
        results.append({'score': float(dist), 'meta': meta[idx], 'text': texts[idx]})
    print(json.dumps(results, indent=2))
    return results

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--build', action='store_true')
    p.add_argument('--regions', type=str, help='regions json path for building index')
    p.add_argument('--index_path', type=str, default='index/faiss_index.pkl')
    p.add_argument('--query', type=str, help='query to search')
    args = p.parse_args()
    if args.build:
        build_index(args.regions, index_out=args.index_path)
    elif args.query:
        search_index(args.index_path, args.query)
    else:
        print('Provide --build with --regions or --query to search.')
