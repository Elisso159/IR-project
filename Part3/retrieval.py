from elasticsearch import Elasticsearch, helpers
from sentence_transformers import SentenceTransformer 
from query_transformation import QueryTransformation, QueryExpansion, QueryContruction
from reranking import Reranker

from pathlib import Path
import json

import subprocess

password="*********"
index="cystic_fibrosis_2"
model="BAAI/bge-small-en-v1.5"

N=5
topK=3
rff_k=50

def rrf(bm25_res, knn_res):
	scores={}
	docs={}
	bm25_score={}
	knn_score={}

	for rank, hit in enumerate(bm25_res):
		doc_id=hit["_id"]
		docs[doc_id]=hit["_source"]
		bm25_score[doc_id]=hit.get("_score")
		scores[doc_id]=scores.get(doc_id, 0.0)+1.0/(rff_k+rank)

	for rank, hit in enumerate(knn_res):
		doc_id=hit["_id"]
		docs[doc_id]=hit["_source"]
		knn_score[doc_id]=hit.get("_score")
		scores[doc_id]=scores.get(doc_id, 0.0)+1.0/(rff_k+rank)

	topk_docs=sorted(scores.keys(), key=lambda d: scores[d], reverse=True)[:topK]

	merged = []
	for doc_id in topk_docs:
		merged.append({"rrf_score": scores[doc_id],"bm25_score": bm25_score.get(doc_id),"knn_score": knn_score.get(doc_id), **docs[doc_id],})
	return merged


def  hybrid_ir(es, model, q):
	fields=["pn", "rn", "an", "au", "ti", "so", "mj", "mn", "ab_ex", "rf", "ct"]

	#Sparce Retrieval
	results_bm25=es.search(index=index, size=N, _source=fields, query={"multi_match":{"query":q,"fields":["ti^2", "ab_ex", "mj", "mn", "au"],}},)

	#Dense Retrieval
	q_embedding=model.encode(q, normalize_embeddings=True).tolist()
	results_knn=es.search(index=index, size=N, _source=fields, knn={"field":"embedding", "query_vector":q_embedding, "k":N, "num_candidates":N*2,},)

	#RRF
	rrf_results=rrf(results_bm25["hits"]["hits"], results_knn["hits"]["hits"])

	#print(rrf_results)
	return rrf_results

def pre_retrieval(es, model):
	query=input("Give a query:")
	qc= QueryContruction(query)
	qe=QueryExpansion(query)
	qt=QueryTransformation(query)

	qt.model=model  

	hyp_doc=None
	hyp_queries=None
	synonyms=[]
	variations=[]
	keywords=[]
	subtopics=[]
	filters={}


	candidate_queries=[query]
	if keywords:
		candidate_queries.append(qc.construct_keyword_query(keywords))
	if subtopics:
		candidate_queries.extend(qc.construct_queries(subtopics))
	if synonyms:
		candidate_queries.extend(qe.get_synonym(synonyms))
	if variations:
		candidate_queries.extend(qe.get_query_variations(variations))
	filter=qc.construct_metadata_filter(filters)


	aggregated_results=[]

	for sub_query in candidate_queries:
		aggregated_results.extend(hybrid_ir(es,model,sub_query))

	return query, aggregated_results


try:	
	subprocess.run(["sudo","systemctl", "start", "elasticsearch"], check=False)
	es=Elasticsearch("http://localhost:9200", basic_auth=("elastic", password))
	st_model=SentenceTransformer(model, device="cpu")

	query, results = pre_retrieval(es, st_model)

	print("Before Reranking:")
	for i, doc in enumerate(results, start=1):
		bm25_val = f"{doc['bm25_score']:.4f}" if doc["bm25_score"] is not None else "Not in top 10"
		knn_val = f"{doc['knn_score']:.4f}" if doc["knn_score"] is not None else "Not in top 10"
		print(f"{i}. rn={doc.get('rn')} -> RRF={doc['rrf_score']:.4f} |"f"BM25={bm25_val} | kNN={knn_val}")

	print("\nAfter Reranking:")
	rerank = Reranker()
	reranked_docs= rerank.select(query=query, docs=results, topK=3, min_score=-1.0)
	for i, doc in enumerate(reranked_docs, start=1):
		bm25_val = f"{doc['bm25_score']:.4f}" if doc["bm25_score"] is not None else "Not in top 10"
		knn_val = f"{doc['knn_score']:.4f}" if doc["knn_score"] is not None else "Not in top 10"
		print(f"{i}. rn={doc.get('rn')} -> RRF={doc['rrf_score']:.4f} |"f"BM25={bm25_val} | kNN={knn_val}")

	if not reranked_docs:
		docs = results[:topK]
	else:
		docs= reranked_docs

	ranked_docs_file=Path("ranked_docs.json")

	with ranked_docs_file.open("w", encoding="utf-8") as f:
		json.dump({"query":query, "docs":docs}, f, ensure_ascii=False, indent=2)

except Exception as e:
	print("Σφάλμα:",e)

finally:
	es.close()
	subprocess.run(["sudo","systemctl", "stop", "elasticsearch"], check=False)
