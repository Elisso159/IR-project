from elasticsearch import Elasticsearch, helpers
from sentence_transformers import SentenceTransformer 
from reranking import Reranker

password="******"
index="cystic_fibrosis_2"
model="BAAI/bge-small-en-v1.5"

N=10
topK=5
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



try:	
	es=Elasticsearch("http://localhost:9200", basic_auth=("elastic", password))
	st_model=SentenceTransformer(model, device="cpu")

	query=input("Give a query:")
	results=hybrid_ir(es, st_model, query)

	print("Before Reranking:")
	for i, doc in enumerate(results, start=1):
		bm25_val = f"{doc['bm25_score']:.4f}" if doc["bm25_score"] is not None else "Not in top 10"
		knn_val = f"{doc['knn_score']:.4f}" if doc["knn_score"] is not None else "Not in top 10"
		print(f"{i}. rn={doc.get('rn')} -> RRF={doc['rrf_score']:.4f} |"f"BM25={bm25_val} | kNN={knn_val}")

	print("\nAfter Reranking:")
	rerank = Reranker()
	reranked_docs= rerank.select(query=query, docs=results, topK=4, min_score=-1.0)
	for i, doc in enumerate(results, start=1):
		bm25_val = f"{doc['bm25_score']:.4f}" if doc["bm25_score"] is not None else "Not in top 10"
		knn_val = f"{doc['knn_score']:.4f}" if doc["knn_score"] is not None else "Not in top 10"
		print(f"{i}. rn={doc.get('rn')} -> RRF={doc['rrf_score']:.4f} |"f"BM25={bm25_val} | kNN={knn_val}")


except Exception as e:
	print("Σφάλμα:",e)

finally:
	es.close()
