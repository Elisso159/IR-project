import os

from dotenv import load_dotenv
from elasticsearch import Elasticsearch, helpers
from sentence_transformers import SentenceTransformer 
from query_transformation import QueryTransformation, QueryExpansion, QueryContruction
from reranking import Reranker

from pathlib import Path
import json

load_dotenv()

class Retriever:	
	def __init__(self):
		self.index=os.getenv("INVERTED_FILE_INDEX_2", "cystic_fibrosis_2")
		self.password=os.getenv("ELASTIC_PASSWORD","")
		self.url=os.getenv("ELASTIC_URL", "http://localhost:9200")
		self.user=os.getenv("ELASTIC_USER", "elastic")
		self.model="BAAI/bge-small-en-v1.5"
		self.es=Elasticsearch(self.url, basic_auth=(self.user, self.password))
		self.st_model=SentenceTransformer(self.model, device="cpu")

		self.N=5
		self.topK=3
		self.rff_k=50

	def rrf(self,bm25_res, knn_res):
		scores={}
		docs={}
		bm25_score={}
		knn_score={}

		for rank, hit in enumerate(bm25_res):
			doc_id=hit["_id"]
			docs[doc_id]=hit["_source"]
			bm25_score[doc_id]=hit.get("_score")
			scores[doc_id]=scores.get(doc_id, 0.0)+1.0/(self.rff_k+rank)

		for rank, hit in enumerate(knn_res):
			doc_id=hit["_id"]
			docs[doc_id]=hit["_source"]
			knn_score[doc_id]=hit.get("_score")
			scores[doc_id]=scores.get(doc_id, 0.0)+1.0/(self.rff_k+rank)

		topk_docs=sorted(scores.keys(), key=lambda d: scores[d], reverse=True)[:self.topK]

		merged = []
		for doc_id in topk_docs:
			merged.append({"rrf_score": scores[doc_id],"bm25_score": bm25_score.get(doc_id),"knn_score": knn_score.get(doc_id), **docs[doc_id],})
		return merged


	def  hybrid_ir(self, q):
		fields=["pn", "rn", "an", "au", "ti", "so", "mj", "mn", "ab_ex", "rf", "ct"]

		#Sparce Retrieval
		results_bm25=self.es.search(index=self.index, size=self.N, _source=fields, query={"multi_match":{"query":q,"fields":["ti^2", "ab_ex", "mj", "mn", "au"],}},)

		#Dense Retrieval
		q_embedding=self.st_model.encode(q, normalize_embeddings=True).tolist()
		results_knn=self.es.search(index=self.index, size=self.N, _source=fields, knn={"field":"embedding", "query_vector":q_embedding, "k":self.N, "num_candidates":self.N*2,},)

		#RRF
		rrf_results=self.rrf(results_bm25["hits"]["hits"], results_knn["hits"]["hits"])

		#print(rrf_results)
		return rrf_results

	def pre_retrieval(self, query):
		qc= QueryContruction(query)
		qe=QueryExpansion(query)
		qt=QueryTransformation(query)

		qt.model=self.st_model  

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
			aggregated_results.extend(self.hybrid_ir(sub_query))

		return query, aggregated_results

	

	def start_retrieval(self, question):
		try:
			query, results = self.pre_retrieval(question)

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
				docs = results[:self.topK]
			else:
				docs= reranked_docs
			
			print("Writing ranked_docs.json with", len(docs), "docs")
			ranked_docs_file = Path("ranked_docs.json") 
			with ranked_docs_file.open("w", encoding="utf-8") as f:
				json.dump({"query": query, "docs": docs}, f, ensure_ascii=False, indent=2)

		
			with ranked_docs_file.open("w", encoding="utf-8") as f:
				json.dump({"query":query, "docs":docs}, f, ensure_ascii=False, indent=2)

		except Exception as e:
			print("Σφάλμα:",e)

		finally:
			if self.es is not None:
				self.es.close()
