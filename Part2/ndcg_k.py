import numpy as np
import os

from dotenv import load_dotenv

from bm25 import OkapiBM25
from vsm import VSM
from text_proc import TextProcessing
from elasticsearch import Elasticsearch, helpers

from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from gowpy.feature_extraction.gow import TwidfVectorizer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


load_dotenv()

class NDCG:
    def __init__(self, k, user_query):
        self.k = k
        self.password =os.getenv("ELASTIC_PASSWORD","")
        self.inverted_file_index=os.getenv("INVERTED_FILE_INDEX", "my_inverted_index")
        self.docs_index=os.getenv("DOCS_INDEX","cystic_fibrosis")
        self.query_index = os.getenv("QUERY_INDEX", "query_index")
        self.url=os.getenv("ELASTIC_URL", "http://localhost:9200")
        self.user=os.getenv("ELASTIC_USER", "elastic")

        self.user_query = user_query


    def dcg(self, scores):
        dcg = 0.0
        for i, score in enumerate(scores[:self.k]):
            dcg += score/np.log2(i+2) 
        return dcg

    def idcg(self, scores):
        idcg = 0.0
        ideal_scores = sorted(scores, reverse=True)
        for i, score in enumerate(ideal_scores[: self.k]):
            idcg += score / np.log2(i + 2)
        return idcg

    def ndcg(self, ranked_scores, all_ideal_scores):
        dcg_value = self.dcg(ranked_scores)
        idcg_value = self.idcg(all_ideal_scores)

        if idcg_value == 0:
            return 0.0

        return dcg_value / idcg_value


    def get_scores_okapi_bm25(self):
        q = TextProcessing()
        query_tokens = q.get_query_user(self.user_query)
        okapibm25 = OkapiBM25(2.0, 0.4, 0.2)
        okapibm25.get_statistics()
        bm25_results = okapibm25.search(query_tokens)

        return bm25_results

    def evaluate_bm25(self):
        query_text, ground_truth = self.get_verified_ranking()
        
        if not ground_truth:
            return 0.0
        bm25_results = self.get_scores_okapi_bm25()

        if not bm25_results:
            return 0.0

        ranked = [ground_truth.get(str(int(doc_id)), 0) for doc_id, _ in bm25_results]
        return self.ndcg(ranked, list(ground_truth.values()))

    def get_scores_vsm(self):
        q = TextProcessing()
        query_tokens = q.get_query_user(self.user_query)
        vsm_t = VSM()
        vsm_t.get_statistics()
        vsm_results = vsm_t.search(query_tokens)

        return vsm_results


    def evaluate_vsm(self):
        _, ground_truth = self.get_verified_ranking()
        if not ground_truth:
            return 0.0

        vsm_results = self.get_scores_vsm()

        ranked = [ground_truth.get(str(int(doc_id)), 0) for doc_id, _ in vsm_results]

        return self.ndcg(ranked, list(ground_truth.values()))


    def get_verified_ranking(self):
        es = None
        try:
            es = Elasticsearch(self.url, basic_auth=(self.user, self.password))
            clean_query = str(self.user_query).strip()

            res = es.search(index=self.query_index, query={"match": {"qu": clean_query}},size=1)

            hits = res["hits"]["hits"]
            if not hits:
                print("Δεν βρέθηκε αντίστοιχη ερώτηση στη βάση.")
                return "", {}

            source = hits[0]["_source"]
            query_text = source.get("qu", "")
            rd_list = source.get("rd", [])

            relevance_dict = {}
            for item in rd_list:
                doc_id = str(int(item["doc_id"]))
                if len(item["scores"]) >= 3:
                    relevance_dict[doc_id] = item["scores"][2]

            return query_text, relevance_dict

        except Exception as e:
            print("Σφάλμα:", e)
            return "", {}

        finally:
            if es:
                es.close()

    @staticmethod
    def get_all_queries_from_index():
        es = None
        queries_list = []
        password =os.getenv("ELASTIC_PASSWORD","")
        query_index = os.getenv("QUERY_INDEX", "query_index")
        url=os.getenv("ELASTIC_URL", "http://localhost:9200")
        user=os.getenv("ELASTIC_USER", "elastic")

        try:
            es = Elasticsearch(url, basic_auth=(user,password))
            response = es.search(
                index=query_index,
                query={"match_all": {}},
                size=100
            )
            for hit in response["hits"]["hits"]:
                source = hit["_source"]
                queries_list.append({
                    "qn": source.get("qn"),
                    "qu": source.get("qu")
                })
        except Exception as e:
            print("Σφάλμα ανάγνωσης από το index:", e)
        finally:
            if es:
                es.close()
        return queries_list

    def get_docs_from_elastic(self):
        es = None
        try:
            es = Elasticsearch(self.url, basic_auth=(self.user, self.password))
            response = es.search(
                index=self.docs_index, 
                query={"match_all": {}}, 
                size=1239
            )
            hits = response["hits"]["hits"]

            if not hits:
                return [], []  

            corpus_texts = []
            doc_ids = []

            for hit in hits:
                doc_id = hit["_id"]
                source = hit["_source"]
                text = (source.get("ti", "") or "") + " " + (source.get("ab_ex", "") or "")
                
                doc_ids.append(str(doc_id))
                corpus_texts.append(text) 

            return doc_ids, corpus_texts

        except Exception as e:
            print("Σφάλμα στην ανάκτηση από Elasticsearch:", e)
            return [], []
        finally:
            if es:
                es.close()


    def evaluate_library_BM25(self):
        _, ground_truth = self.get_verified_ranking()

        if not ground_truth:
            return 0.0
            
        q = TextProcessing()
        query_tokens = q.get_query_user(self.user_query)
        if not query_tokens:
            return 0.0

        doc_ids, corpus_texts = self.get_docs_from_elastic()

        if not doc_ids:
            return 0.0

        corpus_docs = [q.get_query_user(text) for text in corpus_texts]

        bm25 = BM25Okapi(corpus_docs)
        doc_scores = bm25.get_scores(query_tokens)

        results = list(zip(doc_ids, doc_scores))
        sorted_results = sorted(results, key=lambda x: x[1], reverse=True)[:self.k]
        ranked = [ground_truth.get(str(int(doc_id)), 0) for doc_id, _ in sorted_results]
        
        return self.ndcg(ranked, list(ground_truth.values()))

        


    def evaluate_library_vsm(self):
        _, ground_truth = self.get_verified_ranking()

        if not ground_truth:
            return 0.0

        doc_ids, corpus_texts = self.get_docs_from_elastic()

        if not doc_ids:
            return 0.0

        documents_to_vectorize = corpus_texts + [self.user_query]
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(documents_to_vectorize)

        query_vector=tfidf_matrix[-1]
        doc_vectors=tfidf_matrix[:-1]

        scores = cosine_similarity(query_vector, doc_vectors).flatten()


        results = list(zip(doc_ids, scores))
        sorted_results = sorted(results, key=lambda x: x[1], reverse=True)[:self.k]
        ranked = [ground_truth.get(str(int(doc_id)), 0) for doc_id, _ in sorted_results]
        
        return self.ndcg(ranked, list(ground_truth.values()))


    def evaluate_word_of_graphs(self):
        _, ground_truth = self.get_verified_ranking()

        if not ground_truth:
            return 0.0

        doc_ids, corpus_texts = self.get_docs_from_elastic()

        if not doc_ids:
            return 0.0

        documents_to_vectorize = corpus_texts + [self.user_query]
        vectorizer = TwidfVectorizer(window_size=4, directed=False)
        gow_matrix = vectorizer.fit_transform(documents_to_vectorize)

        query_vector=gow_matrix[-1]
        doc_vectors=gow_matrix[:-1]


        scores = cosine_similarity(query_vector, doc_vectors).flatten()


        results = list(zip(doc_ids, scores))
        sorted_results = sorted(results, key=lambda x: x[1], reverse=True)[:self.k]
        ranked = [ground_truth.get(str(int(doc_id)), 0) for doc_id, _ in sorted_results]
        
        return self.ndcg(ranked, list(ground_truth.values()))


    def evaluate_contexual_embeddings(self):
        _, ground_truth = self.get_verified_ranking()

        if not ground_truth:
            return 0.0

        doc_ids, corpus_texts = self.get_docs_from_elastic()

        if not doc_ids:
            return 0.0

        model = SentenceTransformer('sentence-transformers/msmarco-MiniLM-L6-v3')
        doc_embeddings=model.encode(corpus_texts,show_progress_bar=False)
        query_embending=model.encode([self.user_query], show_progress_bar=False)
        scores=cosine_similarity(query_embending,doc_embeddings).flatten()
        results=list(zip(doc_ids, scores))
        sorted_results= sorted(results,key=lambda x: x[1], reverse=True)[:self.k]
        ranked = [ground_truth.get(str(int(doc_id)), 0) if ground_truth.get(str(int(doc_id)), 0) is not None else 0 for doc_id, _ in sorted_results]

        return self.ndcg(ranked, list(ground_truth.values()))


        

if __name__ == "__main__":
    try:
        print("Results of NDCG@15 ανά ερώτημα από την συλλογή\n")
        
        all_queries = NDCG.get_all_queries_from_index()
    
        total_bm25_custom=[]
        total_bm25_library=[]
        total_vsm_custom=[]
        total_vsm_library=[]
        total_gowpy=[]
        total_cont_emb=[]
    
        for q_item in all_queries:
            qn = q_item["qn"]
            query_text = q_item["qu"]

            if not query_text:
                continue

            print(f"QN: {qn} => {query_text}")

            evaluator_ndcg = NDCG(k=15, user_query=query_text)

            score_bm25_custom = evaluator_ndcg.evaluate_bm25()
            score_bm25_library = evaluator_ndcg.evaluate_library_BM25()
            score_vsm_custom= evaluator_ndcg.evaluate_vsm()
            score_vsm_library=evaluator_ndcg.evaluate_library_vsm()
            score_gowpy=evaluator_ndcg.evaluate_word_of_graphs()
            score_cont_emb=evaluator_ndcg.evaluate_contexual_embeddings()

            total_bm25_custom.append(score_bm25_custom)
            total_bm25_library.append(score_bm25_library)
            total_vsm_custom.append(score_vsm_custom)
            total_vsm_library.append(score_vsm_library)
            total_gowpy.append(score_gowpy)
            total_cont_emb.append(score_cont_emb)

            print(f"Custom BM25: {score_bm25_custom:.4f} | Library BM25: {score_bm25_library:.4f}") 
            print(f"Custom VSM: {score_vsm_custom:.4f} | Library VSM: {score_vsm_library:.4f}")
            print(f"Graph of Words:{score_gowpy:.4f}")
            print(f"Contexual Embeddings:{score_cont_emb:.4f}\n")


        # Τελικοί μέσοι όροι (Mean NDCG@15)
        if total_bm25_custom:
            print("\nMean NDCG@15")
            print(f"Mean Custom BM25: {np.mean(total_bm25_custom):.4f}")
            print(f"Mean Library BM25: {np.mean(total_bm25_library):.4f}")
            print(f"Mean Custom VSM: {np.mean(total_vsm_custom):.4f}")
            print(f"Mean Library VSM: {np.mean(total_vsm_library):.4f}")
            print(f"Mean Gowpy: {np.mean(total_gowpy):.4f}")
            print(f"Mean Contexual Embeddings: {np.mean(total_cont_emb):.4f}")

    except KeyboardInterrupt:
        print("\nΈξοδος...")






        



