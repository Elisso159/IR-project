import math
import os

from dotenv import load_dotenv
from elasticsearch import Elasticsearch

load_dotenv()

class OkapiBM25:
    def __init__(self, k1, b, epsilon):
        self.doc_id = "collection_metadata"

        self.password = os.getenv("ELASTIC_PASSWORD","")
        self.index = os.getenv("INVERTED_FILE_INDEX", "my_inverted_index")
        self.url=os.getenv("ELASTIC_URL", "http://localhost:9200")
        self.user=os.getenv("ELASTIC_USER", "elastic")

        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self.doc_length = {}
        self.avg_doc_length = 0.0
        self.total_docs = 0  
        self.idf = {}

    def get_statistics(self):
        es = None
        try: 
            es = Elasticsearch(self.url, basic_auth=(self.user, self.password))
            res = es.get(index=self.index, id=self.doc_id)
            metadata_doc = res["_source"]

            self.total_docs = metadata_doc.get("total_docs", 0)
            self.avg_doc_length = metadata_doc.get("avg_doc_length", 0.0)
            self.doc_length = metadata_doc.get("doc_length", {})
            return self.total_docs, self.avg_doc_length, self.doc_length
        except Exception as e:
            print(f"Αποτυχία σύνδεσης ή ανάγνωσης metadata για το {self.index}:", e)
            return 0, 0.0, {}
        finally:
            if es:
                es.close()

    def calc_tf(self, freq, d, avg_doc_length):
        if avg_doc_length == 0:
            return 0.0

        numerator = freq * (self.k1 + 1)
        denominator = freq + self.k1 * (1 - self.b + self.b * (d / avg_doc_length))
        return numerator / denominator if denominator != 0 else 0.0

    def calc_idf(self, df, total_docs):
        if df == 0:
            return 0.0
        return math.log((total_docs - df + 0.5) / (df + 0.5))

    def search(self, query_tokens):
        es = None
        doc_scores = {}
        self.idf = {}
        try: 
            es = Elasticsearch(self.url, basic_auth=(self.user, self.password))

            res = es.mget(index=self.index, body={"ids": query_tokens})

            idf_sum = 0.0
            neg_idfs = []
            postings_data = []

            for doc in res.get("docs", []):
                if not doc.get("found"):
                    continue

                term_id = doc["_id"]
                source = doc["_source"]
                df = source["df"]
                postings = source["postings"]

        
                idf = self.calc_idf(df, self.total_docs)
                self.idf[term_id] = idf
                idf_sum += idf

                if idf < 0:
                    neg_idfs.append(term_id)

                postings_data.append((term_id, postings))

            if len(self.idf) > 0:
                average_idf = idf_sum / len(self.idf)
                eps = self.epsilon * average_idf

                for word in neg_idfs:
                    self.idf[word] = eps

            for term_id, postings in postings_data:
                idf = self.idf.get(term_id, 0.0)

                for posting in postings:
                    doc_id = str(posting["doc_id"])
                    freq = posting["freq"]

                    d = self.doc_length.get(doc_id, self.avg_doc_length)
                        
                    # Υπολογισμός tf
                    tf = self.calc_tf(freq, d, self.avg_doc_length)

                    score_part = idf * tf 
                    doc_scores[doc_id] = doc_scores.get(doc_id, 0.0) + score_part

      
            ranked_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
            return ranked_docs[:15]

        except Exception as e:
            print("Αποτυχία σύνδεσης ή εκτέλεσης με σφάλμα:", e)
            return []
        
        finally:
            if es:
                es.close()

