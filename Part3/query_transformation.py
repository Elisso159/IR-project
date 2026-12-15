from sentence_transformers import SentenceTransformer, util
import re

class QueryTransformation:
	def __init__(self,query):
		self.initial_query=query
		self.query=query.strip()
		self.model= None

	def get_HyDE(self, hyp_doc):
		embedding=self.model.encode(hyp_doc, convert_to_tensor=True, normalize_embeddings=True)

		return embedding


	def get_reverse_HyDE(self, hyp_queries):
		embeddings=self.model.encode(hyp_queries, convert_to_tensor=True, normalize_embeddings=True)

		return embeddings


class QueryExpansion:
	def __init__(self, query):
		self.original_q=query
		self.query=query.strip()

	def clean_query(self,queries):
		cleaned=[]

		for query in queries:
			query=re.sub(r"\s+"," ", query).strip()
			if query and query not in cleaned:
				cleaned.append(query)

		return cleaned

	def get_synonym(self, synonyms):
		expanded_queries=[]

		for synonym in synonyms:
			expanded_queries.append(f"{self.query} {synonym}")

		return self.clean_query(expanded_queries)


	def get_query_variations(self, variations):

		return self.clean_query([self.query]+variations)



class QueryContruction:
	def __init__(self, query):
		self.original_q=query
		self.query=query.strip()

	def construct_keyword_query(self, keywords):
		return " ".join([self.query]+keywords)

	def construct_queries(self, subtopics):
		queries=[]

		for topic in subtopics:
			queries.append(f"{self.query} {topic}")

		return queries

	def construct_metadata_filter(self, filters):
		return {"query": self.query, "filters":filters}

