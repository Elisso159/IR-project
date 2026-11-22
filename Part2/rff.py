class RFF:
	def __init__(self, result_bm25, result_vsm, k=60, top_n=10):
		self.bm25 = result_bm25
		self.vsm = result_vsm
		self.k=k
		self.top_n=top_n


	def calculate_rff(self):
		rrf_scores = {}

		#Results for Okapi BM25
		for rank, (doc_id, score) in enumerate(self.bm25, start=1):
			if doc_id not in rrf_scores:
				rrf_scores[doc_id]=0.0

			rrf_scores[doc_id]+=1.0/(self.k+rank)

		#Results for VSM
		for rank, (doc_id, score) in enumerate(self.vsm, start=1):
			if doc_id not in rrf_scores:
				rrf_scores[doc_id]=0.0

			rrf_scores[doc_id]+=1.0/(self.k+rank)

		sorted_rrf = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

		return sorted_rrf[:self.top_n]