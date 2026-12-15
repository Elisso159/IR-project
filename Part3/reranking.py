from sentence_transformers import CrossEncoder

class Reranker:
	def __init__(self):
		self.model=CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")

	def unify_text(self, doc:dict)->str:
		title=str(doc.get("ti") or " ").strip()
		mj=str(doc.get("mj") or " ").strip()
		mn=str(doc.get("mn") or " ").strip()
		ab_ex=str(doc.get("ab_ex") or " ").strip()

		text=[]

		if title:
			text.append(title)

		if mj:
			text.append(f"Topics: {mj}")

		if mn:
			text.append(f"Details: {mn}")

		if ab_ex:
			text.append(ab_ex)


		return ".".join(text)
		

	def rerank(self, query, docs: list[dict])->list[dict]:
		if not docs:
			return []

		pairs=[(query, self.unify_text(doc)) for doc in docs]
		scores=self.model.predict(pairs)


		reranked=[]
		for doc, score in zip(docs, scores):
			reranked.append({**doc, "rerank_score":float(score)})

		reranked.sort(key=lambda item: item["rerank_score"], reverse=True)

		return reranked


	def select(self, query, docs:list[dict], topK=4, min_score=-1.0)->list[dict]:
		reranked=self.rerank(query, docs)
		return [doc for doc in reranked if doc["rerank_score"]>=min_score][:topK]