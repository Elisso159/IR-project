import torch
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path

class Generator:
	def __init__(self):
		self.model_name="Qwen/Qwen2.5-0.5B-Instruct"
		self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
		self.device= "cpu"
		dtype = torch.float32 if self.device == "cpu" else "auto"
		
		self.model = AutoModelForCausalLM.from_pretrained(self.model_name,dtype=dtype,device_map=None if self.device == "cpu" else "auto")
		
		if self.device == "cpu":
			self.model.to("cpu")
		self.model.eval()


	def format(self, docs):
		segment_parts=[]

		for doc in docs:
			rn=doc.get("rn")
			title=doc.get("ti")
			ab_ex=doc.get("ab_ex")
			segment_parts.append(f"RN: {rn}\nTitle: {title}\nAbstract: {ab_ex}")

		return "\n\n".join(segment_parts)


	def generate(self, query, docs, temperature=2.0, max_new_tokens=300):
		if not docs:
			return "Ranked docs not found"

		context=self.format(docs)

		system_prompt = (
			"You are a helpful medical research assistant specializing in cystic fibrosis. "
            "Answer the user's question ONLY based on the provided context. "
            "Always cite the source using its RN number. "
            "If the context does not contain enough information to answer the question, "
            "state clearly that you do not know based on the provided documents.")

		user_prompt=f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"

		mess=[{"role":"system", "content":system_prompt}, {"role":"user", "content":user_prompt}]

		text=self.tokenizer.apply_chat_template(mess, tokenize=False, add_generation_prompt=True)

		model_inputs=self.tokenizer([text], return_tensors="pt").to("cpu")

		with torch.no_grad():
			generated_ids=self.model.generate(**model_inputs, max_new_tokens=max_new_tokens, temperature=0.2, do_sample=True, top_p=0.9,)

		generated_ids=[output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)]

		response=self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

		return response.strip()




	def start_generation(self):
		ranked_docs_file=Path("ranked_docs.json")

		if not ranked_docs_file.exists():
			return "Ranked docs not found"

		else:
			try:
				with ranked_docs_file.open("r", encoding="utf-8") as f:
					payload=json.load(f)

				query=payload.get("query", "")
				reranked_docs=payload.get("docs", [])

				gen = Generator()
				gen_answer= gen.generate(query=query, docs=reranked_docs)
				print(f"Answer:\n{gen_answer}")

				return gen_answer

			finally:
				if ranked_docs_file.exists():
					ranked_docs_file.unlink()







