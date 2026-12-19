from retrieval import Retriever
from generator import Generator
from ui import UI


def run_rag(question: str) -> str:
	retriever = Retriever()
	
	docs = retriever.start_retrieval(question)

	llm = Generator()
	return llm.start_generation()


if __name__ == "__main__":
	interface = UI()
	interface.solve_question = run_rag
	interface.launch()