mport re
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.util import ngrams
from nltk.corpus import stopwords

class TextProcessing:
	def __init__(self):
		self.lemmatizer = WordNetLemmatizer()
		self.n = 2
		nltk.download('stopwords', quiet=True)
		self.stop_words = set(stopwords.words('english'))
		self.include_ngrams = False 

	def remove_punct(self, text):
		text =re.sub(r'[^\w\s]', '', text)
		text = re.sub(r'\s+', ' ', text)
		text = text.lower()

		return text

	def lemmatization(self, tokens):
		return [self.lemmatizer.lemmatize(token) for token in tokens]

	def generate_ngrams(self, tokens):
		ngrams_list = []

		for i in range(2, self.n +1):
			terms = [" ".join(gram) for gram in ngrams(tokens, i)]
			ngrams_list.extend(terms)

		return ngrams_list
