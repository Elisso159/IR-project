import os
import re
import unicodedata
import string
from elasticsearch import Elasticsearch, helpers
from sentence_transformers import SentenceTransformer

password = "********"
word_embemding_model="BAAI/bge-small-en-v1.5"

def get_cf(file_path):
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as cff:
        content = cff.read()

    # Χωρισμός αρχείου σε κάθε paper
    raw_data = re.split(r'\n(?=PN)', content)

    # Map κάθε section
    field_map = {
        'PN': 'pn',
        'RN': 'rn',
        'AN': 'an',
        'AU': 'au',
        'TI': 'ti',
        'SO': 'so',
        'MJ': 'mj',
        'MN': 'mn',
        'AB': 'ab_ex',
        'RF': 'rf',
        'CT': 'ct'
    }

    data = []

    # Επεξεργασία κάθε paper
    for raw in raw_data:
        if not raw.strip():
            continue

        d = {}
        lines = raw.split('\n')
        current_tag = None
        current_val = []


        for line in lines:
            tag_match = re.match(r'^([A-Z]{2}|AB/EX)\s+(.*)', line)
            if tag_match:
                if current_tag and current_tag in field_map:
                    field_name = field_map[current_tag]
                    d[field_name] = " ".join(current_val).strip()

                tag, val = tag_match.groups()
                current_tag = tag if tag != 'AB/EX' else 'AB'
                current_val = [val]
            else:
                if current_tag:
                    current_val.append(line.strip())

        if current_tag and current_tag in field_map:
            d[field_map[current_tag]] =  " ".join(current_val).strip()

        if 'rn' in d:
            try:
                d['rn'] = int(d['rn'])
            except ValueError:
                pass

        if d:
            title = d.get("ti", "")
            abs=d.get("ab_ex", "")
            d["chunk_text"]=f"Title:{title}\n{abs}".strip()
            data.append(d)

    return data

try:
    #Σύνδεση με Elasticsearch 
    es = Elasticsearch("http://localhost:9200", basic_auth=("elastic", password))
    info = es.info()
    print("Επιτυχής σύνδεση")

    st_model = SentenceTransformer(word_embemding_model, device="cpu")
    dimensions=st_model.get_embedding_dimension()
    
    index_name = "cystic_fibrosis_2"

    mapping = {
        "mappings": {
            "properties": {
                "pn": {"type": "keyword"},
                "rn": {"type": "integer"},
                "an": {"type": "keyword"},
                "au": {"type": "text"},
                "ti": {"type": "text"},
                "so": {"type": "text"},
                "mj": {"type": "text"},
                "mn": {"type": "text"},
                "ab_ex": {"type": "text"},
                "rf": {"type": "text"},
                "ct": {"type": "text"},
                "chunk_text":{"type":"text"},
                "embedding":{"type":"dense_vector", "dims":dimensions, "index":True, "similarity":"cosine",
                },
            }
        }
    }

    # Δημιουργία Index στη βάση
    if es.indices.exists(index=index_name):
        es.indices.delete(index=index_name)

    es.indices.create(index=index_name, body=mapping)
    print(f"Το index '{index_name}' δημιουργήθηκε με επιτυχία.")

    # Ανάγνωση αρχείων
    # base_dir = ../data"
    base_dir = "/home/totoro/Έγγραφα/University/Seventh_Semester/Ανάκτηση_Πληροφορίας/Project/cfc"
    file_names = ['cf74', 'cf75', 'cf76', 'cf77', 'cf78', 'cf79']
    file_paths = [os.path.join(base_dir, f) for f in file_names]

    documents = []
    for file in file_paths:
        documents.extend(get_cf(file))

    print(f"Συνολικά συλλέχθηκαν {len(documents)} έγγραφα από τα αρχεία")

    docs=[doc["chunk_text"] for doc in documents]
    embeddings=st_model.encode(docs, batch_size=16, normalize_embeddings=True, show_progress_bar=True,)

    actions =[]
    for doc, v in zip(documents, embeddings):
        doc["embedding"]=v.tolist()
        actions.append({"_index":index_name, "_id":doc.get("rn"), "_source":doc,})

    success, _ = helpers.bulk(es, actions, chunk_size=200)
    es.indices.refresh(index=index_name)
    print(f"Ολοκληρώθηκε το indexing {success} εγγράφων με embeddings.")

except Exception as e:
    print("Αποτυχία σύνδεσης ή εκτέλεσης με σφάλμα:", e)

finally:
    es.close()