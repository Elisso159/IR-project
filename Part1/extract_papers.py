import os
import re
import unicodedata
import string

from dotenv import load_dotenv
from elasticsearch import Elasticsearch, helpers
from inverted_index import InvIndexing
from text_proc import TextProcessing

load_dotenv()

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
        tp = TextProcessing()


        for line in lines:
            tag_match = re.match(r'^([A-Z]{2}|AB/EX)\s+(.*)', line)
            if tag_match:
                if current_tag and current_tag in field_map:
                    field_name = field_map[current_tag]
                    d[field_name] = tp.remove_punct(" ".join(current_val).strip())

                tag, val = tag_match.groups()
                current_tag = tag if tag != 'AB/EX' else 'AB'
                current_val = [val]
            else:
                if current_tag:
                    current_val.append(line.strip())

        if current_tag and current_tag in field_map:
            d[field_map[current_tag]] =  tp.remove_punct(" ".join(current_val).strip())

        if 'rn' in d:
            try:
                d['rn'] = int(d['rn'])
            except ValueError:
                pass

        if d:
            data.append(d)

    return data

es=None

try:
    #Σύνδεση με Elasticsearch 
    es_url=os.getenv("ELASTIC_URL", "http://localhost:9200")
    es_user=os.getenv("ELASTIC_USER", "elastic")
    es_password=os.getenv("ELASTIC_PASSWORD", "")
    es_index_name=os.getenv("DOCS_INDEX", "cystic_fibrosis")
    es_inv_index_name=os.getenv("INVERTED_FILE_INDEX", "my_inverted_index")


    base_dir=os.getenv("CF_BASE_DIR", "").strip()
    files=os.getenv("CF_DOC_FILES", "cf74, cf75, cf76, cf77, cf78, cf79")
    file_names = [f.strip() for f in files.split(",") if f.strip()]
    file_paths = [os.path.join(base_dir, f) for f in file_names]


    es=Elasticsearch(es_url, basic_auth=(es_user, es_password))
    info = es.info()
    print("Επιτυχής σύνδεση")
    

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
                "ct": {"type": "text"}
            }
        }
    }

    # Δημιουργία Index στη βάση
    if es.indices.exists(index=es_index_name):
        es.indices.delete(index=es_index_name)

    es.indices.create(index=es_index_name, body=mapping)
    print(f"Το index '{es_index_name}' δημιουργήθηκε με επιτυχία.")

    documents = []
    for file in file_paths:
        documents.extend(get_cf(file))

    papers = []
    for doc in documents:
        doc_id = doc.get("rn")
        if doc_id is not None and not es.exists(index=es_index_name, id=doc_id):
            papers.append({
                "_index": es_index_name,
                "_id": doc_id,  
                "_source": doc
            })

    if papers:
        success, _ = helpers.bulk(es, papers)
        print(f"Επιτυχής εισαγωγή {success} των εγγράφων")
    else:
        print("Όλα τα έγγραφα υπάρχουν ήδη")

    #Δημιουργία Inverted Index
    invIndex = InvIndexing(fields=('ti', 'ab_ex'))
    invIndex.build_indexing(documents)
    invIndex.save_index_to_elastic_search()

    es.indices.refresh(index=es_inv_index_name)

except Exception:
    import traceback
    traceback.print_exc()

finally:
    if es is not None:
        es.close()
