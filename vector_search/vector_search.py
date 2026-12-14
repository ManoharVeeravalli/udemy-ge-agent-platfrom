# pip install google-cloud-aiplatform

from google.cloud import aiplatform
from vertexai.language_models import TextEmbeddingModel
from google.cloud.aiplatform_v1.types import index as index_types
import uuid

#  1. Init Vertex AI
PROJECT_ID = "<your-project-name>"
LOCATION = "<your-region>"
aiplatform.init(project=PROJECT_ID, location=LOCATION)


#  2. Load text file from GCS
from google.cloud import storage

BUCKET_NAME = "<your-bucket-name>"
BLOB_NAME = "books.txt"

storage_client = storage.Client()
bucket = storage_client.bucket(BUCKET_NAME)
blob = bucket.blob(BLOB_NAME)
text_data = blob.download_as_text()



# Split into small chunks (for embeddings)
documents = [line.strip() for line in text_data.split("\n") if line.strip()]

#  3. Create embeddings
embedding_model = TextEmbeddingModel.from_pretrained("text-embedding-005")

embeddings = [
    embedding_model.get_embeddings([doc])[0].values for doc in documents
]

print(f"Created {len(embeddings)} embeddings of dimension {len(embeddings[0])}")



#  4. Create a STREAM_UPDATE vector index
index_id = f"my-book-index-{uuid.uuid4().hex[:6]}"
print(index_id)

index = aiplatform.MatchingEngineIndex.create_tree_ah_index(
    display_name=index_id,
    dimensions=len(embeddings[0]),     # embedding size (768 for Gecko)
    distance_measure_type="COSINE_DISTANCE",
    index_update_method="STREAM_UPDATE",   #  allows upserts
    approximate_neighbors_count=10         #  required for Tree-AH
)
index.wait()


endpoint = aiplatform.MatchingEngineIndexEndpoint.create(
    display_name=f"{index_id}-endpoint",
    public_endpoint_enabled=True,   # you can set False for private
)



endpoint.deploy_index(index=index,  deployed_index_id="my_unique_deployment_id_v2")

datapoints = [
    index_types.IndexDatapoint(
        datapoint_id=str(i),
        feature_vector=emb,
    )
    for i, emb in enumerate(embeddings)
]

index.upsert_datapoints(datapoints=datapoints)
print(f"Upserted {len(datapoints)} vectors ")

#  1. Build query embedding
query_text = "find similar to Bible"
query_emb = embedding_model.get_embeddings([query_text])[0].values

#  2. Call find_neighbors
neighbors_list = endpoint.find_neighbors(
    deployed_index_id=endpoint.deployed_indexes[0].id,
    queries=[query_emb],
    num_neighbors=5,
)

print("\n Query Results:")
for neighbor in neighbors_list[0]:  # first query
    idx = int(neighbor.id)  #  vector ID
    print(f"- {documents[idx]} (score={neighbor.distance:.4f})")