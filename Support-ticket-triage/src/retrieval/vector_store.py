from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


class KBRetriever:

    def __init__(self, kb_dir):

        self.kb_dir = Path(kb_dir)

        self.vector_db = None

        self._initialize_db()

    def _initialize_db(self):

        loader = DirectoryLoader(
            str(self.kb_dir),
            glob="**/*.md",
            loader_cls=TextLoader
        )

        documents = loader.load()
        print("KB directory:", self.kb_dir)
        print("Documents loaded:", len(documents))
        

        if not documents:
            raise ValueError(
                f"No knowledge-base documents found in {self.kb_dir}"
            )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

        chunks = splitter.split_documents(documents)
        print("Chunks created:", len(chunks))

        if not chunks:
            raise ValueError(
                "Document splitting produced zero chunks."
            )

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        self.vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings
        )

    def retrieve(self, query):

        return self.vector_db.similarity_search(
            query,
            k=4
        )