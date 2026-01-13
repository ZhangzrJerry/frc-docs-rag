import os
import re
from rank_bm25 import BM25Okapi
import glob


from agentscope.tool import ToolResponse


class KeywordRetrieval:
    def __init__(self, docs_path):
        if isinstance(docs_path, str):
            self.docs_paths = [docs_path]
        else:
            self.docs_paths = docs_path
        self.documents = []
        self.doc_paths = []
        self.bm25 = None
        self.tokenized_corpus = []

    def clean_rst(self, text):
        # Remove RST directives
        text = re.sub(r"\.\. .*?::.*?\n", "", text)
        text = re.sub(r":.*?:`.*?`", "", text)
        # Remove headers
        text = re.sub(r"={3,}", "", text)
        text = re.sub(r"-{3,}", "", text)
        # Remove links
        text = re.sub(r"`.*? <.*?>`_", "", text)
        # Remove bold/italic
        text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
        text = re.sub(r"\*(.*?)\*", r"\1", text)
        return text

    def clean_md(self, text):
        # Remove images
        text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
        # Remove links
        text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)
        # Remove headers
        text = re.sub(r"#+\s", "", text)
        # Remove bold/italic
        text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
        text = re.sub(r"\*(.*?)\*", r"\1", text)
        return text

    def load_data(self):
        all_files = []
        for path in self.docs_paths:
            print(f"Scanning {path}...")
            if not os.path.exists(path):
                print(f"Warning: Path {path} does not exist.")
                continue
            all_files.extend(glob.glob(os.path.join(path, "**/*.rst"), recursive=True))
            all_files.extend(glob.glob(os.path.join(path, "**/*.md"), recursive=True))

        print(f"Found {len(all_files)} files.")

        for file_path in all_files:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                    if file_path.endswith(".rst"):
                        cleaned_content = self.clean_rst(content)
                    else:
                        cleaned_content = self.clean_md(content)

                    # Split into chunks (simple paragraph split)
                    chunks = cleaned_content.split("\n\n")
                    for chunk in chunks:
                        if len(chunk.strip()) > 50:  # Filter short chunks
                            self.documents.append(
                                {"content": chunk.strip(), "source": file_path}
                            )
            except Exception as e:
                print(f"Error reading {file_path}: {e}")

        print(f"Loaded {len(self.documents)} chunks.")

        # Tokenize for BM25
        self.tokenized_corpus = [
            doc["content"].lower().split() for doc in self.documents
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        print("BM25 index built.")

    def retrieve(self, query, top_k=3):
        if not self.bm25:
            return ToolResponse(status="error", content="Knowledge base not loaded.")

        tokenized_query = query.lower().split()
        # scores = self.bm25.get_scores(tokenized_query)
        top_n = self.bm25.get_top_n(tokenized_query, self.documents, n=top_k)

        # Format as string for the model
        result_text = ""
        for i, doc in enumerate(top_n):
            result_text += (
                f"Source {i+1}: {doc['source']}\nContent: {doc['content']}\n\n"
            )

        resp = ToolResponse(content=result_text)
        resp.raw = top_n
        return resp


if __name__ == "__main__":
    # Test
    kr = KeywordRetrieval(r"d:\Projects\FRC-QA\knowledge\frc-docs\source\docs")
    kr.load_data()
    results = kr.retrieve("What is a motor controller?")
    for res in results:
        print("-" * 20)
        print(res["content"])
        print(res["source"])
