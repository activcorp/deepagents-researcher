import os
import json
import logging
from langchain.tools import tool
from metapub import PubMedFetcher
from deep_research.database import log_source_to_sqlite, add_to_vectorstore, get_chroma_client

# Ensure evidence directory exists
EVIDENCE_DIR = "./evidence"
if not os.path.exists(EVIDENCE_DIR):
    os.makedirs(EVIDENCE_DIR)

@tool
def search_pubmed_and_ingest(query: str) -> str:
    """
    Searches PubMed for a query, saves the abstracts, logs them, and ingests them into ChromaDB.
    Returns a summary of what was found and ingested.
    """
    fetch = PubMedFetcher()
    try:
        # Get list of PMIDs
        pmids = fetch.pmids_for_query(query, retmax=5) # Limit to 5 for this demo

        if not pmids:
            return f"No results found for query: {query}"

        results_summary = []

        for pmid in pmids:
            try:
                article = fetch.article_by_pmid(pmid)
                if not article.abstract:
                    continue

                title = article.title
                abstract = article.abstract
                authors = article.authors_str if article.authors_str else "Unknown"
                year = article.year if article.year else "n.d."

                # Format citation string strictly
                # e.g., [Smith et al., 2023](PMID:12345)
                first_author = authors.split(",")[0] if "," in authors else authors
                if "et al" not in first_author and len(authors.split(",")) > 1:
                     first_author += " et al."

                citation_string = f"[{first_author}, {year}](PMID:{pmid})"

                # Save source of truth
                filename = os.path.join(EVIDENCE_DIR, f"{pmid}.json")
                data = {
                    "pmid": pmid,
                    "title": title,
                    "abstract": abstract,
                    "citation_string": citation_string,
                    "authors": authors,
                    "year": year
                }

                with open(filename, "w") as f:
                    json.dump(data, f, indent=2)

                # Log to SQLite
                log_source_to_sqlite(pmid, title, filename)

                # Ingest to ChromaDB
                # We chunk the abstract effectively by just taking the whole thing for this simple use case
                # Or split if very long. For abstracts, usually one chunk is fine.
                metadata = {
                    "pmid": pmid,
                    "citation_string": citation_string,
                    "title": title
                }
                add_to_vectorstore(abstract, metadata)

                results_summary.append(f"- {title} {citation_string}")

            except Exception as e:
                logging.error(f"Error processing PMID {pmid}: {e}")
                continue

        if not results_summary:
            return "Found articles but failed to process them (no abstracts or errors)."

        return f"Successfully ingested {len(results_summary)} articles:\n" + "\n".join(results_summary)

    except Exception as e:
        return f"Error searching PubMed: {e}"

@tool
def query_evidence_rag(question: str) -> str:
    """
    Queries the local ChromaDB for evidence related to the question.
    Returns the text chunks and their required citation strings.
    """
    try:
        client = get_chroma_client()
        collection = client.get_or_create_collection(name="research_evidence")

        results = collection.query(
            query_texts=[question],
            n_results=3
        )

        output = []
        # results['documents'] is a list of lists (list of query results)
        if not results['documents'] or not results['documents'][0]:
            return "No relevant evidence found in the local database."

        for i, doc in enumerate(results['documents'][0]):
            metadata = results['metadatas'][0][i]
            citation = metadata.get('citation_string', 'Unknown Source')
            output.append(f"EVIDENCE:\n{doc}\nREQUIRED CITATION: {citation}\n")

        return "\n".join(output)

    except Exception as e:
        return f"Error querying RAG: {e}"
