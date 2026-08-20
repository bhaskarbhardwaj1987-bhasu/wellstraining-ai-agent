import json
import os
from src.retrieval.vector_store import KBRetriever
from pathlib import Path

from src.graph.support_graph import SupportGraphWorkflow

def main():
    base_dir = Path(__file__).resolve().parent

    kb_path = base_dir / "data" / "knowledge_base"

    print(f"Knowledge Base: {kb_path}")
    print(f"Exists: {kb_path.exists()}")
    #kb_path = os.path.join("data","knowledge_base")
    tickets_path = os.path.join("data","tickets","synthetics_tickets.json")

    #Initialize Retrieval System
    print("Initializing KB Retriever..")
    retriever=KBRetriever(kb_dir=kb_path)

    #Initialize Graph Engine
    graph = SupportGraphWorkflow(retriever=retriever)

    # Load synthetic ticket queue

    with open(tickets_path , "r") as f:
        tickets = json.load(f)

    # Process all tickets

    for ticket in tickets:
        print(f"\nProcessing {ticket['ticket_id']}...")
        graph.run(ticket)

if __name__ == "__main__":
    main()