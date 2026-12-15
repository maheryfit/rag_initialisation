"""Command-line version: scrape a page, index it in Chroma, and chat with it."""

import sys
import logging
import argparse
from functools import lru_cache
from pathlib import Path

from modules.accounts import Accounts
from modules.data_extraction import scrape_web_page
from modules.llm_interface import change_llm_model, create_watsonx_embedding, create_watsonx_llm
from modules.query_engine import answer_user_query, source_urls, AUTO
from modules.retrievers import RETRIEVER_NAMES
from modules.workspaces import Workspaces
import config

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(stream=sys.stdout)
    ]
)


def chatbot_interface(knowledge_base, retriever_name):
    """Ask questions until the user types 'exit', 'quit' or 'bye'."""
    print("\nPose ta question / Ask a question ('exit' to quit).")
    while True:
        query = input("\n> ").strip()
        if query.lower() in {"exit", "quit", "bye"}:
            return
        if not query:
            continue
        response, used = answer_user_query(knowledge_base, query, retriever_name)
        print(f"\n{response}\n\n[retriever: {used}]")
        for url in source_urls(response):
            print(f"  - {url}")


def main():
    parser = argparse.ArgumentParser(description="Web page RAG")
    parser.add_argument("--user", required=True,
                        help="Name of an existing account (create it on the web page): its own pages and index are used")
    parser.add_argument("--url", help="Web page to scrape (omit to use the saved JSON files)")
    parser.add_argument("--retriever", choices=[AUTO] + RETRIEVER_NAMES, default=AUTO)
    parser.add_argument("--model", help='Ollama model to use (e.g., "llama3.2")')
    args = parser.parse_args()

    # No password here: whoever can run this script can already read every file.
    user_id = Accounts(str(Path(config.DATA_DIR, "users.db"))).user_id(args.user)
    if user_id is None:
        sys.exit(f"Unknown user '{args.user}'. Create the account on the web page first.")
    workspaces = Workspaces(
        config.DATA_DIR, lru_cache(maxsize=1)(create_watsonx_embedding), create_watsonx_llm
    )

    if args.model:
        change_llm_model(args.model)
    if args.url and not scrape_web_page(args.url, str(workspaces.scraped_dir(user_id))):
        sys.exit("Nothing scraped. See the log above.")

    indexer = workspaces.indexer(user_id)
    indexer.load()
    if args.url or indexer.knowledge_base is None:
        indexer.request()
        indexer.wait(None)
    # after a failed build this is the previous version, if there is one
    print(indexer.status()["message"])
    if indexer.knowledge_base is None:
        sys.exit(1)
    chatbot_interface(indexer.knowledge_base, args.retriever)


if __name__ == "__main__":
    main()
