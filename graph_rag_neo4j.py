"""
Graph RAG with Neo4j - Extract and query knowledge graphs from clinical notes
"""

import os
import json
import re
from typing import List, Dict, Any
from dotenv import load_dotenv
from neo4j import GraphDatabase
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_neo4j import Neo4jGraph, GraphCypherQAChain
import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities

# Load environment variables
load_dotenv()

# Configuration
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Validate credentials
if not all([NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, GEMINI_API_KEY]):
    raise ValueError("Missing required environment variables. Check .env file.")

# Initialize LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0,
    api_key=GEMINI_API_KEY
)

# Initialize Neo4j driver
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def verify_connection():
    """Test Neo4j connection"""
    try:
        driver.verify_connectivity()
        print("✓ Connected to Neo4j")
        return True
    except Exception as e:
        print(f"✗ Connection failed: {e}")
        return False


def ask_llm(system: str, user: str) -> str:
    """Ask LLM a question with system prompt"""
    resp = llm.invoke([
        SystemMessage(content=system),
        HumanMessage(content=user)
    ])
    content = resp.content
    
    # Handle response format
    if isinstance(content, list):
        txt = "".join([
            str(item.get('text', '')) if isinstance(item, dict) else str(item)
            for item in content
        ])
    else:
        txt = str(content)
    
    return txt.strip()


def ask_llm_json(system: str, user: str) -> Dict:
    """Ask LLM and parse JSON response"""
    system_with_json = (
        system + 
        "\nIMPORTANT: Return ONLY valid JSON. Use double quotes for keys and strings."
    )
    
    txt = ask_llm(system_with_json, user)
    
    # Remove markdown code blocks
    txt = re.sub(r'^```json\s*|```$', '', txt.strip(), flags=re.MULTILINE)
    
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        # Try to find JSON object in response
        match = re.search(r'\{.*\}', txt, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except:
                pass
        raise ValueError(f"Could not parse JSON: {txt}")


def sanitize_relation_type(relation: str) -> str:
    """Convert relation to valid Cypher relationship type"""
    # Remove non-alphanumeric chars, replace with underscore
    sanitized = re.sub(r"[^A-Za-z0-9_]", "_", relation or "")
    # Uppercase for Cypher convention
    sanitized = sanitized.upper()
    return sanitized or "RELATED_TO"


def extract_triples(notes: List[str]) -> List[Dict]:
    """Extract knowledge graph triples from clinical notes"""
    
    system_prompt = (
        "You extract a knowledge graph from clinical notes. "
        "Return json with this shape: "
        '{"triples": [{"subject": str, "subject_type": str, '
        '"relation": str, "object": str, "object_type": str}]}. '
        "Use these entity types: Patient, Condition, Medication, "
        "Provider, Event, Outcome. Keep entity names short and consistent. "
        "Relations are verbs like: has_condition, takes, managed_by, "
        "had_event, led_to."
    )
    
    all_triples = []
    
    for i, note in enumerate(notes):
        data = ask_llm_json(system_prompt, f"Clinical note:\n{note}")
        triples = data.get("triples", [])
        all_triples.extend(triples)
        print(f"  Note {i+1}: {len(triples)} triples extracted")
    
    print(f"Total: {len(all_triples)} triples\n")
    return all_triples


def load_triples_to_neo4j(triples: List[Dict]):
    """Load extracted triples into Neo4j"""
    
    with driver.session() as session:
        # Clear old data
        session.run("MATCH (n) DETACH DELETE n")
        
        # Load each triple
        for triple in triples:
            rel_type = sanitize_relation_type(triple.get("relation"))
            
            cypher = (
                "MERGE (a:Entity {name:$subject}) SET a.type=$subject_type "
                "MERGE (b:Entity {name:$object}) SET b.type=$object_type "
                f"MERGE (a)-[:{rel_type}]->(b)"
            )
            
            session.run(
                cypher,
                subject=triple["subject"],
                subject_type=triple.get("subject_type", "Unknown"),
                object=triple["object"],
                object_type=triple.get("object_type", "Unknown")
            )
    
    # Print stats
    with driver.session() as session:
        node_count = session.run(
            "MATCH (n) RETURN count(n) AS c"
        ).single()["c"]
        rel_count = session.run(
            "MATCH ()-[r]->() RETURN count(r) AS c"
        ).single()["c"]
    
    print(f"Loaded {node_count} nodes and {rel_count} relationships")


def extract_and_load(notes: List[str]):
    """Extract triples from notes and load into Neo4j"""
    print(f"Extracting triples from {len(notes)} notes...\n")
    triples = extract_triples(notes)
    print("Loading into Neo4j...\n")
    load_triples_to_neo4j(triples)
    print("✓ Done\n")


def query_raw(cypher: str, **params) -> List[Dict]:
    """Run raw Cypher query"""
    with driver.session() as session:
        results = session.run(cypher, **params)
        return [dict(record) for record in results]


def ask_question(question: str, verbose: bool = True) -> str:
    """Answer natural language question using LangChain"""
    
    # Build graph schema
    graph = Neo4jGraph(
        url=NEO4J_URI,
        username=NEO4J_USER,
        password=NEO4J_PASSWORD,
        database=NEO4J_DATABASE
    )
    
    # Create QA chain
    chain = GraphCypherQAChain.from_llm(
        llm,
        graph=graph,
        verbose=verbose,
        allow_dangerous_requests=True
    )
    
    # Run query
    result = chain.invoke({"query": question})
    return result["result"]


def get_schema() -> str:
    """Get Neo4j schema exposed to LLM"""
    graph = Neo4jGraph(
        url=NEO4J_URI,
        username=NEO4J_USER,
        password=NEO4J_PASSWORD,
        database=NEO4J_DATABASE
    )
    graph.refresh_schema()
    return graph.schema


def detect_communities() -> Dict[int, List[str]]:
    """Detect communities in the graph"""
    
    # Pull graph into networkx
    rows = query_raw(
        "MATCH (a)-[r]->(b) RETURN a.name AS source, type(r) AS rel, b.name AS target"
    )
    
    G = nx.DiGraph()
    for row in rows:
        G.add_edge(row["source"], row["target"], relation=row["rel"])
    
    # Detect communities (use undirected)
    communities = list(greedy_modularity_communities(G.to_undirected()))
    print(f"Found {len(communities)} communities\n")
    
    # Write community IDs back to Neo4j
    with driver.session() as session:
        for community_id, members in enumerate(communities):
            for node_name in members:
                session.run(
                    "MATCH (n:Entity {name:$name}) SET n.community=$cid",
                    name=node_name,
                    cid=community_id
                )
    
    # Return as dict
    return {i: list(members) for i, members in enumerate(communities)}


def summarize_communities() -> Dict[int, str]:
    """Generate summaries for each community"""
    
    # Get all communities
    rows = query_raw(
        "MATCH (n:Entity) WHERE n.community IS NOT NULL RETURN DISTINCT n.community AS cid"
    )
    community_ids = sorted([row["cid"] for row in rows])
    
    summaries = {}
    
    for cid in community_ids:
        # Get facts in this community
        rows = query_raw(
            """
            MATCH (a:Entity)-[r]->(b:Entity)
            WHERE a.community=$cid OR b.community=$cid
            RETURN a.name AS source, type(r) AS rel, b.name AS target
            """,
            cid=cid
        )
        
        facts_text = "\n".join(
            f"{row['source']} --[{row['rel']}]--> {row['target']}"
            for row in rows
        )
        
        # Summarize
        summary = ask_llm(
            "Summarize these clinical facts in 2-3 sentences. Focus on shared "
            "conditions, medications, providers, and readmissions.",
            facts_text
        )
        
        summaries[cid] = summary
        print(f"Community {cid}:\n{summary}\n")
    
    return summaries


def analyze_global_question(question: str) -> str:
    """Answer a global question about all communities"""
    
    summaries = summarize_communities()
    context = "\n\n".join(
        f"Community {i}: {summary}"
        for i, summary in summaries.items()
    )
    
    return ask_llm(
        "You are analyzing a patient population. Use community summaries to find "
        "shared factors and name the common pattern explicitly.",
        f"{context}\n\nQuestion: {question}"
    )


def close():
    """Close Neo4j connection"""
    driver.close()
    print("✓ Neo4j connection closed")


if __name__ == "__main__":
    # Example usage
    if verify_connection():
        print("\nTo use this module:")
        print("1. extract_and_load(notes) - Load notes into Neo4j")
        print("2. query_raw(cypher) - Run Cypher queries")
        print("3. ask_question(question) - Natural language questions")
        print("4. detect_communities() - Find groups")
        print("5. analyze_global_question(q) - Global analysis")
