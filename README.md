# Graph RAG with Neo4j

Extract knowledge graphs from clinical notes and query them using natural language and Cypher.

## How It Works

1. **Extract triples** from notes using Gemini (subject → relation → object)
2. **Load into Neo4j** - a real graph database that scales to millions of nodes
3. **Query with Cypher** - follow edges to find patterns (multi-hop relationships)
4. **Ask natural questions** - LangChain converts English to Cypher automatically
5. **Find communities** - detect groups of related entities and summarize them

## Why Neo4j vs NetworkX?

| Feature | NetworkX | Neo4j |
|---------|----------|-------|
| Setup | None (in-memory) | Free cloud database |
| Data persistence | Lost when script ends | Saved on disk |
| Scale | Tens of thousands of nodes | Millions of nodes |
| Query speed | Slow on large graphs | Fast (indexes, optimized engine) |
| Multi-user | Not designed for it | Built for it |

## Setup

### Prerequisites

1. Create a **free Neo4j Aura** instance:
   - Go to https://console.neo4j.io
   - Create a new AuraDB instance (free tier)
   - Download credentials (URI, username, password)

2. Get a **Google Gemini API key** from [Google AI Studio](https://aistudio.google.com/)

### Installation

```bash
pip install -r requirements.txt
```

### Configuration

Create a `.env` file:

```
NEO4J_URI=neo4j+s://xxx.databases.neo4j.io
NEO4J_USER=xxx
NEO4J_PASSWORD=xxx
NEO4J_DATABASE=neo4j
GEMINI_API_KEY=your-key-here
```

Never commit `.env` to Git!

## Quick Start

```python
from graph_rag_neo4j import extract_and_load, query_raw, ask_question

# Load clinical notes into Neo4j
notes = [
    "Patient A is 68 with heart failure. On furosemide. Cardiologist is Dr. Silva.",
    "Patient B, 72, heart failure and diabetes. On furosemide and metformin. Dr. Silva.",
]

extract_and_load(notes)

# Raw Cypher: patients sharing a doctor
results = query_raw("""
MATCH (a:Entity {name:'Patient A'})-[:MANAGED_BY]->(doc)<-[:MANAGED_BY]-(peer)
RETURN peer.name AS patient, doc.name AS shared_doctor
""")

# Natural language
answer = ask_question("Which patients share Patient A's cardiologist?")
print(answer)
```

## Key Functions

### `extract_and_load(notes: List[str])`
Extract triples from clinical notes and load them into Neo4j.

### `query_raw(cypher: str, **params) -> List[dict]`
Run raw Cypher queries directly.

### `ask_question(question: str) -> str`
Convert a natural language question to Cypher and run it.

### `detect_communities() -> List[List[str]]`
Find groups of related entities using community detection.

## Example Queries

**Find patients sharing a doctor:**
```cypher
MATCH (a:Entity {name:'Patient A'})-[:MANAGED_BY]->(doc)<-[:MANAGED_BY]-(peer)
RETURN peer.name AS patient, doc.name AS shared_doctor
```

**Find patients on medication who were readmitted:**
```cypher
MATCH (p:Entity {type:'Patient'})-[:TAKES]->(m:Entity {name:'Furosemide'})
MATCH (p)-[:HAD_EVENT|LED_TO*1..2]->(o:Entity)
WHERE toLower(o.name) CONTAINS 'readmit'
RETURN DISTINCT p.name AS patient
```

**Multi-hop: find all conditions for a patient:**
```cypher
MATCH (p:Entity {name:'Patient B'})-[:HAS_CONDITION*..2]->(c)
RETURN DISTINCT c.name AS condition
```

## Project Structure

```
graph-rag-neo4j/
├── graph_rag_neo4j.py      # Main module
├── examples.py             # Usage examples
├── requirements.txt        # Dependencies
├── .env.example            # Template for credentials
├── README.md              # This file
└── LICENSE                # MIT
```

## Common Issues

**Connection refused**
- Check Neo4j Aura instance is running
- Verify credentials in `.env`

**No results from query**
- Run `MATCH ()-[r]->() RETURN DISTINCT type(r)` to see actual relationship names
- Update query to match

**"Cypher syntax error"**
- Relationship types are uppercase, node labels are capitalized
- Use backticks for special characters: `` `RELATIONSHIP-TYPE` ``

## Dependencies

- `neo4j` - Driver for Neo4j database
- `langchain-neo4j` - LangChain integration
- `langchain-google-genai` - Gemini LLM
- `networkx` - Community detection
- `python-dotenv` - Load environment variables

## License

MIT
