"""
Example usage of Graph RAG with Neo4j
"""

from graph_rag_neo4j import (
    verify_connection,
    extract_and_load,
    query_raw,
    ask_question,
    detect_communities,
    analyze_global_question,
    close
)


def example_1_extract_and_load():
    """Example 1: Extract and load clinical notes"""
    print("=" * 60)
    print("EXAMPLE 1: Extract and Load Clinical Notes")
    print("=" * 60 + "\n")
    
    notes = [
        "Patient A is a 68-year-old with heart failure. Prescribed furosemide. "
        "Cardiologist is Dr. Silva. Home BP monitor readings were missing for two weeks.",
        
        "Patient B, 72, diagnosed with heart failure and type 2 diabetes. "
        "On furosemide and metformin. Managed by Dr. Silva. Skipped device readings often.",
        
        "Patient C, 55, type 2 diabetes, takes metformin. Managed by Dr. Perera. "
        "Reports consistent daily glucose readings.",
        
        "Patient A was readmitted to hospital for fluid overload after the gap in readings.",
        
        "Patient B was readmitted for heart failure exacerbation following missed readings.",
    ]
    
    extract_and_load(notes)


def example_2_raw_cypher():
    """Example 2: Run raw Cypher queries"""
    print("=" * 60)
    print("EXAMPLE 2: Raw Cypher Queries")
    print("=" * 60 + "\n")
    
    # Q1: Patients sharing a doctor
    print("Q1: Patients sharing Patient A's cardiologist?\n")
    results = query_raw("""
    MATCH (a:Entity {name:'Patient A'})-[:MANAGED_BY]->(doc)<-[:MANAGED_BY]-(peer)
    RETURN peer.name AS patient, doc.name AS shared_doctor
    """)
    for r in results:
        print(f"  {r['patient']} ← shares → {r['shared_doctor']}")
    print()
    
    # Q2: Furosemide patients who were readmitted
    print("Q2: Furosemide patients who were readmitted?\n")
    results = query_raw("""
    MATCH (p:Entity {type:'Patient'})-[:TAKES]->(m:Entity {name:'Furosemide'})
    MATCH (p)-[:HAD_EVENT|LED_TO*1..2]->(o:Entity)
    WHERE toLower(o.name) CONTAINS 'readmit' OR toLower(o.name) CONTAINS 'fluid overload'
    RETURN DISTINCT p.name AS patient
    """)
    for r in results:
        print(f"  {r['patient']}")
    print()
    
    # Q3: All relationships
    print("Q3: All relationship types in graph?\n")
    results = query_raw("""
    MATCH ()-[r]->() RETURN DISTINCT type(r) AS relation_type
    """)
    for r in results:
        print(f"  {r['relation_type']}")
    print()


def example_3_natural_language():
    """Example 3: Natural language questions"""
    print("=" * 60)
    print("EXAMPLE 3: Natural Language Questions")
    print("=" * 60 + "\n")
    
    questions = [
        "What medications and condition does Patient B have, and who manages them?",
        "Which patients were readmitted and what was their condition?",
        "What is Patient C's condition and who manages them?",
    ]
    
    for question in questions:
        print(f"Q: {question}\n")
        answer = ask_question(question, verbose=False)
        print(f"A: {answer}\n")


def example_4_communities():
    """Example 4: Community detection and analysis"""
    print("=" * 60)
    print("EXAMPLE 4: Community Detection")
    print("=" * 60 + "\n")
    
    # Detect communities
    communities = detect_communities()
    
    for cid, members in communities.items():
        print(f"Community {cid}: {members}")
    print()


def example_5_global_analysis():
    """Example 5: Global question about all communities"""
    print("=" * 60)
    print("EXAMPLE 5: Global Analysis")
    print("=" * 60 + "\n")
    
    question = "What common factors are linked to readmissions?"
    answer = analyze_global_question(question)
    print(answer)
    print()


def main():
    """Run all examples"""
    if not verify_connection():
        print("Cannot connect to Neo4j. Check credentials in .env file.")
        return
    
    try:
        # Run examples
        example_1_extract_and_load()
        example_2_raw_cypher()
        example_3_natural_language()
        example_4_communities()
        example_5_global_analysis()
        
    finally:
        close()


if __name__ == "__main__":
    main()
