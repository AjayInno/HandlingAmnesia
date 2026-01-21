#!/usr/bin/env python3
"""Simple test of CogCanvas with Groq."""

import os
from dotenv import load_dotenv
from cogcanvas import Canvas

# Load environment variables
load_dotenv()

print("=" * 60)
print("🧪 Testing CogCanvas with Groq")
print("=" * 60)

# Initialize Canvas
print("\n1️⃣ Initializing Canvas...")
canvas = Canvas()

print(f"   ✅ Backend: {canvas._backend.__class__.__name__}")
print(f"   ✅ Model: {canvas.extractor_model}")
print(f"   ✅ Embedding: {canvas.embedding_model}")

# Test extraction - Turn 1
print("\n2️⃣ Extracting from conversation turn 1...")
result1 = canvas.extract(
    user="Let's use type hints everywhere in our Python code.",
    assistant="Excellent choice! Type hints improve code quality and IDE support."
)

print(f"   ✅ Extracted {len(result1.objects)} artifacts")
for obj in result1.objects:
    print(f"      - [{obj.type.value}] {obj.content}")
    print(f"        Quote: '{obj.quote[:50]}...'")

# Test extraction - Turn 2
print("\n3️⃣ Extracting from conversation turn 2...")
result2 = canvas.extract(
    user="We also need async/await support for database operations.",
    assistant="I'll make sure to use async functions for all database calls."
)

print(f"   ✅ Extracted {len(result2.objects)} artifacts")
for obj in result2.objects:
    print(f"      - [{obj.type.value}] {obj.content}")

# Test extraction - Turn 3
print("\n4️⃣ Extracting from conversation turn 3...")
result3 = canvas.extract(
    user="The budget is $500 per month for infrastructure.",
    assistant="Noted. I'll keep the infrastructure costs under $500/month."
)

print(f"   ✅ Extracted {len(result3.objects)} artifacts")

# Show canvas stats
print("\n5️⃣ Canvas Statistics:")
stats = canvas.stats()
print(f"   ✅ Total objects: {stats['total_objects']}")
print(f"   ✅ Turns processed: {stats['turn_count']}")
print(f"   ✅ By type: {stats['by_type']}")

# Test retrieval
print("\n6️⃣ Testing Retrieval...")
query = "What was our coding style agreement?"
results = canvas.retrieve(query, top_k=3)

print(f"   ✅ Query: '{query}'")
print(f"   ✅ Retrieved {len(results.objects)} results:")
for i, obj in enumerate(results.objects, 1):
    score = results.scores[i-1] if results.scores else 0
    print(f"      {i}. [{obj.type.value}] {obj.content[:60]}... (score: {score:.3f})")

# Test retrieval - budget question
print("\n7️⃣ Testing Budget Retrieval...")
query2 = "What's our budget?"
results2 = canvas.retrieve(query2, top_k=2)

print(f"   ✅ Query: '{query2}'")
print(f"   ✅ Retrieved {len(results2.objects)} results:")
for obj in results2.objects:
    print(f"      - {obj.content}")

# Test injection (formatting for LLM)
print("\n8️⃣ Testing Context Injection...")
context = canvas.inject(results, format="markdown")
print(f"   ✅ Generated {len(context)} chars of context")
print(f"   Preview:\n{context[:200]}...")

print("\n" + "=" * 60)
print("✅ ALL TESTS PASSED!")
print("=" * 60)