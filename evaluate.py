import json
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from rag_chain import chain, retriever, format_docs

load_dotenv()

TEST_QUESTIONS = [
    "What are RBC's primary categories of risk?",
    "How does RBC measure credit risk?",
    "What is RBC's approach to liquidity risk management?",
    "How does RBC manage operational risk?",
    "What is RBC's Common Equity Tier 1 ratio?",
]

FAITHFULNESS_PROMPT = """You are evaluating an AI answer for faithfulness.
Faithfulness means every claim in the answer is supported by the context.

Context: {context}
Question: {question}
Answer: {answer}

Rate faithfulness 1-5:
5 = every claim fully supported by context
3 = mostly supported, minor unsupported claims
1 = answer contradicts or ignores context

Respond with ONLY valid JSON: {{"score": <1-5>, "reason": "<one sentence>"}}"""

RELEVANCE_PROMPT = """You are evaluating an AI answer for relevance.
Relevance means the answer directly addresses the question asked.

Question: {question}
Answer: {answer}

Rate relevance 1-5:
5 = fully answers the question
3 = partially answers
1 = does not address the question

Respond with ONLY valid JSON: {{"score": <1-5>, "reason": "<one sentence>"}}"""

evaluator = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def score(prompt_template, **kwargs):
    prompt = ChatPromptTemplate.from_template(prompt_template)
    chain_eval = prompt | evaluator | StrOutputParser()
    raw = chain_eval.invoke(kwargs)
    return json.loads(raw.strip())

def evaluate():
    results = []
    print(f"Evaluating {len(TEST_QUESTIONS)} questions...\n")

    for i, question in enumerate(TEST_QUESTIONS, 1):
        print(f"[{i}/{len(TEST_QUESTIONS)}] {question}")

        # Get answer and context from our RAG chain
        answer = chain.invoke({"question": question, "chat_history": []})
        docs = retriever.invoke(question)
        context = format_docs(docs)

        # Score both dimensions
        faithfulness = score(FAITHFULNESS_PROMPT, context=context, question=question, answer=answer)
        relevance = score(RELEVANCE_PROMPT, question=question, answer=answer)

        print(f"  Faithfulness: {faithfulness['score']}/5 — {faithfulness['reason']}")
        print(f"  Relevance:    {relevance['score']}/5 — {relevance['reason']}\n")

        results.append({
            "question": question,
            "answer": answer,
            "faithfulness": faithfulness,
            "relevance": relevance,
        })

    # Summary
    avg_f = sum(r["faithfulness"]["score"] for r in results) / len(results)
    avg_r = sum(r["relevance"]["score"] for r in results) / len(results)
    print(f"Average Faithfulness: {avg_f:.1f}/5")
    print(f"Average Relevance:    {avg_r:.1f}/5")

    with open("eval_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nFull results saved to eval_results.json")

if __name__ == "__main__":
    evaluate()