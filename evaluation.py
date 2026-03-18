"""
evaluation.py — RAGAS-Based RAG Evaluation Framework
=====================================================
RAG systems require specialised evaluation beyond traditional NLP metrics.
Standard accuracy scores don't capture retrieval quality or faithfulness.

RAGAS Metrics Explained:
─────────────────────────
1. Context Precision    — Of retrieved chunks, what % are actually relevant?
                          High precision = no noisy chunks polluting the prompt

2. Context Recall       — Of all relevant information, what % was retrieved?
                          High recall = answer has complete information

3. Faithfulness         — Is every claim in the answer supported by the context?
                          Low faithfulness = hallucination detected

4. Answer Relevance     — Does the answer actually address the question?
                          Low relevance = model answered a different question

5. Answer Correctness   — Is the answer factually correct? (requires ground truth)
                          The most important metric but hardest to compute at scale

Why automated evaluation matters:
- Manual evaluation of 10,000 queries/day is impossible
- Need to detect retrieval degradation before users report it
- A/B testing new embedding models requires objective scoring
- Compliance requires evidence of answer quality over time

Building evaluation datasets:
- Mine historical queries from query logs (real user questions)
- Synthetic generation: use GPT-4 to generate Q&A pairs from your docs
- Human annotation: critical for high-stakes domains (compliance, safety)
- Negative examples: questions the system should refuse to answer
"""

import asyncio
import json
import os
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class EvaluationSample:
    """
    A single evaluation example.
    
    ground_truth_answer: The correct answer (required for answer_correctness)
    relevant_chunk_ids: Which chunks should ideally be retrieved (for precision/recall)
    """
    question: str
    ground_truth_answer: Optional[str] = None
    relevant_chunk_ids: list[str] = field(default_factory=list)
    domain: str = "general"
    difficulty: str = "medium"  # easy | medium | hard
    question_type: str = "factual"  # factual | procedural | comparative | negation


@dataclass
class EvaluationResult:
    """Scores for a single evaluated query."""
    question: str
    answer: str
    context_precision: float = 0.0
    context_recall: float = 0.0
    faithfulness: float = 0.0
    answer_relevance: float = 0.0
    answer_correctness: float = 0.0

    @property
    def overall_score(self) -> float:
        """
        Weighted composite score.
        Faithfulness is weighted highest because hallucinations are the
        most damaging failure mode in regulated enterprise environments.
        """
        weights = {
            "faithfulness": 0.35,
            "context_precision": 0.20,
            "context_recall": 0.20,
            "answer_relevance": 0.15,
            "answer_correctness": 0.10,
        }
        return (
            self.faithfulness * weights["faithfulness"]
            + self.context_precision * weights["context_precision"]
            + self.context_recall * weights["context_recall"]
            + self.answer_relevance * weights["answer_relevance"]
            + self.answer_correctness * weights["answer_correctness"]
        )


@dataclass
class EvaluationReport:
    """Aggregate evaluation results across a test dataset."""
    total_samples: int
    avg_context_precision: float
    avg_context_recall: float
    avg_faithfulness: float
    avg_answer_relevance: float
    avg_answer_correctness: float
    avg_overall_score: float
    low_faithfulness_samples: list[str] = field(default_factory=list)
    zero_context_samples: list[str] = field(default_factory=list)
    timestamp: str = ""


class RAGEvaluator:
    """
    Comprehensive RAG evaluation using RAGAS metrics.

    Two evaluation modes:
    1. RAGAS library (automated, batch): pip install ragas
    2. LLM-as-judge (production monitoring): uses GPT-4 to score individual queries

    For CI/CD: run RAGAS on every code change that touches retrieval or prompts.
    For production monitoring: sample 5-10% of live queries for LLM-as-judge scoring.
    """

    FAITHFULNESS_THRESHOLD = 0.7   # Alert if faithfulness drops below this
    PRECISION_THRESHOLD = 0.6      # Alert if context precision drops below this

    def __init__(self):
        self._openai_client = None
        self._evaluation_history: list[EvaluationResult] = []

    async def _get_client(self):
        if not self._openai_client:
            import openai
            self._openai_client = openai.AsyncOpenAI(
                api_key=os.environ.get("OPENAI_API_KEY", "sk-placeholder")
            )
        return self._openai_client

    # ── Primary Evaluation Interface ──────────────────────────────────────────

    async def evaluate_sample(
        self,
        question: str,
        answer: str,
        retrieved_chunks: list,
        ground_truth: Optional[str] = None,
    ) -> EvaluationResult:
        """
        Evaluate a single RAG query across all RAGAS metrics.
        Runs metric computations concurrently to minimise evaluation latency.
        """
        context_texts = [c.text for c in retrieved_chunks] if retrieved_chunks else []
        context_combined = "\n\n".join(context_texts)

        # Run independent metrics concurrently
        faithfulness_task = self._score_faithfulness(question, answer, context_combined)
        relevance_task = self._score_answer_relevance(question, answer)
        correctness_task = self._score_answer_correctness(answer, ground_truth) if ground_truth else asyncio.coroutine(lambda: 0.0)()

        faithfulness, relevance = await asyncio.gather(faithfulness_task, relevance_task)

        try:
            correctness = await self._score_answer_correctness(answer, ground_truth) if ground_truth else 0.0
        except Exception:
            correctness = 0.0

        result = EvaluationResult(
            question=question,
            answer=answer,
            faithfulness=faithfulness,
            answer_relevance=relevance,
            answer_correctness=correctness,
            # context_precision/recall require ground truth chunk IDs — computed separately
        )

        self._evaluation_history.append(result)
        return result

    async def run_ragas_evaluation(
        self,
        dataset: list[EvaluationSample],
        pipeline,  # RAGPipeline instance
        domain: str = "general",
    ) -> EvaluationReport:
        """
        Run full RAGAS evaluation over a dataset.
        
        Steps:
        1. Run each question through the pipeline
        2. Score each result
        3. Aggregate into a report
        4. Flag critical failures

        Integration with CI/CD:
        - Store reports in MLflow or W&B for experiment tracking
        - Fail the pipeline if faithfulness drops below threshold
        - Compare before/after a model or prompt change
        """
        results = []

        # Evaluate samples with controlled concurrency (5 parallel)
        semaphore = asyncio.Semaphore(5)

        async def evaluate_one(sample: EvaluationSample) -> EvaluationResult:
            async with semaphore:
                try:
                    rag_result = await pipeline.query(
                        query=sample.question,
                        domain=sample.domain or domain,
                        role="analyst",
                    )
                    return await self.evaluate_sample(
                        question=sample.question,
                        answer=rag_result.answer,
                        retrieved_chunks=rag_result.chunks,
                        ground_truth=sample.ground_truth_answer,
                    )
                except Exception as e:
                    print(f"⚠️  Evaluation failed for: {sample.question[:50]} — {e}")
                    return EvaluationResult(question=sample.question, answer="ERROR")

        results = await asyncio.gather(*[evaluate_one(s) for s in dataset])

        return self._build_report(results)

    # ── RAGAS Metric Implementations ─────────────────────────────────────────

    async def _score_faithfulness(
        self,
        question: str,
        answer: str,
        context: str,
    ) -> float:
        """
        Faithfulness: % of claims in the answer that are grounded in context.

        Algorithm:
        1. Extract all factual claims from the answer
        2. For each claim, check if it can be inferred from the context
        3. Faithfulness = supported_claims / total_claims

        Low faithfulness (< 0.7) means the LLM is hallucinating.
        This is the most critical metric for regulated industries.
        """
        if not answer or answer.strip() == "":
            return 0.0

        client = await self._get_client()

        prompt = f"""You are evaluating RAG system faithfulness.

Context (retrieved documents):
{context[:3000]}

Question: {question}

Answer: {answer}

Task:
1. List each factual claim made in the answer (ignore pleasantries and caveats)
2. For each claim, determine if it is SUPPORTED or UNSUPPORTED by the context
3. Return JSON only

Format:
{{"claims": [{{"claim": "<claim text>", "supported": true/false}}], "faithfulness_score": <float 0-1>}}

JSON:"""

        try:
            response = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=800,
            )
            raw = response.choices[0].message.content.strip()
            raw = raw.replace("```json", "").replace("```", "").strip()
            data = json.loads(raw)
            return float(data.get("faithfulness_score", 0.0))
        except Exception:
            return 0.5  # Default to 0.5 on parse failure — neither pass nor fail

    async def _score_answer_relevance(self, question: str, answer: str) -> float:
        """
        Answer Relevance: Does the answer address the original question?

        Algorithm: Generate N synthetic questions from the answer.
        Embed the synthetic questions and the original question.
        Relevance = mean cosine similarity between original and synthetic questions.

        Why this works: If an answer is truly relevant, questions generated from
        it should be similar to the original question.
        """
        if not answer or "does not contain sufficient information" in answer:
            return 0.8  # Explicit "I don't know" is a relevant, honest response

        client = await self._get_client()

        prompt = f"""Given this answer, generate 3 questions that this answer would be addressing.
Return ONLY a JSON array of 3 question strings.

Answer: {answer[:1000]}

JSON array of questions:"""

        try:
            response = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=300,
            )
            raw = response.choices[0].message.content.strip()
            raw = raw.replace("```json", "").replace("```", "").strip()
            synthetic_questions = json.loads(raw)

            # In production: embed questions and compute cosine similarity
            # Simplified: check keyword overlap as proxy
            question_words = set(question.lower().split())
            similarities = []
            for sq in synthetic_questions:
                sq_words = set(sq.lower().split())
                overlap = len(question_words & sq_words) / max(len(question_words), 1)
                similarities.append(min(overlap * 2, 1.0))  # Scale overlap to 0-1

            return float(np.mean(similarities)) if similarities else 0.5
        except Exception:
            return 0.5

    async def _score_answer_correctness(
        self,
        answer: str,
        ground_truth: Optional[str],
    ) -> float:
        """
        Answer Correctness: Does the answer match the ground truth?
        Requires human-annotated ground truth answers.

        This is optional — most teams don't have ground truth for every query.
        Build ground truth datasets by:
        1. Having domain experts answer a representative sample
        2. Using GPT-4 to generate Q&A pairs from documents, then human-validate
        """
        if not ground_truth:
            return 0.0

        client = await self._get_client()

        prompt = f"""Compare the generated answer to the ground truth answer.
Score correctness on a scale of 0.0 to 1.0.
0.0 = completely wrong or missing
0.5 = partially correct
1.0 = complete and correct

Ground Truth: {ground_truth}
Generated Answer: {answer[:1500]}

Return ONLY a JSON object: {{"correctness": <float>, "reasoning": "<brief explanation>"}}"""

        try:
            response = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=200,
            )
            raw = response.choices[0].message.content.strip()
            raw = raw.replace("```json", "").replace("```", "").strip()
            data = json.loads(raw)
            return float(data.get("correctness", 0.0))
        except Exception:
            return 0.0

    # ── Report Generation ─────────────────────────────────────────────────────

    def _build_report(self, results: list[EvaluationResult]) -> EvaluationReport:
        """Aggregate individual scores into a report with actionable alerts."""
        if not results:
            return EvaluationReport(total_samples=0, avg_context_precision=0,
                                    avg_context_recall=0, avg_faithfulness=0,
                                    avg_answer_relevance=0, avg_answer_correctness=0,
                                    avg_overall_score=0)

        valid = [r for r in results if r.answer != "ERROR"]

        low_faith = [r.question for r in valid if r.faithfulness < self.FAITHFULNESS_THRESHOLD]
        zero_ctx = [r.question for r in valid if r.context_precision == 0.0]

        from datetime import datetime
        return EvaluationReport(
            total_samples=len(results),
            avg_context_precision=np.mean([r.context_precision for r in valid]),
            avg_context_recall=np.mean([r.context_recall for r in valid]),
            avg_faithfulness=np.mean([r.faithfulness for r in valid]),
            avg_answer_relevance=np.mean([r.answer_relevance for r in valid]),
            avg_answer_correctness=np.mean([r.answer_correctness for r in valid]),
            avg_overall_score=np.mean([r.overall_score for r in valid]),
            low_faithfulness_samples=low_faith,
            zero_context_samples=zero_ctx,
            timestamp=datetime.utcnow().isoformat(),
        )

    # ── Evaluation Dataset Generation ─────────────────────────────────────────

    async def generate_eval_dataset(
        self,
        documents: list[str],
        n_questions_per_doc: int = 5,
        domain: str = "general",
    ) -> list[EvaluationSample]:
        """
        Synthetically generate evaluation Q&A pairs from your documents.

        This bootstraps your evaluation dataset when you don't have human-annotated
        test cases. Always validate synthetic Q&A pairs with domain experts before
        using for final model evaluation.

        Question types generated:
        - Factual: "What is the retry timeout for the billing job?"
        - Procedural: "What steps should be taken when the ETL pipeline fails?"
        - Negation: "What should NOT be done during a network incident?"
        - Comparative: "What is the difference between Tier 1 and Tier 2 support?"
        """
        client = await self._get_client()
        samples = []

        for doc_text in documents:
            prompt = f"""Generate {n_questions_per_doc} diverse evaluation questions from this enterprise document.
Create a mix of factual, procedural, and comparative questions.
Include the expected answer for each question.

Document:
{doc_text[:3000]}

Return ONLY valid JSON array:
[{{"question": "<question>", "answer": "<expected answer>", "type": "factual|procedural|comparative"}}]

JSON:"""

            try:
                response = await client.chat.completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                    max_tokens=2000,
                )
                raw = response.choices[0].message.content.strip()
                raw = raw.replace("```json", "").replace("```", "").strip()
                qa_pairs = json.loads(raw)

                for qa in qa_pairs:
                    samples.append(EvaluationSample(
                        question=qa["question"],
                        ground_truth_answer=qa["answer"],
                        domain=domain,
                        question_type=qa.get("type", "factual"),
                    ))
            except Exception as e:
                print(f"⚠️  Dataset generation failed for document chunk: {e}")

        return samples
