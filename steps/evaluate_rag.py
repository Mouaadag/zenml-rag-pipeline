"""Step 6 : Évaluation automatique du RAG avec RAGAS."""

import logging
from typing import Annotated, Any, Dict, List, cast

from zenml import log_artifact_metadata, step

from configs.settings import (
    CHROMA_COLLECTION,
    CHROMA_PERSIST_DIR,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL,
    GROQ_API_KEY,
    LLM_MAX_TOKENS,
    LLM_MODEL,
    LLM_TEMPERATURE,
    SYSTEM_PROMPT,
)
from utils.retrieval import dense_retrieve

logger = logging.getLogger(__name__)

DEFAULT_EVAL_QUESTIONS = [
    "Comment LoRA réduit-il le nombre de paramètres entraînables ?",
    "Quelle est la différence entre LoRA et QLoRA en termes de quantification ?",
    "Qu'est-ce que le Prefix-Tuning et comment fonctionne-t-il ?",
    "Quels sont les avantages de QLoRA par rapport à un fine-tuning classique ?",
    "Comment choisir le rang r dans LoRA ?",
]


def _call_llm(question: str, context: str) -> str:
    """Appelle le modèle via l'API Groq avec le contexte fourni."""
    import os
    import time

    from groq import Groq

    os.environ["GROQ_API_KEY"] = GROQ_API_KEY
    client = Groq()

    for _ in range(3):
        try:
            response = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT.format(context=context),
                    },
                    {"role": "user", "content": question},
                ],
                temperature=LLM_TEMPERATURE,
                max_tokens=LLM_MAX_TOKENS,
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            logger.warning(
                f"Erreur API Groq dans _call_llm: {e}. Retry dans 15 secondes..."
            )
            time.sleep(15)

    # En cas d'échec total des retries
    return "Erreur : Impossible de récupérer la réponse depuis l'API."


@step(enable_cache=False)
def evaluate_rag(
    collection_name: str = CHROMA_COLLECTION,
    persist_dir: str = CHROMA_PERSIST_DIR,
    eval_questions: List[str] = DEFAULT_EVAL_QUESTIONS,
    top_k: int = DEFAULT_TOP_K,
) -> Annotated[Dict[str, Any], "evaluation_results"]:
    """Évalue le RAG avec Faithfulness, ResponseRelevancy, ContextPrecision."""
    from datasets import Dataset
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithoutReference,
        ResponseRelevancy,
    )
    from ragas.run_config import RunConfig

    logger.info("Évaluation RAGAS sur %d questions...", len(eval_questions))

    # ── Collecter réponses et contextes ──────────────────
    data = {"user_input": [], "response": [], "retrieved_contexts": []}
    for q in eval_questions:
        logger.info("  Collecte : %s", q[:60])
        results = dense_retrieve(
            query=q,
            top_k=top_k,
            collection_name=collection_name,
            persist_dir=persist_dir,
        )
        contexts = [r["content"] for r in results]
        context_str = "\n\n---\n\n".join(contexts)
        answer = _call_llm(q, context_str)
        data["user_input"].append(q)
        data["response"].append(answer)
        data["retrieved_contexts"].append(contexts)

    eval_dataset = Dataset.from_dict(data)

    # ── Configurer RAGAS avec GROQ ──────────────────────
    import asyncio
    import os
    import time

    from langchain_groq import ChatGroq

    os.environ["GROQ_API_KEY"] = GROQ_API_KEY

    class SafeChatGroq(ChatGroq):
        """Wrapper Groq : ajoute délais et retries anti-429."""

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            time.sleep(2)
            for attempt in range(5):
                try:
                    return super()._generate(
                        messages, stop=stop, run_manager=run_manager, **kwargs
                    )
                except Exception as e:
                    logger.warning(
                        f"Groq API error (tentative {attempt + 1}/5): {e}. Attente 30s."
                    )
                    time.sleep(30)
            raise RuntimeError("Groq API inaccessible après 5 tentatives")

        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            await asyncio.sleep(2)
            for attempt in range(5):
                try:
                    return await super()._agenerate(
                        messages, stop=stop, run_manager=run_manager, **kwargs
                    )
                except Exception as e:
                    logger.warning(
                        f"Groq API error (tentative {attempt + 1}/5): {e}. Attente 30s."
                    )
                    await asyncio.sleep(30)
            raise RuntimeError("Groq API inaccessible après 5 tentatives")

    chat_model = SafeChatGroq(
        model=LLM_MODEL,
        temperature=0,
        max_retries=10,
    )
    ragas_llm = LangchainLLMWrapper(cast(Any, chat_model))

    ragas_emb = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )
    )
    # strictness=1 : ResponseRelevancy génère 1 variation au lieu de 3 (défaut).
    # Groq ne supporte pas n > 1 dans l'API — strictness=1 évite de l'envoyer.
    metrics = [
        Faithfulness(llm=ragas_llm),
        ResponseRelevancy(llm=ragas_llm, embeddings=ragas_emb, strictness=1),
        LLMContextPrecisionWithoutReference(llm=ragas_llm),
    ]

    # ── Évaluer ──────────────────────────────────────────
    logger.info("Calcul des scores RAGAS avec Groq...")

    run_config = RunConfig(max_workers=1)

    results = evaluate(
        dataset=eval_dataset,
        metrics=metrics,
        raise_exceptions=False,
        run_config=run_config,
    )
    df = results.to_pandas()

    avg_f = float(df["faithfulness"].mean())
    avg_r = float(df["answer_relevancy"].mean())
    avg_p = float(df["llm_context_precision_without_reference"].mean())

    per_question = []
    for _, row in df.iterrows():
        per_question.append({
            "question": row["user_input"],
            "faithfulness": round(float(row["faithfulness"]), 3),
            "answer_relevancy": round(float(row["answer_relevancy"]), 3),
            "context_precision": round(
                float(row["llm_context_precision_without_reference"]), 3
            ),
        })

    low_faith = df[df["faithfulness"] < 0.8]["user_input"].tolist()
    low_prec = df[df["llm_context_precision_without_reference"] < 0.7][
        "user_input"
    ].tolist()

    output = {
        "avg_faithfulness": round(avg_f, 3),
        "avg_answer_relevancy": round(avg_r, 3),
        "avg_context_precision": round(avg_p, 3),
        "num_questions": len(eval_questions),
        "per_question": per_question,
        "low_faithfulness_questions": low_faith,
        "low_precision_questions": low_prec,
    }

    log_artifact_metadata(
        artifact_name="evaluation_results",
        metadata={
            "avg_faithfulness": avg_f,
            "avg_answer_relevancy": avg_r,
            "avg_context_precision": avg_p,
            "num_questions": len(eval_questions),
            "num_low_faithfulness": len(low_faith),
            "num_low_precision": len(low_prec),
        },
    )
    logger.info(
        "Faithfulness=%.3f  Relevancy=%.3f  Precision=%.3f", avg_f, avg_r, avg_p
    )
    return output
