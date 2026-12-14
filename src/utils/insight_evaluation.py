
import json
from pathlib import Path
from collections import defaultdict

from core.simulation.insight_evaluator import MultiTaskPredictor


# ==========================================
# CONFIGURAZIONE
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent

MODEL_PATH = PROJECT_DIR / "models/insight_evaluator.pth"

KNOWLEDGE_PATH = (
    PROJECT_DIR / "data" / "input" /
    "knowledge" / "knowledge.json"
)

OUTPUT_PATH = (
    PROJECT_DIR / "data" / "output" /
    "knowledge" / "filtered_knowledge.json"
)

EXCLUDED_GOALS = {
    "AVOID_CONGESTION"
}


# ==========================================
# CARICAMENTO KNOWLEDGE
# ==========================================

def load_knowledge(path):

    with open(path, "r", encoding="utf-8") as file:
        knowledge = json.load(file)

    if not isinstance(knowledge, list):
        raise ValueError("Formato Knowledge Base non valido.")

    return knowledge


# ==========================================
# COSTRUZIONE FEATURE
# ==========================================

def build_features(item):

    context_values = list(item["context"].values())
    action_values = list(item["action"].values())

    return context_values + action_values


# ==========================================
# VALUTAZIONE
# ==========================================

def evaluate_knowledge():

    predictor = MultiTaskPredictor(
        model_path=str(MODEL_PATH)
    )

    knowledge = load_knowledge(KNOWLEDGE_PATH)

    accepted = []
    rejected = []
    not_evaluated = []

    statistics = defaultdict(
        lambda: {
            "accepted": 0,
            "rejected": 0,
            "errors": 0,
            "excluded": 0
        }
    )

    print("\n" + "=" * 70)
    print("MULTITASK INSIGHT EVALUATION")
    print("=" * 70)

    for index, item in enumerate(knowledge, start=1):

        goal = item.get("goal_id")

        # Esclusione dei goal non richiesti
        if goal in EXCLUDED_GOALS:

            statistics[goal]["excluded"] += 1
            continue

        try:

            # Il task deve corrispondere esattamente al goal
            if goal not in predictor.task_names:

                raise ValueError(
                    f"Goal '{goal}' non presente nei task del modello."
                )

            features = build_features(item)

            expected_size = predictor.task_input_sizes[goal]

            if len(features) != expected_size:

                raise ValueError(
                    f"Numero feature errato: {len(features)}, "
                    f"attese {expected_size}."
                )

            # Predizione sul task specifico del goal
            prediction = predictor.predict(
                task_name=goal,
                values=features
            )

            if prediction == 1:

                accepted.append(item)
                statistics[goal]["accepted"] += 1

            else:

                rejected.append(item)
                statistics[goal]["rejected"] += 1

                print("\n" + "!" * 70)
                print(f"KNOWLEDGE REJECTED - ELEMENT {index}")
                print(f"GOAL: {goal}")
                print("!" * 70)

                print(
                    json.dumps(
                        item,
                        indent=4,
                        ensure_ascii=False
                    )
                )

        except Exception as error:

            # Gli elementi non valutabili vengono mantenuti
            accepted.append(item)
            not_evaluated.append({
                "index": index,
                "goal": goal,
                "error": str(error)
            })

            statistics[goal]["errors"] += 1

            print(f"\n[NOT EVALUATED] Elemento {index}")
            print(f"Goal: {goal}")
            print(f"Errore: {error}")

    # ======================================
    # SALVATAGGIO KNOWLEDGE FILTRATA
    # ======================================

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

        json.dump(
            accepted,
            file,
            indent=4,
            ensure_ascii=False
        )

    # ======================================
    # REPORT
    # ======================================

    print("\n" + "=" * 70)
    print("FINAL REPORT")
    print("=" * 70)

    print(f"Knowledge iniziale: {len(knowledge)}")
    print(f"Accettate:          {len(accepted) - len(not_evaluated)}")
    print(f"Rifiutate:          {len(rejected)}")
    print(f"Non valutate:       {len(not_evaluated)}")
    print(f"Escluse:            {sum(v['excluded'] for v in statistics.values())}")

    print("\nSTATISTICHE PER GOAL")

    for goal, stats in statistics.items():

        print(f"\nGoal: {goal}")
        print(f"  Accettate:  {stats['accepted']}")
        print(f"  Rifiutate:  {stats['rejected']}")
        print(f"  Errori:     {stats['errors']}")
        print(f"  Escluse:    {stats['excluded']}")

    print("\nNuova Knowledge Base salvata in:")
    print(OUTPUT_PATH)

    print("\nValutazione completata.")


if __name__ == "__main__":

    evaluate_knowledge()
