# Model Risk Management Standard

## Objective
This standard defines validation, monitoring, and change-control requirements for analytical models, classical machine learning systems, and large language model applications.

## Validation Frequency
Tier 1 models must be validated annually. Tier 2 models must be validated every six months. Tier 3 models must undergo independent validation before launch and at least every quarter thereafter. Any material model change, prompt template change that alters decision logic, or retrieval configuration change that affects evidence selection requires re-validation.

## Required Validation Artifacts
Validation packages must include the training or prompt specification, evaluation datasets, baseline comparisons, fairness or bias analysis where applicable, error analysis, stress tests, and rollback procedures. For retrieval-augmented systems, validators must review retrieval recall, re-ranking quality, groundedness, citation correctness, and failure mode handling.

## Performance Thresholds
Model owners must define service-level thresholds before launch. For RAG systems, teams must set targets for retrieval recall at k, grounded answer rate, citation precision, refusal precision, and p95 latency. If any threshold is breached for two consecutive reporting periods, the service owner must open a remediation plan within five business days.

## Change Management
Every deployment must be linked to an immutable release identifier. Prompt-only changes are not exempt from review. Changes to chunking, retrieval fusion, reranker, safety policies, or answer post-processing are considered material when they can change user-visible outcomes.
