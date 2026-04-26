# AI Governance Policy

## Purpose
This policy establishes the minimum governance controls for machine learning and generative AI systems used by the enterprise. It applies to externally facing products, internal copilots, workflow automation, and decision support systems that influence pricing, credit, employment, healthcare, safety, or legal outcomes.

## Risk Tiering
Every AI system must be classified before development begins. Tier 1 covers low-impact productivity tools that do not use customer data and do not automate business decisions. Tier 2 covers systems that summarize internal documents, support analysts, or interact with employees. Tier 3 covers externally facing assistants, systems that can execute tools or code, and any model that materially influences high-impact decisions.

## Mandatory Review Gates
Tier 2 and Tier 3 systems require architecture review, data review, and launch approval. A red-team review is mandatory before launch when any of the following conditions are true: the system is externally facing, the system can call tools or execute code, the system affects a high-impact decision, the system uses a new model family, or the system handles regulated data in a novel workflow. Red-team review evidence must include prompt-injection testing, indirect prompt-injection testing, jailbreak attempts, unsafe content tests, and harmful tool-use simulations.

## Human Oversight
High-impact decisions may not be made solely by model output. A qualified human reviewer must be able to inspect the evidence, understand the recommendation rationale, and override the model. Auto-approval is prohibited for hiring, credit, underwriting, diagnosis, treatment, claims denial, and law-enforcement workflows.

## Launch Requirements
Before launch, the model owner must publish a model card, complete a privacy assessment, complete a threat model, define rollback criteria, and register the service in the centralized AI inventory. Launch approval requires sign-off from engineering, product, security, privacy, and the designated risk owner.

## Monitoring
Post-launch monitoring must track latency, failure rate, hallucination rate, citation coverage, policy violations, and escalation volume. Tier 3 systems must be reviewed weekly for the first month and monthly thereafter. Material drift, unsafe outputs, or unauthorized tool actions must trigger incident response.
