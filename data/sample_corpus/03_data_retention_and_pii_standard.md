# Data Retention and PII Standard

## Scope
This standard governs training data, retrieval corpora, prompts, model outputs, feedback logs, and evaluation traces for AI systems.

## Data Minimization
Teams must minimize collection of personally identifiable information and sensitive data. Retrieval corpora should exclude secrets, payment card data, raw medical records, and unrestricted customer support transcripts unless a documented exception is approved.

## Retention Rules
Prompt and response logs for production assistants may be retained for up to 30 days by default when used for abuse monitoring and debugging. Annotated feedback records may be retained for up to 180 days for quality improvement. Evaluation traces that contain user content must be de-identified before long-term storage. Training datasets containing regulated personal data require a documented retention schedule and deletion workflow approved by privacy.

## User Requests and Deletion
Systems must support deletion or suppression workflows for records tied to a verified user request when the retained data contains personal data. Deletion requests must be acknowledged within five business days and completed within 30 days unless a legal hold applies.

## Access Controls
Access to raw prompt logs and feedback traces is restricted to approved engineering, trust and safety, and privacy personnel. Access reviews must occur quarterly.
