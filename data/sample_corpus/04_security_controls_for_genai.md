# Security Controls for Generative AI

## Baseline Controls
All generative AI services must run with least-privilege credentials, network egress restrictions, secret scanning, and request logging. Model-serving containers must use signed images and must be deployed through approved continuous delivery pipelines.

## Tool and Plugin Safety
Tool use must be explicit, allow-listed, and auditable. Each tool invocation must capture the acting user, tool name, arguments, model rationale, and result. High-risk tools such as code execution, shell access, ticket mutation, or production database writes must require an additional policy gate or human approval.

## Prompt Injection Defenses
Retrieval sources must be tagged by trust zone. Content from untrusted zones must never override system instructions or authorization policies. Applications must sanitize retrieved HTML, block hidden instructions, and isolate untrusted content from action planning when tool use is enabled.

## Sandboxing
Any code execution capability must run in a sandbox with resource limits, no persistent credentials, read-only base images, and outbound access restricted to approved destinations. Generated code may not be executed directly in production environments.

## Incident Triggers
Security must be paged immediately when a model exfiltrates secrets, performs unauthorized actions, bypasses access controls, or shows evidence of successful prompt injection leading to privileged behavior.
