# AI Incident Response Runbook

## Severity Definitions
Severity 1 incidents involve confirmed unauthorized actions, exposure of regulated data, harmful decision automation, or broad customer impact. Severity 2 incidents involve repeated unsafe outputs, material hallucinations in externally facing systems, or control failures that could lead to significant user harm.

## Initial Response
The service owner must acknowledge a Severity 1 or Severity 2 incident within 15 minutes. Containment actions should start within one hour and may include disabling tool use, restricting traffic, reverting the model or prompt version, or temporarily disabling the product surface.

## Escalation
Severity 1 incidents require immediate notification to security, privacy, legal, communications, and executive incident management. If regulated data is involved, the privacy lead determines whether regulatory notice obligations apply. Customer support must receive a response playbook before public messaging begins.

## Investigation
The investigation must preserve prompts, retrieved evidence, model version, configuration hashes, tool-call traces, user identifiers when permitted, and remediation steps. Root-cause analysis should distinguish retrieval failure, guardrail failure, tool authorization failure, model hallucination, or operator error.

## Postmortem
A written postmortem is required within five business days for Severity 1 incidents and ten business days for Severity 2 incidents. Corrective actions must include owner, due date, and measurable control improvements.
