# Multi-Agent Customer Service Platform — Architecture Guide

> A public AWS sample. The scenario — **AnyCompany Energy**, a fictional UK
> utility — is illustrative only; all names and data are synthetic.

This document describes the system architecture, the agents-as-tools multi-agent
pattern, the request and RAG data flows, the security model, and the cost/ROI
business case.

---

## 1. System Overview

AnyCompany Energy fields roughly **12,000 customer interactions per month** at a
fully-loaded handling cost of **GBP 8.50 per interaction**. The objective of this
sample is to demonstrate an **agentic AI system** that automates the end-to-end
service journey — service triage → billing → scheduling → escalation — and that
can credibly remove **40–60%** of that handling cost.

The system is built with the **Strands Agents SDK** on **Amazon Bedrock**, using
the **agents-as-tools** multi-agent pattern. A single supervisor agent (the
*Intent Router*) classifies each customer query and routes it to one of three
specialist agents, each of which is itself a Strands `Agent` exposed to the
supervisor as a callable tool. A **Bedrock Knowledge Base** (Amazon S3 + Amazon
OpenSearch Serverless) provides Retrieval-Augmented Generation (RAG) for the
billing and escalation specialists. A **Streamlit** app runs the agents in process
and renders a live routing/tool timeline from the Strands callback stream.

Because the orchestration is plain Python on Strands (not the Bedrock Agents
classic multi-agent collaboration API), the exact same code runs locally and
deploys to **Amazon Bedrock AgentCore Runtime** for production scale.

Agents use a **tiered foundation-model strategy**:

- **Supervisor / intent router** — **Anthropic Claude Opus 4.6**
  (`anthropic.claude-opus-4-6-v1`), for the strongest routing/multi-intent
  reasoning at the front door.
- **Specialist agents** (billing, scheduling, escalation) — **Anthropic Claude
  Sonnet 4.6** (`anthropic.claude-sonnet-4-6`), for fast, cost-efficient tool
  execution within a narrow scope.

Both Claude 4.6 models are invoked via **cross-region inference profiles**
(`us.anthropic.*` / `eu.anthropic.*`) because Claude 4.x cannot be invoked
on-demand by bare model id. The geo prefix is auto-detected from the deploy
region (`agents/config.py`). The Knowledge Base uses **Amazon Titan Text
Embeddings V2**.

---

## 2. Architecture Diagram

![Architecture: a serverless multi-agent customer-service platform on Amazon Bedrock. A Streamlit in-process demo sends the user query to a Supervisor / intent router agent running on Amazon Bedrock AgentCore Runtime, which routes to Billing, Scheduling, or Escalation specialist agents. Billing and Escalation ground answers via a Bedrock Knowledge Base (Amazon S3 policy docs ingested and embedded with Titan V2 into Amazon OpenSearch Serverless). Escalation hands off to Amazon Connect. A Bedrock Guardrail intercepts every model call and emits metrics to Amazon CloudWatch.](./architecture.png)

*Editable source: [`architecture.drawio`](./architecture.drawio) — open with [draw.io](https://www.drawio.com/).*

**Numbered flow (matches the badges in the diagram):**

1. A customer query enters through the **Streamlit demo** (which runs the agents in process) and reaches the **Supervisor / intent router**.
2. The supervisor classifies intent (deterministic keyword scorer, **0.34** threshold) and **routes to one specialist** — billing, scheduling, or escalation.
3. The **billing** and **escalation** specialists ground answers via the **Bedrock Knowledge Base** (`retrieve`): Amazon S3 policy docs are ingested and embedded with **Titan Text Embeddings V2** into **OpenSearch Serverless** for vector search. *(Scheduling is stateless — no retrieval.)*
4. The **escalation** specialist opens a ticket and hands off to **Amazon Connect** (human queue).
5. A **Bedrock Guardrail** intercepts **every** model call; agent and guardrail metrics flow to **Amazon CloudWatch**.

The logical component view below details the agents-as-tools wiring and the mock datastore seam:

```mermaid
flowchart TB
    subgraph Client["Demo / Runtime"]
        UI["Streamlit demo (demo/app.py)<br/>runs agents in process<br/>+ live timeline from Strands callbacks"]
    end

    subgraph App["Strands Agents app (agents/)"]
        SUP["Supervisor / intent router<br/>Claude Opus 4.6<br/>tools: classify_intent + 3 specialists"]

        subgraph Specialists["Specialist agents (as tools)"]
            BILL["Billing agent<br/>Claude Sonnet 4.6<br/>lookup_account, check_balance, retrieve"]
            SCHED["Scheduling agent<br/>Claude Sonnet 4.6<br/>check_availability, book_appointment, cancel_appointment"]
            ESC["Escalation agent<br/>Claude Sonnet 4.6<br/>create_ticket, transfer_to_agent, retrieve"]
        end

        DATA["mock_data.py<br/>(deterministic datastore)"]
    end

    subgraph KB["Knowledge Base (RAG)"]
        BKB["Bedrock Knowledge Base"]
        OSS["OpenSearch Serverless<br/>Vector Index (Titan V2)"]
        S3["S3: KnowledgeBaseDocsBucket<br/>billing-faqs / tariff-guide /<br/>policies / service-procedures"]
    end

    GUARD["Bedrock Guardrail<br/>(applied on every model call)"]

    UI -->|supervisor(query) / stream_async| SUP
    SUP -->|classify_intent| SUP
    SUP -->|billing_specialist tool| BILL
    SUP -->|scheduling_specialist tool| SCHED
    SUP -->|escalation_specialist tool| ESC

    BILL -->|retrieve| BKB
    ESC -->|retrieve| BKB
    BKB --> OSS
    S3 -->|sync / ingestion| OSS

    BILL -.-> DATA
    SCHED -.-> DATA
    ESC -.-> DATA

    GUARD -.-> SUP & BILL & SCHED & ESC
```

---

## 3. Components

### 3.1 Supervisor — Intent Router (`agents/supervisor.py`)
- A Strands `Agent` (Claude Opus 4.6) whose tools are `classify_intent` plus the
  three specialist agents wrapped as tools (`billing_specialist`,
  `scheduling_specialist`, `escalation_specialist`).
- `classify_intent` (`agents/intent.py`) uses a deterministic keyword/heuristic
  scorer across BILLING / SCHEDULING / ESCALATION and returns
  `{intent, confidence, recommended_agent, reasoning}`. A normalised top score
  below **0.34** yields UNKNOWN, and the supervisor asks a clarifying question.
  Measured on the labelled routing set (`evals/routing_set.jsonl`), it routes
  34 of 59 single-intent messages and 3 of 16 emergency or vulnerable-customer
  messages correctly (see `docs/testing-guide.md`); the supervisor model weighs
  it with its own judgement.
- The supervisor routes by **calling the matching specialist tool** and
  synthesises the specialists' output into one customer-facing reply.

### 3.2 Billing agent (`agents/specialists.py`) — RAG-enabled
- Tools: `lookup_account(account_number)` (profile), `check_balance(account_number)`
  (`balance_gbp`, `due_date`, `last_payment`, `status`), and `retrieve` (RAG).
- Uses the Knowledge Base (via `retrieve`) for tariff/policy/billing questions.

### 3.3 Scheduling agent (`agents/specialists.py`)
- Tools: `check_availability(appointment_type, postcode, preferred_date?)`,
  `book_appointment(account_number, slot_id, contact_phone)` (`APPT-######`),
  `cancel_appointment(booking_reference)`. `appointment_type` ∈ {`METER_READING`,
  `ENGINEER_VISIT`, `LEAK_INVESTIGATION`, `EV_CHARGER_INSTALL`}.

### 3.4 Escalation agent (`agents/specialists.py`) — RAG-enabled
- Tools: `create_ticket(account_number, issue_summary, category, priority?)`
  (`TKT-######`; category/priority → `sla_hours`, with VULNERABILITY/CRITICAL → 2,
  HIGH → 8, MEDIUM → 24, LOW → 72), `transfer_to_agent(ticket_id, reason,
  account_number?)` (simulated **Amazon Connect** handoff, queue/team inferred
  from the reason, `connect_contact_id` `CT-` + 8 hex), and `retrieve` (RAG) for
  authoritative redress-scheme contacts (Energy Ombudsman / CCW).

### 3.5 Tools & datastore (`agents/tools.py`, `agents/session.py`, `agents/mock_data.py`)
The `@tool` functions are plain Python (no Lambda packaging) that delegate to the
deterministic in-memory datastore in `agents/mock_data.py`. Slot ids, booking
references, ticket ids and transfer ids are derived deterministically so the
`testing-guide.md` scenarios reproduce the same *shapes* every run.
`mock_data.py` is the integration seam that the `tools.py` `@tool` functions
delegate to, so replacing it with real CRM/billing/scheduling clients (and
enforcing account-scoped authorization there too — see the top-level README
"Production hardening") is the single, intended swap point for a production build.

**Account access.** Every tool that reads or acts on an account first checks
that the conversation has a signed-in account (`agents/session.py`), and fails
closed if not, with one exception for safety: with nobody signed in,
`create_ticket` still raises an emergency (`SUPPLY_ISSUE` at `CRITICAL`),
recorded against no account, and `transfer_to_agent` can hand only such a case to
a person. Account numbers are compared in their stored form (`ACC-NNNNNN`).
Then:

- `lookup_account`, `check_balance`, `book_appointment` and `create_ticket`
  compare the requested account with the signed-in one before reading anything,
  refuse any other with one fixed `ACCESS_DENIED` payload (the same whether or
  not that account exists), and use the signed-in account, not the model's
  argument, for the lookup or action.
- `cancel_appointment` and `transfer_to_agent` look the booking or ticket up
  *within* the signed-in account (`mock_data.get_booking` / `get_ticket` take the
  account), so one on another account and an unknown one both get
  `BOOKING_NOT_FOUND` / `TICKET_NOT_FOUND`. A real backend should scope the
  lookup the same way. `transfer_to_agent`'s optional `account_number` must also
  match, or it gets `ACCESS_DENIED`.

`check_availability` takes a postcode, not an account, so it isn't checked.

### 3.6 Guardrail (`agents/config.py` + CDK)
The Bedrock Guardrail is provisioned by the CDK stack and applied on **every**
model invocation via the Strands `BedrockModel` (`guardrail_id` /
`guardrail_version`) — content filters, `FINANCIAL_ADVICE` denied topic, PII
ANONYMIZE on output (phone/email/card/sort-code) and prompt-attack detection. Contextual
grounding filters are configured at 0.7 but not evaluated, because the requests
carry no tagged grounding source, and guardrails on Converse don't evaluate tool
results (see the top-level README "What the guardrail doesn't cover"). The
`retrieve` tool (`agents/knowledge_base.py`) also applies the guardrail itself,
with `ApplyGuardrail`, to each retrieved passage before the specialist sees it.
Soft, context-dependent behavior (competitors) is **instructed** via the agent
system prompts — a behavioral instruction, not enforcement. Other customers' data
is refused by the account tools themselves (§3.5); a guardrail can't see who is
signed in.

### 3.7 Knowledge Base + storage (CDK)
- **S3 bucket** holds the four markdown documents (deployed via
  `BucketDeployment`).
- **Bedrock Knowledge Base** chunks (fixed-size 500 tokens / 20% overlap) and
  embeds them with **Titan V2** into an **OpenSearch Serverless** vector index
  (provisioned by `cdklabs.generative-ai-cdk-constructs`).
- A **sync** (ingestion) is run after deploy to populate the index (console →
  Knowledge Base → data source → **Sync**).

### 3.8 MCP server (`mcp_server/`)
A small MCP server shares the three read-only tools (`lookup_account`,
`check_balance`, `check_availability`) with MCP clients over stdio. It lists the
Strands tools' own names, descriptions and input schemas, marked read-only, and
runs each call through the same tool code with the signed-in account in the
invocation state, so the account check and its payloads are the same as in the
agents. The account is set once per server process (`--account`), by whoever
starts it; a shared deployment would take it from each caller's verified token
over MCP's HTTP transport (not built here). Tools that change data stay in the
specialists (see the README "MCP server").

### 3.9 Runtime
- **Demo:** `demo/app.py` imports `agents.supervisor.build_supervisor`, runs the
  supervisor in process, and uses a shared Strands **callback handler** to render
  the per-turn routing/tool timeline. Its **Signed in as** selector stands in for
  a real sign-in and sets the conversation's account.
- **Production:** the same supervisor deploys to **Amazon Bedrock AgentCore
  Runtime** via a thin `@app.entrypoint` wrapper that takes the account from the
  caller's verified identity (see the README "Production deployment").

---

## 4. Request Flow (agents as tools)

1. The customer types a message. The demo calls `supervisor(message)` (or
   `supervisor.stream_async(message)` for streaming) on the supervisor it built
   for this conversation with `build_supervisor(session_account=...)`.
2. The supervisor calls `classify_intent` to get an explicit intent + confidence
   + reasoning.
3. The supervisor **calls the matching specialist tool** (e.g.
   `billing_specialist`). Internally that invokes the specialist `Agent` with the
   signed-in account as Strands invocation state (a nested agent doesn't inherit
   it), and the specialist runs its own tool loop (e.g. `check_balance`, which
   checks that account, or `retrieve` for RAG).
4. The specialist returns its answer to the supervisor as the tool result.
5. The supervisor synthesises the final customer-facing reply.
6. The Strands callback handler captures the whole nested timeline (classify →
   route → specialist tool calls + results), which the Streamlit sidebar renders.

For low-confidence/UNKNOWN input the supervisor does not route and instead asks a
clarifying question.

---

## 5. RAG Data Flow (billing/tariff question)

```mermaid
sequenceDiagram
    participant U as Customer (Streamlit)
    participant S as Supervisor
    participant B as Billing agent (tool)
    participant KB as Knowledge Base
    participant OSS as OpenSearch Serverless
    participant G as Bedrock Guardrail

    U->>S: "What is the Economy 7 tariff?"
    S->>S: classify_intent -> BILLING
    S->>B: call billing_specialist tool
    B->>KB: retrieve("Economy 7 tariff")
    KB->>OSS: vector search (Titan V2 embedding)
    OSS-->>KB: top-k matching chunks
    KB-->>B: passages from tariff-guide.md
    B->>G: ApplyGuardrail (each passage)
    G-->>B: passages as is, masked, or withheld
    B-->>S: grounded answer
    S-->>U: final answer
```

**Ingestion (one-time / on document change):** S3 documents → Knowledge Base
**Sync** → Bedrock chunks each markdown file → Titan V2 embeds each chunk →
vectors written to the OpenSearch Serverless index. At query time the `retrieve`
tool (`agents/knowledge_base.py`) fetches up to 10 chunks scoring at least 0.4,
screens them with the guardrail (`ApplyGuardrail`) when one is configured, and
the specialist grounds its
answer in the passages that pass, reducing hallucination. A failed search comes
back to the specialist as a tool error, not as an empty result.

---

## 6. Security Model

- **Guardrail on every call.** The Strands `BedrockModel` applies the Bedrock
  Guardrail to every supervisor/specialist invocation — this enforces content
  policies on model input and output, PII masking on output, and prompt-attack
  detection on input.
  It doesn't evaluate tool results, so when a guardrail is configured the
  `retrieve` tool screens each retrieved passage itself with `ApplyGuardrail`,
  withholding any the guardrail blocks. Account records from the other tools
  aren't screened, and contextual grounding isn't evaluated.
- **Account scoping is enforced in the tools.** The app or entrypoint sets the
  signed-in account once per conversation (`build_supervisor(session_account=...)`);
  it reaches the tools as Strands invocation state, which the model never sees,
  and every tool that reads or acts on an account refuses any other account with
  a fixed payload that reveals nothing about it (`ACCESS_DENIED`, or
  `BOOKING_NOT_FOUND` / `TICKET_NOT_FOUND` for bookings and tickets; §3.5). With
  no signed-in account they fail closed, except that an emergency case can still
  be raised (with no account) and handed to a person. The system prompts tell the agents the rule
  and how to explain a refusal, but don't enforce it. What it relies on: the
  account the app passes in. The demo's sign-in is simulated; production must set
  it from real authentication, and the systems behind the tools should enforce
  the same rule.
- **Prompt-injection surface.** The agents-as-tools pattern forwards free-text
  customer input into nested specialist agent loops, which is an inherent
  prompt-injection surface. It is mitigated by (a) the specialists' only tools
  being harmless in-memory mock data with no file/network/shell/exec sinks, and
  (b) the guardrail's prompt-attack filter. On model calls it screens customer
  input, not tool results; the `retrieve` tool screens retrieved knowledge-base
  passages itself, and account records stay unscreened. **In production the
  guardrail must be enabled** (`GUARDRAIL_ID` set) — injection resistance relies
  on it.
- **IAM (runtime).** The principal running the agents needs
  `bedrock:InvokeModelWithResponseStream` / `bedrock:InvokeModel` on the
  inference profiles, `bedrock:ApplyGuardrail` on the guardrail, and
  `bedrock:Retrieve` on the Knowledge Base. On AgentCore Runtime these are granted
  to the runtime execution role.
- **Knowledge Base role (CDK).** A dedicated role grants the Knowledge Base read
  access to the S3 bucket and read/write to the OpenSearch Serverless collection;
  the OpenSearch data-access policy is scoped to that role.
- **Vector store network access.** The OpenSearch Serverless collection has no
  public network access: Bedrock reaches it through AWS service private access
  (`SourceServices: bedrock.amazonaws.com`), and the index-creation Lambda
  through an OpenSearch Serverless VPC endpoint in a VPC with no internet gateway
  or NAT. Its security groups allow only HTTPS from the Lambda to the endpoint.
  The collection is encrypted with an AWS owned key.
- **S3 hardening.** The docs bucket blocks all public access, uses SSE-S3
  encryption, and (for easy demo teardown) `removal_policy = DESTROY` +
  `auto_delete_objects = True`.
- **No customer PII.** The datastore is in-memory and synthetic. A production
  deployment would replace it with an authenticated billing/CRM integration and
  add encryption in transit, KMS CMKs, audit logging and access controls.
- **MCP server.** `mcp_server/` serves only read-only tools, over stdio (no
  network port), with the same account check as the agents. Locally, the
  account comes from the `--account` the client is configured with, which
  stands in for a real sign-in.
- **Transport.** All service calls use AWS SigV4 over TLS.

---

## 7. Cost / ROI Business Case

| Metric | Value |
|---|---|
| Interactions per month | 12,000 |
| Cost per interaction (fully loaded) | GBP 8.50 |
| Current annual handling cost | 12,000 × 8.50 × 12 = **GBP 1,224,000** |
| Target automation / deflection | 40–60% |
| Projected annual saving | **GBP 489,600 – 734,400** |

The capstone targets a **40–60% cost reduction (~GBP 400–600K/year)**. The 40%
case (~GBP 490K/year) is the conservative planning figure; the 60% case
(~GBP 734K/year) is the stretch target once routing accuracy and tool coverage
mature.

**Where the savings come from:**
- **Tier-1 deflection** — balance lookups, tariff/policy questions and appointment
  booking are fully automated.
- **Faster handling** — agentic triage routes complex contacts to the right team
  immediately (Connect transfer), reducing transfers and handle time.
- **24/7 availability** — automated handling outside staffed hours.
- **Consistency & compliance** — RAG-grounded answers keep responses aligned with
  published tariffs and policies.

**Running cost (offsetting):** Bedrock model usage (Claude Opus 4.6 for routing +
Claude Sonnet 4.6 for the specialists + Titan embeddings), guardrail text units
(model calls plus the `retrieve` tool's passage checks), OpenSearch Serverless
OCUs, and S3 are small relative to the labour savings; the tiered model choice
keeps the bulk of token volume on the cheaper Sonnet tier while reserving Opus for
the single routing decision. On AgentCore Runtime, compute is billed for actual
agent execution. Even at the conservative 40% deflection the net benefit is
strongly positive.

---

## 8. Related Documents
- [docs/README.md](./README.md) — setup and deployment guide.
- [docs/testing-guide.md](./testing-guide.md) — test scenarios.
- [Top-level README](../README.md) — project overview.
