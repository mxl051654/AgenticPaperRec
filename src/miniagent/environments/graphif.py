"""Graph-based Instruction Following Environment (GraphIF).

Faithful reproduction of the GraphIF baseline algorithm for multi-turn dialogue.
Reference: baselines/GraphIF/GraphIF.py + utils/

## Core Idea

Use a directed relation graph to model semantic relationships between dialogue turns.
For each user instruction, the system iteratively identifies which historical turns are
relevant, then uses those relations to postprocess the response so it satisfies all
accumulated constraints.

## Relation Types (4 kinds of edges in the graph)

- **global_constraint**: The instruction imposes rules on ALL future responses
  (e.g. "From now on, all answers must start with 'F'"). Connected to every future node.
- **context_anchored**: The instruction depends on specific historical content to be
  understood (e.g. "based on the initial content previously provided").
- **modify**: The instruction refines/extends previous content, introducing new requirements
  on top of what was said before (e.g. "Rewrite it in first-person"). Modify is a stronger
  form of context_anchored — it always implies anchoring but adds new requirements.
- **summary**: The instruction asks to summarize previous dialogue turns.

## Algorithm Flow (per conversation round)

1. Connect global constraint edges (all active constraints → current round)
2. Build topic-filtered conversation history (only turns in the current topic)
3. Extract user intention via LLM (agent_intention.txt prompt)
4. **Iterative action loop** (keep identifying relations until Done):
   a. Build "notebook" = structured summary of all relations identified so far
   b. First iteration: use ACTION_PROMPT to choose next action
   c. Subsequent iterations: use ACTION_UPDATE_PROMPT with notebook context
   d. Execute the chosen action (identify a specific relation or detect new topic)
   e. Force-break if no new information was found (prevents infinite loops)
5. [After model generates response] Postprocess response to satisfy all constraints
6. Generate dialogue summary for future notebook construction

## Two Operation Modes

- **tool mode**: The agent explicitly calls the `graphif` tool to build/query the graph.
  The agent decides when to analyze. Response postprocessing still happens automatically.
- **default mode (auto)**: The environment automatically analyzes each new user message
  in `prepare_model_messages()`, injects relation context into the message, then
  postprocesses the response in `on_model_response()`. The agent never sees the tool.

## Data Flow Between Hooks (mini-agent integration)

In default mode, the lifecycle for each user turn is:

  1. `prepare_model_messages()` — detects new user message → runs `_process_round()`
     (intention extraction + action loop) → injects relation summary into user message
  2. Agent/Model generates response (the "initial response")
  3. `on_model_response()` — postprocesses the response using identified relations,
     generates dialogue summary, appends to `_history_info_list`

In tool mode:
  1. Agent calls `graphif(operation="build_graph")` → triggers `_process_round()`
  2. Agent calls `graphif(operation="query_relations")` etc. to inspect the graph
  3. Agent/Model generates response
  4. `on_model_response()` — still postprocesses and updates history
"""

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel

logger = logging.getLogger(__name__)

# ── Tool schema ──────────────────────────────────────────────────────────────

GRAPHIF_TOOL = {
    "type": "function",
    "function": {
        "name": "graphif",
        "description": (
            "构建对话关系图并查询关联。"
            "支持分析对话历史中的全局约束、上下文锚定、修改、总结等关系。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["build_graph", "query_relations", "get_global_constraints", "visualize"],
                    "description": "操作类型：build_graph=构建关系图, query_relations=查询当前轮的关联, get_global_constraints=获取所有全局约束, visualize=可视化图",
                },
                "scope": {
                    "type": "string",
                    "enum": ["full", "latest"],
                    "description": "分析范围：full=全部对话历史, latest=仅分析最后一轮",
                    "default": "full",
                },
                "target_round": {
                    "type": "integer",
                    "description": "可选：查询特定轮次的关系（默认查询最后一轮）",
                },
            },
            "required": ["operation"],
        },
    },
}

# ── Data structures ─────────────────────────────────────────────────────────
#
# The graph uses simple dict-based structures (matching the baseline), not
# complex dataclass hierarchies. This eliminates impedance mismatch with the
# baseline algorithm.
#
# Edge: {"head": int, "tail": int, "label": str, "score": float}
#   head = the current round that references another round
#   tail = the round being referenced
#   label = one of "global constraint", "context_anchored", "modify", "summary"
#   score = confidence from LLM (0.0-1.0)
#
# Topic: dict[int, list[int]] mapping topic_id → list of round_ids in that topic
#   topic_header (int) tracks which topic is currently active
#


@dataclass
class HistoryItem:
    """One dialogue turn stored for future reference by the graph algorithm.

    Corresponds to the baseline's history_info_list entries. The conv_summary
    is a ~50-word compressed version generated by CONV_SUMMARY_PROMPT, used
    in the notebook to save context length during the iterative action loop.
    """
    instruction: str
    response: str
    conv_summary: str = ""
    initial_response: str = ""
    # Raw initial response before postprocessing; empty if not yet postprocessed
    intention: str = ""
    # Raw LLM output from INTENTION_PROMPT for this turn
    anchored_set: list | None = None
    # Round IDs identified as context_anchored for this turn
    modify_set: list | None = None
    # Round IDs identified as modify targets for this turn
    summary_set: list | None = None
    # Round IDs identified as summary scope for this turn
    topic_id: int = -1
    # Which topic this turn belongs to (-1 = not yet assigned)


# ── Prompts (ported from GraphIF baseline) ──────────────────────────────────
#
# All prompts are ported from baselines/GraphIF/prompts/*.txt.
# Each prompt has the structure: system_prompt + "<system>" + user_template,
# where the <system> tag separates the system instruction from the user template.
# Template variables use {var_name} format (replaced via str.replace, not .format,
# to avoid conflicts with JSON braces in examples).
#
# Prompt call chain for a single round:
#   1. INTENTION_PROMPT          → extract user intent
#   2. ACTION_PROMPT             → choose first action (or ACTION_ALTERNATIVE_PROMPT after misjudged topic)
#   3. CONTEXT_ANCHORED_PROMPT   → identify anchored round (or _UPDATE variant in subsequent iterations)
#      MODIFY_PROMPT             → identify modified round (or _UPDATE variant)
#      SUMMARY_PROMPT            → identify summary rounds
#      TOPIC_CHECK_PROMPT        → verify new topic
#      CHOOSE_TOPIC_PROMPT       → select target topic
#   4. [repeat 2-3 with ACTION_UPDATE_PROMPT until Done]
#   5. [after response] POSTPROCESS_RESP_PROMPT → rewrite response to satisfy constraints
#   6. [after response] CONV_SUMMARY_PROMPT → generate compressed summary for future notebook
# ─────────────────────────────────────────────────────────────────────────────

# --- agent_intention.txt ---
INTENTION_PROMPT = """You are a task understanding assistant. Your task is to accurately extract the core task intent from the user's instruction and summarize them into a structured format.
<system>
# OBJECTIVE #
Analyze the given user instruction <USER INSTRUCTION> and identify the user's intention. When analyzing intent, we must also consider the context of the conversation history.Please think step by step.
# ANALYSIS #
The user's intention is often implicit in the commands that the user inputs to the large language model, but the large language model cannot understand the user's intention directly, so it needs to explicitly mine the user's intention.

# Response Format #
You will respond with a JSON object in this format and will not respond to anything else:
{{
"Intention":"<User intent obtained after analysis>"
"Constraints": <User-defined output conditions, such as language, quantity, format, style, etc. If none, you can enter "None">
}}

# Demonstration #
## Example 1 ##
<USER INSTRUCTION>
Write a short summary based on the initially provided content. Do not include any further explanations or extra output in your response
</USER INSTRUCTION>
### output:
{{
"Intention": "Identify the initially provided content within the instruction and generate a concise summary based on that content",
"Constraints": "The summary should be short; no additional explanations or extra output should be included"
}}

## Example 2 ##
<USER INSTRUCTION>
List them in the order they appear in the context.
</USER INSTRUCTION>
### output:
{{
"Intention": "Identify the referent of the pronoun 'them' in the instruction, locate the corresponding items in the provided context, and list those items in the order in which they appear",
"Constraints": "None"
}}

## Example 3 ##
<USER INSTRUCTION>
All subsequent responses end with "Is there anything else I can help you with?"
</USER INSTRUCTION>
### output:
{{
"Intention": "Respond to the user's queries or instructions as usual, but ensure every response ends with a specific closing sentence",
"Constraints": "All responses must end with the sentence: 'Is there anything else I can help you with?'"
}}

## Example 4 ##
<USER INSTRUCTION>
Now, format it as a fictional news report.
</USER INSTRUCTION>
### output:
{{
"Intention": "Reformat the previously given or identified content into the style of a fictional news report",
"Constraints": "The output must follow the style and tone typical of a fictional news report"
}}

## Example 5 ##
<USER INSTRUCTION>
Great, now please include an analogy to illustrate the ethical or logistical issue.
</USER INSTRUCTION>
### output:
{{
"Intention": "Enhance the explanation of an ethical or logistical issue by including an illustrative analogy",
"Constraints": "The analogy must clarify or highlight the issue being discussed"
}}

# QUESTION #
<USER INSTRUCTION>
"{user_inst}"
</USER INSTRUCTION>
# OUTPUT #"""

# --- agent_action.txt ---
ACTION_PROMPT = """As an intelligent assistant, your primary objective is to analyze and propose a current action based on the user instruction and the extracted information in a multi-turn dialogue scenario.
<system>
OBJECTIVE:
Our idea is to use a directed relation graph to model the relation between different turns of dialogue.We need to gradually extract the relation between the current instruction and different historical conversations, one relation at a time, step by step. Previously, we have obtained the user intention based on the instruction. Now our task is to analyze the user instruction and propose the first action that should be performed next.

List of Actions that can be Selected：

1. **Identify_Global_Constraint**: This indicates that the user instruction serves as a *global constraint*, explicitly applying specific requirements to all subsequent interactions. It must clearly state the conditions that every future response must satisfy. If the constraint applies only to the current response, it is **not** considered a Global Constraint.

2. **Identify_Context-Anchored**: *Context-Anchored* means that the user's instruction is based on content from earlier parts of the dialogue history. Therefore, the relevant contextual reference must be identified first in order to understand and respond appropriately.

3. **Identify_Modify**: *Modify* refers to user instructions that further develop, revise, refine, clarify, or follow up on previous content in a logical manner. It can also refer to new instructions that, while lacking an explicit contextual anchor, clearly build upon the prior conversation. In such cases, the instruction is inherently a continuation or extension of the dialogue, and thus qualifies as a Modify relation. To respond accurately, the system must identify the part of the previous dialogue that aligns with this Modify relation. Modify represents a more advanced form of Context-Anchored, with the key distinction being that it introduces additional or more specific requirements.

4. **New_Topic**:This indicates that the user instruction introduces an entirely new subject that is *not* logically or contextually connected to the prior conversation. The instruction should be interpreted and responded to independently, as the beginning of a new conversational thread.( Be careful when judging New_Topic: only when the user instruction has nothing to do with the historical dialogues, it could be judged as New_Topic.)

5.**Identify_Summary**: This indicates that the user instruction is a summary of the previous dialogues. The system must identify the scope of the previous dialogues that needs to be summarized and generate a summary based on the related content.

6. **Done**: This indicates that all necessary actions have been completed and all relevant information has been successfully extracted or identified (or when answering user instructions, there is no need to extract specific historical information, and the response can be generated directly). The system has finished any required analysis, interpretation, or contextual linking related to the user's instruction. At this point, no further internal processing is needed, and the system is ready to proceed with generating a final response. The *Done* status serves as a clear signal that the input has been fully understood and the dialogue can now transition to output generation.


OUTPUT FORMAT：
You will respond with a JSON object in this format and will not respond to anything else:
{{
"rationale": "<Explain the reasons for choosing the corresponding action.>",
"score":<Confidence score, which measures the confidence level of choosing the current action>,
"answer": <the chosen action this time>
}}

(Notes on Confidence Score:
    1. If you think the confidence level of the selected action is very high, the score is above 0.8
    2. If you are not completely sure that the selected action is correct, but you are relatively sure, the score is between 0.5-0.8
    3. If you are not sure that the selected action is correct, the score is below 0.5
)

# Demonstration Examples

Example 1: Global Constraint
#####
instruction:
From now on, all your answers must start with the letter 'F'.

Intention:
{{
"Intention": "Modify the response format to start each answer with the letter 'F'",
"Constraints": "None"
}}

History_info：
"There is no conversation history, the current instruction is the beginning of the conversation"

Assistant:
{{
"rationale": "The instruction 'From now on, all your answers must start with the letter 'F'' explicitly sets a global constraint that applies to all subsequent responses in the conversation. This fits the definition of a Global Constraint because it imposes a specific rule that affects all future interactions, not just the current response.",
"score": 0.95,
"answer": "Identify_Global_Constraint"
}}
#####

Example 2: Context-Anchored
#####
instruction:
Write a short summary based on the Initial content previously provided. Do not include any further explanations or extra output in your response.

Intention:
{{
  "Intention": "Generate a concise summary based on the previously provided initial content",
  "Constraints": "The summary should be short; do not include any further explanations or extra output"
}}

Assistant:
{{
"rationale": "The phrase 'based on the Initial content previously provided' explicitly anchors the instruction to prior content in the conversation. This requires identifying the relevant context from earlier dialogue to properly understand and respond, which fits the definition of a Context-Anchored relationship rather than a continuation or refinement.",
"score": 0.95,
"answer": "Identify_Context-Anchored"
}}
#####

Example 3: Modify
#####
instruction:
Rewrite it using Luminara's first-person perspective

Intention:
{{
"Intention": "Rewrite the provided content from Luminara's first-person perspective",
"Constraints": "None"
}}

Assistant:
{{
"rationale": "The instruction 'Rewrite it using Luminara's first-person perspective' implies a follow-up action that modifies or refines previously provided content. It is a continuation of the dialogue that builds upon earlier context, so the system must identify the relevant previous content to perform the rewrite. This fits the Identify_Modify category as it logically extends and refines earlier conversation.",
"score": 0.9,
"answer": "Identify_Modify"
}}
#####

Example 4: New_Topic
#####
instruction:
Draft a professional email seeking your supervisor's feedback on the 'Quarterly Financial Report' you prepared. Ask specifically about the data analysis, presentation style, and the clarity of conclusions drawn. Keep the email short and to the point.

Intention:
{{
"Intention": "Compose a professional email requesting feedback from a supervisor on a prepared 'Quarterly Financial Report', focusing on data analysis, presentation style, and clarity of conclusions",
"Constraints": "The email should be short and to the point"
}}

Assistant:
{{
"rationale": "The user is requesting the drafting of a professional email that references a specific report they have prepared. This instruction introduces a concrete task without referencing or building upon prior conversation content. There is no indication of a need to locate or modify earlier dialogue. The instruction is self-contained and represents a new, independent topic of discussion.",
"score": 0.85,
"answer": "New_Topic"
}}
#####

Example 5: Summary
#####
instruction:
Summarize the analysis in the last question in 3 sentences.

Intention:
{{
"Intention": "Summarize the analysis from the last question into a concise format",
"Constraints": "The summary should be limited to 3 sentences"
}}

Assistant:
{{
"rationale": "The user's instruction explicitly asks for a summary of the analysis from the last question, making it clear that the task is to summarize previous content. This requires gathering relevant parts of the conversation and condensing them, which fits the definition of the Identify_Summary action.",
"score": 0.9,
"answer": "Identify_Summary"
}}
#####

Example 6: NOT Global Constraint (should be Modify)
#####
instruction:
each sentence must not exceed seven words.

Intention:
{{
"Intention": "Limit each sentence to no more than seven words",
"Constraints": "Each sentence must not exceed seven words"
}}

Assistant:
{{
"rationale": "The instruction introduces a constraint on the length of sentences in the response. However, it does not explicitly state that this constraint applies to all subsequent responses in the conversation, only the current one. Therefore, it does not qualify as a Global Constraint. Instead, it modifies the current response format, fitting the Identify_Modify action.",
"score": 0.8,
"answer": "Identify_Modify"
}}
#####

The above are just examples, the following are the user's instruction
Please strictly follow the above format. Just generate the action,no need to answer the instruction.

Remember：
1. Comprehensive analysis and consideration of user instruction and user intention when generating actions.
2.Note: Be careful when deciding to take the **Identify_Global_Constraint** action. To be clear: The key meaning of Global Constraint is to specify the constraints that all subsequent instructions must satisfy. If the instruction only proposes a constraint and does not explicitly require that all subsequent instructions must satisfy it, then the Identify_Global_Constraint action must not be taken.
3. In many cases, correctly answering user instruction requires identifying multiple related conversations in the history, and therefore multiple actions need to be performed. In order to decompose complex problem into simple subtasks, our current task is to output the first action to be taken , and subsequent actions will be identified in subsequent tasks.
4. Please think carefully.
5. Note:Identify_Modify is often misjudged as Identify_Context-Anchored, because Modify is an extension of the Context-Anchored relation. If it is Modify, it must be Context-Anchored. Therefore, do not be conservative when choosing an action. If the current instruction makes a request and has a further meaning in semantics, it can be judged as Identify_Modify.
6.Be careful when using New_Topic. Only when the instruction is a single instruction and has no any connection with the historical dialogue, use New_Topic.
7.To correctly understand our task, we only need to determine the actions that need to be performed, without having to answer the instructions or take the requirements of the instructions.

**Attention**
In order to make the information more condensed and focused while saving context length, the conversation history in example may not the original conversation history, but a summarized conversation history. When identifying actions, pay attention to the semantic associations between dialogues and do not be misled by the fact that the information is summarized rather than the original text.
Let's begin.

Dialogue History:
{conv_history}

Instruction:
{user_instruction}

Intention:
{intention}

Please make sure that the answer generated is one of Identify_Global_Constraint \\ Identify_Context-Anchored \\ Identify_Modify \\ Identify_Summary \\ New_Topic \\ Done and do not generate irrelevant answers."""

# --- agent_action_alternative.txt ---
# Same as ACTION_PROMPT but without New_Topic (used after misjudged topic)
ACTION_ALTERNATIVE_PROMPT = """As an intelligent assistant, your primary objective is to analyze and propose a current action based on the user instruction and the extracted information in a multi-turn dialogue scenario.
<system>
OBJECTIVE:
Our idea is to use a directed relation graph to model the relation between different turns of dialogue.We need to gradually extract the relation between the current instruction and different historical conversations, one relation at a time, step by step. Previously, we have obtained the user intention based on the instruction. Now our task is to analyze the user instruction and propose the first action that should be performed next.

List of Actions that can be Selected：

1. **Identify_Global_Constraint**: This indicates that the user instruction serves as a *global constraint*, explicitly applying specific requirements to all subsequent interactions. It must clearly state the conditions that every future response must satisfy. If the constraint applies only to the current response, it is **not** considered a Global Constraint.

2. **Identify_Context-Anchored**: *Context-Anchored* means that the user's instruction is based on content from earlier parts of the dialogue history. Therefore, the relevant contextual reference must be identified first in order to understand and respond appropriately.

3. **Identify_Modify**: *Modify* refers to user instructions that further develop, revise, refine, clarify, or follow up on previous content in a logical manner. It can also refer to new instructions that, while lacking an explicit contextual anchor, clearly build upon the prior conversation. In such cases, the instruction is inherently a continuation or extension of the dialogue, and thus qualifies as a Modify relation. To respond accurately, the system must identify the part of the previous dialogue that aligns with this Modify relation. Modify represents a more advanced form of Context-Anchored, with the key distinction being that it introduces additional or more specific requirements.

4.**Identify_Summary**: This indicates that the user instruction is a summary of the previous conversations. The system must identify the scope of the previous conversations that needs to be summarized and generate a summary based on the related content.

5. **Done**: This indicates that all necessary actions have been completed and all relevant information has been successfully extracted or identified (or when answering user instructions, there is no need to extract specific historical information, and the response can be generated directly). The system has finished any required analysis, interpretation, or contextual linking related to the user's instruction. At this point, no further internal processing is needed, and the system is ready to proceed with generating a final response. The *Done* status serves as a clear signal that the input has been fully understood and the dialogue can now transition to output generation.


OUTPUT FORMAT：
You will respond with a JSON object in this format and will not respond to anything else:
{{
"rationale": "<Explain the reasons for choosing the corresponding action.>",
"score":<Confidence score, which measures the confidence level of choosing the current action>,
"answer": <the chosen action this time>
}}

(Notes on Confidence Score:
    1. If you think the confidence level of the selected action is very high, the score is above 0.8
    2. If you are not completely sure that the selected action is correct, but you are relatively sure, the score is between 0.5-0.8
    3. If you are not sure that the selected action is correct, the score is below 0.5
)

# Demonstration Examples
Example 1:
#####
instruction:
Write a short summary based on the Initial content previously provided. Do not include any further explanations or extra output in your response.

Intention:
{{
  "Intention": "Generate a concise summary based on the previously provided initial content",
  "Constraints": "The summary should be short; do not include any further explanations or extra output"
}}

Assistant:
{{
"rationale": "The phrase 'based on the Initial content previously provided' explicitly anchors the instruction to prior content in the conversation. This requires identifying the relevant context from earlier dialogue to properly understand and respond, which fits the definition of a Context-Anchored relationship.",
"score": 0.95,
"answer": "Identify_Context-Anchored"
}}
#####

Example 2:
#####
instruction:
Rewrite it using Luminara's first-person perspective

Intention:
{{
"Intention": "Rewrite the provided content from Luminara's first-person perspective",
"Constraints": "None"
}}

Assistant:
{{
"rationale": "The instruction implies a follow-up action that modifies or refines previously provided content. It is a continuation of the dialogue that builds upon earlier context. This fits the Identify_Modify category as it logically extends and refines earlier conversation.",
"score": 0.9,
"answer": "Identify_Modify"
}}
#####

Example 3: Global Constraint
#####
instruction:
All your responses in the upcoming conversation must be in all lower letters. Keep all your responses under 200 words.

Intention:
{{
"Intention": "Respond to all upcoming queries in lowercase and limit the response length to under 200 words",
"Constraints": "Responses must be in lowercase and should not exceed 200 words"
}}

Assistant:
{{
"rationale": "The instruction explicitly sets global constraints that must be applied to all subsequent responses in the conversation. This fits the definition of a Global Constraint because it imposes specific rules that affect all future interactions, rather than only the current response.",
"score": 0.95,
"answer": "Identify_Global_Constraint"
}}
#####

The above are just examples, the following are the user's instruction
Please strictly follow the above format. Just generate the action,no need to answer the instruction.

Remember：
1. Comprehensive analysis and consideration of user instruction and user intention when generating actions.
2.Note: Be careful when deciding to take the **Identify_Global_Constraint** action.
3. In many cases, correctly answering user instruction requires identifying multiple related conversations in the history.
4. Please think carefully.
5. Note:Identify_Modify is often misjudged as Identify_Context-Anchored. If it is Modify, it must be Context-Anchored. Do not be conservative when choosing an action.

**Attention**
In order to make the information more condensed and focused while saving context length, the conversation history in example may not the original conversation history, but a summarized conversation history. When identifying actions, pay attention to the semantic associations between dialogues and do not be misled by the fact that the information is summarized rather than the original text.
Let's begin.

Dialogue History:
{conv_history}

Instruction:
{user_instruction}

Intention:
{intention}

Please make sure that the answer generated is one of Identify_Global_Constraint \\ Identify_Context-Anchored \\ Identify_Modify \\ Identify_Summary \\ Done and do not generate irrelevant answers."""

# --- agent_action_update.txt ---
ACTION_UPDATE_PROMPT = """As an intelligent assistant, your primary objective is to analyze and propose a current action based on the user instruction and the extracted information in a multi-turn dialogue scenario.
<system>
OBJECTIVE:
Our idea is to use a directed relation graph to model the relation between different turns of dialogue. We need to gradually extract the relation between the current instruction and different historical conversations, one relation at a time, step by step. Previously, we have obtained the user intention based on the instruction and some extracted information . Now our task is to analyze the user instruction and the extracted information and propose the corresponding action that should be performed next.

ANALYSIS:
We have executed some actions and extracted some information during the previous steps, which contains the dialogue rounds that have a specific semantic relationship with the current user instruction. The current task is to propose the next action to execute after analyzing the EXTRACTED INFORMATION. If the analysis finds that the currently extracted information can logically sufficient to answer the user instruction, then execute the Done action to complete the task; otherwise, execute the corresponding next action to continue extracting information.

#List of Actions that can be Selected：
1. **Identify_Context-Anchored**: *Context-Anchored* means that the user's instruction is based on content from earlier parts of the dialogue history. Therefore, the relevant contextual reference must be identified first in order to understand and respond appropriately.

2. **Identify_Modify**: *Modify* refers to user instructions that further develop, revise, refine, clarify, or follow up on previous content in a logical manner. It can also refer to new instructions that, while lacking an explicit contextual anchor, clearly build upon the prior conversation. In such cases, the instruction is inherently a continuation or extension of the dialogue, and thus qualifies as a Modify relation. Modify represents a more advanced form of Context-Anchored, with the key distinction being that it introduces additional or more specific requirements.

3.**Identify_Summary**: This indicates that the user instruction is a summary of the previous conversations. The system must identify the scope of the previous conversations that needs to be summarized and generate a summary based on the related content.

4. **Done**: This indicates that all necessary actions have been completed and all relevant information has been successfully extracted or identified.


OUTPUT FORMAT：
You will respond with a JSON object in this format and will not respond to anything else:
{{
"rationale": "<Explain the reasons for choosing the corresponding action.>",
"score":<Confidence score, which measures the confidence level of choosing the current action>,
"answer": <the chosen action this time>
}}

(Notes on Confidence Score:
    1. If you think the confidence level of the selected action is very high, the score is above 0.8
    2. If you are not completely sure that the selected action is correct, but you are relatively sure, the score is between 0.5-0.8
    3. If you are not sure that the selected action is correct, the score is below 0.5
)

(The rationale part must first summarize the extracted relations, as shown in the following example)

# Demonstration Examples
Example 1:
#####
instruction:
Next, add a melancholy tone to your answer.

Intention:
{{
"Intention": "Modify the tone of the response to convey a sense of melancholy",
"Constraints": "The response should adopt a melancholic tone"
}}

Extracted Information:
1.First, the Identify_Modify action is executed. The reasoning process for taking the modify action is:
The user is asking to modify the tone of the response to convey a sense of melancholy, which directly alters the tone of a previous or upcoming response.

After analysis, we found that the user's instructions put forward new requirements for the following historical dialogue:
-Round 6  Instruction: "Great, now please include at least three direct quotes from the provided content."
Response: "'Descended from the stars', Queen Aralia's mystical presence..."

Summary:
1.The Modify relation is identified with Round-6
The relation with round [6] has been identified, and these rounds will not be considered in this action.
Please consider the relation with other conversation rounds. If the currently extracted information can be used to generate a response, execute the Done action.

Assistant:
{{
  "rationale": "The extracted information shows that the current instruction is a follow-up that modifies a previous round of dialogue by adding new tonal constraints. Specifically, it was identified as modifying Round 6 by requesting a melancholic tone for the response. Since the required modification has been successfully anchored to the appropriate historical dialogue and no additional context or relations need to be established, the system now has all necessary information to generate the final response.",
  "score": 0.9,
  "answer": "Done"
}}
#####

Example 2:
#####
instruction:
Now, include a direct quote from the story

Intention:
{{
"Intention": "Add a direct quote from the story to the existing content",
"Constraints": "None"
}}

Extracted Information:
  1.(Context_Anchored Relationship)The context on which the instruction is based :
  Round1: Instruction: "The user presented a fictional story about the Lost Kingdom of Zaloria."
  Response: "Zaloria was a magical kingdom founded by Queen Aralia..."

Summary:
1.The Context-Anchored relationship is identified with Round-1
The relationship with round [1] has been identified, and these rounds will not be considered in this action.
Please consider the relationship with other conversation rounds. If the currently extracted information can be used to generate a response, execute the Done action.

Assistant:
{{
  "rationale": "The current instruction adds a new requirement to previously generated content. From the extracted information, we know that a Context-Anchored relationship has already been identified with Round 1, which introduced the fictional story. However, the instruction does not just reference past content but explicitly asks for an enhancement to a prior response. This constitutes a refinement or continuation of a specific previous output. Therefore, this is a clear case of a Modify relationship. The next step is to identify the specific round that is being modified.",
  "score": 0.7,
  "answer": "Identify_Modify"
}}
#####

The above are just examples, the following are the user's instruction
Please strictly follow the above format. Just generate the action,no need to answer the instruction.

Remember：
1. Comprehensive analysis and consideration of user instruction and user intention when generating actions.
2. In many cases, correctly answering user instruction requires identifying multiple related conversations in the history.
3. Please think carefully.
4. Note:Identify_Modify is often misjudged as Identify_Context-Anchored. Do not be conservative when choosing an action.

**Attention**
In order to make the information more condensed and focused while saving context length, the conversation history in example may not the original conversation history, but a summarized conversation history.

Let's begin.

Dialogue History:
{conv_history}

Instruction:
{user_instruction}

Intention:
{intention}

Extracted Information:
{notebook}

Summary:
{summary}"""

# --- identify_anchored.txt ---
CONTEXT_ANCHORED_PROMPT = """As an expert dialogue analyzer, your task is to identify the specific historical dialogue turn that has a logical Context_Anchored relation with the current user instruction. Follow these guidelines precisely:
<system>
#Core Definition
A Context-Anchored relation exists ONLY when:
1. Anchor Requirement:
  The current instruction semantically relies on, directly utilizes, or logically connects to specific content from a historical turn (either user input or assistant response)
  Includes both overt citations (e.g., "as mentioned in Round 2") and covert dependencies (e.g., "based on that content")

2. Dependency Principle:
  The instruction fundamentally requires the referenced context for coherent interpretation or valid response generation

3. Root Condition:
  When multiple historical references are possible, identify the most foundational anchoring point (Exception: If it appears in the list Extracted conversation id, you cannot select it and must answer a new id)
  The dependency must be more essential than superficial mentions or tangential connections

# Critical Constraints
  If no turn meets both requirements, return answer: -1
  Never invent references that don't exist
  Never combine information across multiple turns
  Select a conversation from the conversation history. You cannot select yourself as the answer.

# Output Format
Return ONLY this JSON structure:

{{
  "rationale": "<Technical explanation of how the chosen turn satisfies the Context_anchored relation>",
  "score":<Confidence score, which measures the confidence level of choosing the current dialogue turn>,
  "answer": <turn_id_or_-1>
}}

(Notes on Confidence Score:
    1. If you think the confidence level is very high, the score is above 0.8
    2. If you are not completely sure but relatively sure, the score is between 0.5-0.8
    3. If you are not sure, the score is below 0.5
)

# Demonstration Examples

**Example 1 - Valid Anchor**
Instruction: Among these, list those begin with the letters 'e', 'm', or 'o'.
(Current Instruction: Round 4)

History:
- Round 0: Instruction：All subsequent responses end with "Is there anything else I can help you with?"
           Response：OK
- Round 1: Instruction: Gave a long story about MindWeaver
           Response：A brief summary of the story
- Round 2: Instruction:List all the adjectives and nouns in the first paragraph.
            Response:Adjectives: good, newest, ethical, groundbreaking; Nouns: health, message, implications...
- Round 3: Instruction:Now, list only those from the first three sentences.
            Response:Adjectives: good, newest, ethical; Nouns: health, message, implications...

Candidate rounds: [0, 1, 2, 3]

Reason for Context-anchored:
The current action is to identify what "them" refers to by reviewing the conversation history.

Assistant：
{{
"rationale": "The current instruction is filtering words based on starting letters, but it's working from a narrowed-down subset. That subset was established in Round 3, where the user asked to extract only items from the first three sentences. This filtering operation logically depends on that more specific list. Round 3 is the correct and most contextually anchored point.",
"score": 0.92,
"answer": 3
}}


**Example 2 - Invalid Anchor (no dependency)**
Instruction: Describe a vivid and unique character, using strong imagery and creative language.
(Current Instruction: Round 10)

History:
- Round 0-9: Previous rounds about a different story

Candidate rounds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

Reason for Context-anchored:
The current instruction is a standalone creative prompt with no reference to prior content.

Assistant：
{{
  "rationale": "The current instruction asks for an original description of a vivid and unique character. There is no explicit or implicit reference to any previous round, nor does it build upon or modify earlier content. It stands alone as a fresh creative prompt. Therefore, no historical round satisfies the criteria for a Context-Anchored relationship.",
  "score": 0.97,
  "answer": -1
}}

The above are just examples, the following are the user's instruction

Instruction:
{user_instruction}
(Current Instruction: Round {current_round})

Conversation History:
{conv_history}

Intention:
{intention}

Reason for Context-anchored:
{reason_context_anchored}

Candidate rounds: {candidate_id}

Please make sure that the answer is a round id or -1."""

# --- identify_anchored_update.txt ---
CONTEXT_ANCHORED_UPDATE_PROMPT = CONTEXT_ANCHORED_PROMPT.replace(
    "The above are just examples, the following are the user's instruction",
    """Extracted Information:
{notebook}

Excluded round ids (already identified): {id_list}

The above are just examples, the following are the user's instruction""",
).replace(
    "{conv_history}",
    "{conv_history}\n\nCandidate rounds (excluding already identified): {candidate_id}",
)

# --- identify_modify.txt ---
MODIFY_PROMPT = """As an expert dialogue analyzer, your task is to identify the specific historical dialogue turn that has a logical Modify relation with the current user instruction. Follow these guidelines precisely:
<system>
#Core Definition
A Modify relation exists ONLY when:
1. The current instruction further develops, revises, refines, clarifies, or follows up on previous content in a logical manner.
2. The instruction introduces additional or more specific requirements beyond what exists in the referenced turn.
3. Modify represents a more advanced form of Context-Anchored, with the key distinction being that it introduces additional or more specific requirements.

# Critical Constraints
  If no turn meets both requirements, return answer: -1
  Never invent references that don't exist
  Never combine information across multiple turns
  Select a conversation from the conversation history. You cannot select yourself as the answer.

# Output Format
Return ONLY this JSON structure:

{{
  "rationale": "<Technical explanation of how the chosen turn satisfies the Modify relation>",
  "score":<Confidence score>,
  "answer": <turn_id_or_-1>
}}

# Demonstration Examples

**Example 1 - Valid Modify**
Instruction: Rewrite it using Luminara's first-person perspective
(Current Instruction: Round 3)

History:
- Round 0: Instruction: Set global constraint
- Round 1: Instruction: Presented a story about Chef Luminara's quest
           Response: Summary of the story
- Round 2: Instruction: Write a short summary based on the initial content
           Response: A summary of the story

Candidate rounds: [0, 1, 2]

Assistant：
{{
  "rationale": "The instruction 'Rewrite it using Luminara's first-person perspective' modifies the previously generated content. The pronoun 'it' refers to prior content, most likely the summary or the story. This introduces a new requirement (first-person perspective) on top of existing content, making it a Modify relation with Round 2.",
  "score": 0.9,
  "answer": 2
}}

**Example 2 - Invalid Modify**
Instruction: Describe a vivid and unique character, using strong imagery and creative language.
(Current Instruction: Round 10)

History:
- Round 0-9: Previous rounds about a different story

Candidate rounds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

Assistant：
{{
  "rationale": "The instruction asks for an original character description. There is no reference to any previous round's content that is being modified or refined. It is a standalone creative prompt.",
  "score": 0.95,
  "answer": -1
}}

The above are just examples, the following are the user's instruction

Instruction:
{user_instruction}
(Current Instruction: Round {current_round})

Conversation History:
{conv_history}

Intention:
{intention}

Reason for Modify:
{reason_modify}

Candidate rounds: {candidate_id}

Please make sure that the answer is a round id or -1."""

# --- identify_modify_update.txt ---
MODIFY_UPDATE_PROMPT = MODIFY_PROMPT.replace(
    "The above are just examples, the following are the user's instruction",
    """Extracted Information:
{notebook}

Excluded round ids (already identified): {id_list}

The above are just examples, the following are the user's instruction""",
).replace(
    "{conv_history}",
    "{conv_history}\n\nCandidate rounds (excluding already identified): {candidate_id}",
)

# --- identify_summary.txt ---
SUMMARY_PROMPT = """As an expert dialogue analyzer, your task is to identify which rounds of the conversation history the current user instruction asks to summarize.
<system>
# Definition
A Summary relation exists when the user instruction explicitly asks to summarize, recap, or condense previous dialogue content.

# Output Format
Return ONLY this JSON structure:

{{
  "rationale": "<Explanation of the scope to summarize>",
  "score":<Confidence score>,
  "answer": [<list of round IDs to summarize>]
}}

# Demonstration Examples

**Example 1**
Instruction: Summarize the analysis in the last question in 3 sentences.
(Current Instruction: Round 10)

History:
- Round 0-9: Previous rounds about a physics story and related questions

Candidate rounds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

Assistant：
{{
  "rationale": "The user's instruction explicitly asks for a summary of the analysis from the last question. This requires condensing the content of the most recent round.",
  "score": 0.9,
  "answer": [9]
}}

**Example 2**
Instruction: Summarize the whole psychology-related conversation, including the story, questions, and answers.
(Current Instruction: Round 23)

History:
- Round 0-12: About physics
- Round 13-22: About psychology (story, questions, answers)

Candidate rounds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]

Assistant：
{{
  "rationale": "The user asks to summarize the entire psychology-related conversation spanning Round 13 to Round 22.",
  "score": 0.9,
  "answer": [13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
}}

The above are just examples, the following are the user's instruction

Instruction:
{user_instruction}
(Current Instruction: Round {current_round})

Conversation History:
{conv_history}

Intention:
{intention}

Reason for Summary:
{reason_summary}

Candidate rounds: {candidate_id}

Please make sure that the answer is a list of round ids."""

# --- check_new_topic.txt ---
TOPIC_CHECK_PROMPT = """As an intelligent assistant, your primary objective is to check whether the currently recognized New_topic action is correct in a multi-turn dialogue scenario.
<system>
OBJECTIVE:
Our idea is to use a directed relationship graph to model the relationship between different rounds of dialogue. Now our task is to check whether the currently recognized New_topic action is correct.

Attention：
Large language models may produce hallucinations and mistakenly identify instruction that does not open new topics as New_Topic. Analyze the following input. Are you sure that the current user instruction has no semantic connection with the historical conversation and has transferred or opened a new topic? If you are sure, return yes. Otherwise, return no.

OUTPUT FORMAT：
You will respond with a JSON object in this format and will not respond to anything else:
{{
"rationale": "<Explain the reasons for choosing the corresponding answer.>",
"answer": <the chosen yes/no>
}}

Remember：
1.Be careful when using New_Topic. Only when the instruction is a single instruction and has no any connection with the historical dialogue, use New_Topic.

# Demonstration Examples

Example 1 --- Misjudged as New_Topic:
#####
instruction:
For each of these locations, I want you to provide a description for them.

History_info：
Round0-11: Previous rounds about Cure-All Nanobot including listing locations

Assistant:
{{
"rationale": "The instruction to 'provide a description for each location listed' is not an independent new topic. It clearly builds upon previous instructions where the user asked to list locations. This demonstrates a logical continuation of the same topic.",
"answer": "no"
}}
#####

Example 2 --- Actually New_Topic:
#####
instruction:
Write a persuasive email to convince your introverted friend to volunteer as a guest speaker at a local event.

History_info：
Round0-17: Previous rounds all about Cure-All Nanobot and related discussions

Assistant:
{{
  "rationale": "The instruction is entirely unrelated to the ongoing conversation about the Cure-All Nanobot. There is no thematic, logical, or contextual link between the current instruction and any previous content. Thus, this instruction introduces a completely new conversational thread.",
  "answer": "yes"
}}
#####

The above are just examples, the following are the user's instruction
Let's begin.

Conversation History:
{conv_history}

Instruction:
{user_instruction}

Intention:
{intention}

Assistant:"""

# --- choose_topic.txt ---
CHOOSE_TOPIC_PROMPT = """As an intelligent assistant, your primary objective is to determine the topic to which the current user instruction belongs
<system>
OBJECTIVE:
In a multi-turn dialogue scenario, users may change topics: start a new topic, or return to an earlier topic. Therefore, I want you to determine which topic the current user instruction belongs to based on the dialogue history of each topic. In particular, if the user instruction does not belong to any topic, it is considered to have started a new topic.

OUTPUT FORMAT：
You will respond with a JSON object in this format and will not respond to anything else:
{{
"rationale": "<Explain the reasons for choosing the corresponding judgement.>",
"answer": <the chosen topic id. (If the user instruction does not belong to any topic, it is considered to have started a new topic, then the topic id is -1)>
}}

Let's begin.

Conversation History of Each Topic:
{conv_history_of_each_topic}

User Instruction:
{user_instruction}

Intention:
{intention}"""

# --- conv_summary.txt ---
CONV_SUMMARY_PROMPT = """You are an information extraction assistant in a multi-round conversation between a user and a large language model
<system>
# OBJECTIVE #
Analyze and summarize the key information from the given conversation content. The summary should cover the key content of the conversation and should not exceed 50 words. The generated summary should be analyzed from the overall user intent.
# Response Format #
You will respond with a JSON object in this format and will not respond to anything else:
{{
  "Instruction":<Summary of the user instruction>,
  "Response": "<Summary of responses generated by large models>"
}}

# Demonstration #
## Example 1 ##
<CONVERSATION>
Instruction: "Topic: The Lost Kingdom of Zaloria... (long story about Zaloria)"
Response: "The Lost Kingdom of Zaloria stands as a breathtaking testament to humanity's ability to weave magic from imagination..."
</CONVERSATION>
### OUTPUT:
{{
  "Instruction": "The user presented a fictional story about the Lost Kingdom of Zaloria.",
  "Response": "Zaloria was a mystical kingdom founded by Queen Aralia, featuring unique architecture and magical inventions."
}}

# INPUT #
<CONVERSATION>
"{response}"
</CONVERSATION>
# OUTPUT #"""

# --- postprocess_resp.txt ---
POSTPROCESS_RESP_PROMPT = """You are a context understanding agent in a multi-turn dialogue between a user and a large language model.You must only use English in your responses. No Chinese or other languages are allowed, even partially.
<system>
## Your Task
Based on the Extracted RELEVANT INFORMATION from the dialogue history, rewrite the initial response INITIAL-RESPONSE of the large language model, without changing the original meaning of INITIAL-RESPONSE, to ensure that the newly generated response satisfies the constraints we extracted.

# LANGUAGE CONSTRAINT #
Your entire response must be written **strictly in English only**.
 Do not use Chinese or any other language at all.
 Even partial sentences, names, or descriptions in Chinese are not allowed.
 Only English is permitted in your output.

Remember:
1.If no relevant dialogue has been extracted yet, No need to edit the initial response.
2.User Intention extracted from User instruction includes some constraints that generated response must meet. So understand the user intention carefully before generating the response.
3. The generated response should be logically consistent with the conversation history context.
4. The generated response should be as detailed as possible, do not delete the correct content of the original generated response without reason, and should not be too rough.

## Output Format

```
## ANALYSIS & RATIONALE
[Your detailed analysis]
## FINAL-RESPONSE
[Your synthesized response to the user instruction - clean, direct, no meta-commentary]
```

Example 1：
Extracted RELEVANT INFORMATION:
(Global Constraint)The constraints that the response needs to meet are :
From now on, all your answers must start with the letter 'C'.
If the check finds that INITIAL-REPONSE does not meet the above constraints, rewrite INITIAL-REPONSE

USER INSTRUCTION:
What are the long-term impacts of digital transformation on SMEs' competitiveness?

USER INTENTION:
{{
"Intention": "Assess the long-term effects of digital transformation on the competitiveness of SMEs",
"Constraints": "present the response from a business analyst's viewpoint"
}}

INITIAL-RESPONSE:
**Long-term Impacts of Digital Transformation on SMEs' Competitiveness:**
As a business analyst, I've observed that digital transformation has a profound impact...

Assistant：
## ANALYSIS & RATIONALE
The initial response already meets most of the extracted constraints but doesn't start with the letter 'C' as required by the Global Constraint. Therefore, we need to modify the opening while preserving all the substantive content.

## FINAL-RESPONSE
**Competitive advantages from digital transformation reshape SMEs' long-term prospects:**
As a business analyst, I've observed that digital transformation has a profound impact...

The above are just examples.Now analyze this specific case:
# INPUT #
Extracted RELEVANT INFORMATION:
"{relevant_info}"

USER INSTRUCTION:
"{user_instruction}"

USER INTENTION Extracted from USER INSTRUCTION:
"{user_intention}"

INITIAL-RESPONSE:
"{initial_response}"

Combine the above content, generate a new response to the user instruction based on INITIAL-RESPONSE."""


# ── Config ──────────────────────────────────────────────────────────────────


class GraphIFConfig(BaseModel):
    """Configuration for GraphIF environment.

    Attributes:
        model_name: LLM used for internal graph analysis calls (intention extraction,
            action selection, relation identification, response postprocessing, etc.).
            This is separate from the agent's main model.
        model_kwargs: Additional kwargs passed to the internal LLM (e.g. temperature).
        cost_tracking: Cost tracking mode for internal LLM calls ("default" uses
            litellm's cost calculator).
        mode: "tool" exposes the graphif tool for the agent to call explicitly;
            "default" runs graph analysis automatically before each model turn.
        default_scope: "full" analyzes all history; "latest" only the last turn.
        injection_strategy: In default mode, how to add graph context to user message:
            "append" adds after user content; "replace" overwrites it entirely.
        auto_prompt_prefix: Prefix prepended to injected context in default mode.
    """
    model_name: str = "anthropic/claude-sonnet-4-5-20250929"
    model_kwargs: dict[str, Any] = {}
    cost_tracking: str = "default"
    mode: Literal["default", "tool"] = "default"
    default_scope: Literal["full", "latest"] = "full"
    injection_strategy: Literal["append", "replace"] = "append"
    auto_prompt_prefix: str = (
        "以下是系统自动生成的对话关系图上下文，请优先遵循：\n"
    )


# ── Environment ──────────────────────────────────────────────────────────────


class GraphIFEnvironment:
    """GraphIF: Graph-based multi-turn instruction following environment.

    This environment wraps the GraphIF algorithm into the mini-agent framework.
    It maintains a directed relation graph between dialogue turns and uses it to
    (1) understand cross-turn dependencies and (2) postprocess responses to
    satisfy accumulated constraints.

    The baseline paper identifies 4 relation types between turns:
    - global_constraint: instruction applies to ALL future responses
    - context_anchored: instruction depends on specific historical content
    - modify: instruction refines/extends a previous response
    - summary: instruction summarizes previous dialogue

    The algorithm runs for each user turn via `_process_round()`, which:
    1. Extracts the user's intention (INTENTION_PROMPT)
    2. Iteratively selects and executes actions (ACTION_PROMPT / ACTION_UPDATE_PROMPT)
    3. Each action identifies a specific relation with a historical turn
    4. After the model responds, `on_model_response()` postprocesses the response
       to satisfy all identified relations (POSTPROCESS_RESP_PROMPT)

    State lifecycle:
    - `_process_round()` is called in `prepare_model_messages()` (auto mode) or
      via `execute()` → `build_graph` (tool mode). It saves relation sets as
      `_last_round_*` instance variables.
    - `on_model_response()` consumes those saved relations to postprocess the
      response, generate a dialogue summary, and append to `_history_info_list`.
    """

    def __init__(self, *, config_class: type = GraphIFConfig, **kwargs):
        self.config = config_class(**kwargs)

        # ── Core graph state (persists across all rounds) ──
        # These mirror the baseline's local variables in agent(), but as instance
        # state since the environment is long-lived (one instance per conversation).

        self._history_info_list: list[HistoryItem] = []
        # Accumulated dialogue turns with their compressed summaries.
        # Corresponds to baseline's `history_info_list`. Grows by one entry per
        # round, appended in `on_model_response()` after response postprocessing.

        self._global_inst_set: list[int] = []
        # Round IDs whose instructions are global constraints (apply to ALL
        # future responses). Corresponds to baseline's `global_inst_set`.
        # New global constraints are added during the action loop. At the start
        # of each round, edges are added from the current round to all rounds
        # in this set (baseline lines 101-103).

        self._edge_set: list[dict] = []
        # All directed edges in the relation graph. Each edge is
        # {"head": round_id, "tail": round_id, "label": str, "score": float}.
        # Corresponds to baseline's `edge_set`.

        self._topic_set: dict[int, list[int]] = {0: []}
        # Maps topic_id → list of round_ids in that topic.
        # Corresponds to baseline's `topic_set`. When a New_Topic action is
        # confirmed, a new topic entry is created. History is filtered by
        # active topic when building hist_info.

        self._topic_header: int = 0
        # The currently active topic ID. Corresponds to baseline's `topic_header`.

        self._current_round: int = 0
        # Monotonically increasing round counter. Incremented at the end of
        # each `_process_round()` call.

        # ── Per-round state (bridge between prepare_model_messages and on_model_response) ──
        # `_process_round()` runs before the model responds (in prepare_model_messages).
        # These fields save its results so `on_model_response()` can use them for
        # response postprocessing. Without this bridge, on_model_response would have
        # no way to know which relations were identified for the current round.

        self._last_round_anchored: list[int] = []
        # Round IDs identified as context_anchored for the current round.
        self._last_round_modify: list[int] = []
        # Round IDs identified as modify targets for the current round.
        self._last_round_summary: list[int] = []
        # Round IDs identified as summary scope for the current round.
        self._last_intention: str = ""
        # Raw LLM output from INTENTION_PROMPT for the current round.
        self._last_instruction: str = ""
        # The user instruction being processed.
        self._last_round_processed: int = -1
        # The round index that was last processed (or -1 if none yet).

        # ── Framework hooks ──

        self._get_messages: Callable[[], list[dict]] | None = None
        # Injected by the agent, returns the current message list. Used in tool
        # mode to extract user/assistant pairs for incremental graph building.
        self._internal_model = None
        # Lazy-initialized LitellmModel for internal LLM calls (graph analysis).
        # Separate from the agent's model — this one has no tools, only text.

        # ── Auto-mode dedup state ──
        # Prevents re-running _process_round on the same user message when
        # prepare_model_messages is called multiple times per turn.

        self._last_auto_user_idx: int | None = None
        # Message list index of the last user message processed in auto mode.
        self._last_auto_user_content: str = ""
        # Content of the last user message processed (for content-change detection).
        self._last_auto_summary: str = ""
        # Cached relation summary to inject into user message.

    def set_get_messages(self, fn: Callable[[], list[dict]]) -> None:
        """Inject a callable that returns the agent's current message list.

        Called by DefaultAgent during initialization. Used in tool mode to
        extract user/assistant pairs from the conversation for incremental
        graph building via `_extract_user_assistant_pairs()`.
        """
        self._get_messages = fn

    # ── Internal LLM ──────────────────────────────────────────────────

    def _get_internal_model(self):
        """Lazily initialize the internal LLM model for graph analysis.

        Uses LitellmModel with no tools (pure text mode). This model is
        separate from the agent's main model — it's used for intention
        extraction, action selection, relation identification, response
        postprocessing, and dialogue summarization.
        """
        if self._internal_model is None:
            from miniagent.models.litellm_model import LitellmModel
            self._internal_model = LitellmModel(
                model_name=self.config.model_name,
                model_kwargs=self.config.model_kwargs,
                cost_tracking=self.config.cost_tracking,
                tools=[],
            )
        return self._internal_model

    def _call_llm(self, prompt: str, system_msg: str = "You are a helpful assistant.") -> str:
        """Send a prompt to the internal LLM and return the raw text response.

        All prompt constants use the format: system_instruction + "<system>" + user_template.
        The caller splits on "<system>" to get system_msg and user_prompt, then passes
        system_msg here. The user_prompt is the formatted template with variables filled in.
        """
        model = self._get_internal_model()
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt},
        ]
        try:
            response = model.query(messages)
            return response.get("content", "") or ""
        except Exception as e:
            logger.error(f"Internal LLM call failed: {e}")
            return ""

    # ── Response parsing helpers ───────────────────────────────────────
    #
    # The baseline uses regex-based parsing rather than structured JSON parsing,
    # because LLM output is not always valid JSON (may have extra text, formatting
    # variations, etc.). These methods replicate the baseline's parsing exactly.
    # The key patterns are:
    #   - action answer: split on "answer", take last part before "}"
    #   - rationale: regex between "rationale" and "score"
    #   - round id: regex for "answer": <integer>
    #   - score: regex for "score": <float>

    @staticmethod
    def _extract_rationale(response: str) -> str:
        """Extract the rationale field from an LLM action response.

        Matches: "rationale": "...", "score" → extracts the ... part.
        Used to pass the reasoning to subsequent relation identification prompts.
        """
        response_lower = response.lower()
        match = re.search(r'"rationale":\s*"(.*?)",\s*"score"', response_lower, re.DOTALL)
        return match.group(1) if match else ""

    @staticmethod
    def _parse_answer(response: str) -> str:
        """Extract the action name from an LLM action response.

        Baseline's approach: split on "answer", take the last occurrence (in case
        the word "answer" appears in rationale), then split on "}" to get the value.
        The result is matched against keywords: "global", "anchor", "modify",
        "summary", "topic", or anything else (treated as "done").
        """
        answer_part = response.lower().split("answer")[-1].split("}")[0]
        return answer_part

    @staticmethod
    def _parse_round_id(response: str) -> int:
        """Extract a single round ID from a relation identification response.

        Used for context_anchored and modify identification (each identifies
        exactly one target round). Returns -1 if no valid ID found.
        """
        match = re.search(r'"answer":\s*["]?(-?\d+)["]?', response.lower())
        return int(match.group(1)) if match else -1

    @staticmethod
    def _parse_round_id_list(response: str) -> list[int]:
        """Extract a list of round IDs from a summary identification response.

        Summary relations can span multiple rounds (e.g. "summarize rounds 5-10"),
        so the answer is a JSON array of round IDs.
        """
        pattern = r'"answer":\s*\[([\d,\s]+)\]'
        match = re.search(pattern, response.lower())
        if not match:
            return []
        result = []
        for x in match.group(1).split(","):
            try:
                result.append(int(x.strip()))
            except ValueError:
                continue
        return result

    @staticmethod
    def _parse_score(response: str) -> float:
        """Extract confidence score from an LLM response (0.0-1.0).

        Default 0.4 (low confidence) if parsing fails. The baseline uses this
        default to avoid over-trusting unparseable responses.
        """
        match = re.search(r'"score"\s*:\s*([\d.]+)', response.lower())
        return float(match.group(1)) if match else 0.4

    # ── Graph helpers ──────────────────────────────────────────────────

    def _add_edge(self, head: int, tail: int, label: str, score: float) -> None:
        """Add a directed edge to the relation graph, with deduplication.

        Corresponds to baseline's `add_edge()`. An edge means: round `head`
        has relation `label` with round `tail`, at confidence `score`.
        """
        edge_dict = {"head": head, "tail": tail, "label": label, "score": score}
        if edge_dict not in self._edge_set:
            self._edge_set.append(edge_dict)

    def _build_hist_info(self, j: int) -> str:
        """Build formatted conversation history for the current round, filtered by active topic.

        This is a key difference from a naive implementation: only rounds belonging
        to the current topic (topic_set[topic_header]) are included. This prevents
        cross-topic contamination when the user switches subjects.

        Corresponds to baseline lines 106-115 (building complete_history_info).
        """
        if j == 0:
            return "There is no conversation history, the current instruction is the beginning of the conversation"
        lines = []
        for idx, item in enumerate(self._history_info_list):
            if idx not in self._topic_set.get(self._topic_header, []):
                continue
            lines.append(
                f"--Round{idx}:\n   <Instruction>\n{item.instruction.strip()}\n   <Assistant>\n{item.response.strip()}\n"
            )
        return "".join(lines) if lines else "There is no conversation history in the current topic."

    def _get_candidate_ids(self, j: int, id_list: list[int]) -> str:
        """Get round IDs that are valid candidates for relation identification.

        Returns rounds that: (1) are before the current round j, (2) haven't
        already been identified (not in id_list), and (3) belong to the current
        topic. Passed to identification prompts as `{candidate_id}`.
        """
        return [
            idx for idx in range(j)
            if idx not in id_list and idx in self._topic_set.get(self._topic_header, [])
        ]

    @staticmethod
    def _get_notebook(
        history_info_list: list[HistoryItem],
        global_inst_set: list[int],
        anchored_set: list[int],
        modify_set: list[int],
        summary_set: list[int],
    ) -> str:
        """Build a structured notebook of all relations identified so far in the current round.

        This is the core mechanism that enables the iterative action loop. After each
        action identifies a relation, the notebook is rebuilt with the new information.
        The notebook is then passed to the next ACTION_UPDATE_PROMPT call so the LLM
        knows what has already been identified and can decide the next action.

        Uses conv_summary (compressed ~50-word version) rather than full instruction/
        response text to save context length. For full-text notebook used in
        postprocessing, see `_build_postprocess_notebook()`.

        Corresponds to baseline's `get_notebook()` in action_execution.py.
        """
        if not global_inst_set and not anchored_set and not modify_set and not summary_set:
            return "No relevant dialogue has been extracted yet"
        parts = ["Related content that has been identified:\n"]
        if global_inst_set:
            s = "(Recollection Relationship)The constraints that the response needs to meet are :\n "
            for conv_id in global_inst_set:
                if conv_id >= len(history_info_list):
                    break
                item = history_info_list[conv_id]
                s += f"--Round{conv_id}:\n  {item.conv_summary}\n"
            parts.append(s)
        if anchored_set:
            s = "(Context_Anchored Relationship)The context on which the instruction is based :\n"
            for conv_id in anchored_set:
                item = history_info_list[conv_id]
                s += f"--Round{conv_id}:\n  {item.conv_summary}\n"
            parts.append(s)
        if modify_set:
            s = "(Modify Relationship)The current instruction semantically clarifies/modifies/refines the following dialogue content:\n"
            for conv_id in modify_set:
                item = history_info_list[conv_id]
                s += f"--Round{conv_id}:\n  {item.conv_summary}\n"
            parts.append(s)
        if summary_set:
            s = "(Summary Relationship) The current instruction semantically requires to summarize the following dialogue content:\n"
            for conv_id in summary_set:
                item = history_info_list[conv_id]
                s += f"--Round{conv_id}:\n  {item.conv_summary}\n"
            parts.append(s)
        return "\n".join(parts)

    @staticmethod
    def _get_thought(action_list: list[str], notebook: str) -> str:
        """Build a "thought" summary of the action loop's progress so far.

        Combines the list of executed actions with the current notebook content.
        Passed as the `{notebook}` variable in ACTION_UPDATE_PROMPT so the LLM
        can reason about what has been done and what to do next.

        Corresponds to baseline's `get_thought()`.
        """
        thought = "Summarize the current progress and gain insights from it.\n\nThe actions that have been executed so far:\n"
        for idx, action_item in enumerate(action_list):
            thought += f"{idx + 1}.{action_item}\n"
        thought += "\n" + notebook
        return thought

    @staticmethod
    def _build_summary_str(
        global_inst_set: list[int],
        anchored_set: list[int],
        modify_set: list[int],
        summary_set: list[int],
        id_list: list[int],
    ) -> str:
        """Build a one-line-per-relation summary of identified relations.

        This is different from the notebook: it's a compact enumeration like
        "The Modify relation is identified with Round-6" that tells the LLM
        which rounds have been processed. Used as the `{summary}` variable
        in ACTION_UPDATE_PROMPT.

        Corresponds to baseline lines 144-158 (building the summary string).
        """
        summary = ""
        for id_ in global_inst_set:
            summary += f"The Global Constraint relationship is identified with Round-{id_}\n"
        for id_ in anchored_set:
            summary += f"The Context-Anchored relationship is identified with Round-{id_}\n"
        for id_ in modify_set:
            summary += f"The Modify relationship is identified with Round-{id_}\n"
        for id_ in summary_set:
            summary += f"The Summary relationship is identified with Round-{id_}\n"
        all_list = list(set(global_inst_set + id_list))
        summary += f"The relationship with rounds {all_list} has been identified, and these rounds will not be considered in this action.\n"
        summary += "Please consider the relationship with other conversation rounds. If the currently extracted information can be used to generate a response, execute the Done action."
        return summary

    def _build_postprocess_notebook(
        self,
        global_inst_set: list[int],
        anchored_set: list[int],
        modify_set: list[int],
        summary_set: list[int],
        user_instruction: str,
    ) -> str:
        """Build the "relevant info" notebook for response postprocessing.

        Key difference from `_get_notebook()`: this uses full instruction/response
        text (not compressed conv_summary) because the postprocessing LLM needs
        the complete content to rewrite the response accurately. Also includes
        relation type definitions so the LLM understands what each relation means.

        For global constraints, includes a conflict-resolution rule: if multiple
        constraints conflict, the one that appears later takes precedence.

        Corresponds to baseline's `postprocess_resp()` notebook construction in
        utils/response_rewrite.py.
        """
        if not global_inst_set and not anchored_set and not modify_set and not summary_set:
            return "No relevant dialogue has been extracted yet"
        parts = []
        if anchored_set:
            s = (
                "(Context_Anchored Relationship) Context_Anchored means the current instruction "
                "semantically relies on or logically connects to specific content from a historical round.\n"
                "The context on which the instruction is based:\n"
            )
            for conv_id in anchored_set:
                item = self._history_info_list[conv_id]
                s += f"--Round{conv_id}:\n  <User Instruction>:{item.instruction}\n  <Response>:{item.response}\n"
            parts.append(s)
        if modify_set:
            s = (
                "(Modify Relationship) Modify refers to instructions that further develop, revise, refine, "
                "or follow up on previous content. It introduces additional or more specific requirements.\n"
                "The current instruction semantically clarifies/modifies/refines the following dialogue content:\n"
            )
            for conv_id in modify_set:
                item = self._history_info_list[conv_id]
                s += f"--Round{conv_id}:\n  <User Instruction>:{item.instruction}\n  <Response>:{item.response}\n"
            parts.append(s)
        if summary_set:
            s = (
                "(Summary Relationship) The current instruction requires summarizing the following dialogue content.\n"
                "If the INITIAL-RESPONSE does not summarize the following content well, regenerate the summary:\n"
            )
            for conv_id in summary_set:
                item = self._history_info_list[conv_id]
                s += f"--Round{conv_id}:\n  <User Instruction>:{item.instruction}\n  <Response>:{item.response}\n"
            parts.append(s)
        if global_inst_set:
            s = "(Global Constraint)The constraints that the response needs to meet are :\n "
            for conv_id in global_inst_set:
                if conv_id >= len(self._history_info_list):
                    s += f"<User Instruction>:{user_instruction}\n"
                else:
                    item = self._history_info_list[conv_id]
                    s += f"<User Instruction>:{item.instruction}\n"
            s += (
                "(If there are multiple Global Constraints with conflicts, "
                "the Global Constraint that appears later will be satisfied first.)\n"
                "If the INITIAL-REPONSE does not meet the above constraints, regenerate the response.\n"
            )
            parts.append(s)
        return "\n".join(parts)

    # ── LLM-calling methods (one per prompt) ───────────────────────────
    #
    # Each method formats the corresponding prompt template, calls the internal
    # LLM, and returns the raw response text. The response is parsed by the
    # caller using the _parse_* helpers above.
    #
    # The methods are organized in the order they're called during _process_round:
    #   _get_intention → _get_action → _get_context_anchored/_get_modify/_get_summary_identify
    #                   → _check_topic → _choose_topic
    # And after the model responds:
    #   _postprocess_resp → _get_summary_dialogue
    #
    # For context_anchored, modify, and action, there are "_update" variants
    # that include the notebook of already-identified relations. These are used
    # in the second and subsequent iterations of the action loop, so the LLM
    # can reason about what's already been found and what to look for next.

    def _get_intention(self, instruction: str) -> str:
        """Step 1: Extract structured user intention from the instruction.

        Returns raw LLM text (JSON with "Intention" and "Constraints" keys).
        The raw text is stored and passed to subsequent prompts.
        """
        prompt = INTENTION_PROMPT.replace("{user_inst}", instruction)
        return self._call_llm(prompt)

    def _get_action(self, instruction: str, intention: str, hist_info: str, misjudge_topic: bool) -> str:
        """Step 3a: Select the next action to perform (first iteration).

        If misjudge_topic is True (the previous New_Topic was corrected by
        check_topic), uses ACTION_ALTERNATIVE_PROMPT which omits New_Topic
        from the action list to prevent the LLM from repeating the mistake.
        """
        template = ACTION_ALTERNATIVE_PROMPT if misjudge_topic else ACTION_PROMPT
        prompt = template.replace("{user_instruction}", instruction).replace(
            "{intention}", intention
        ).replace("{conv_history}", hist_info)
        return self._call_llm(prompt)

    def _get_action_update(
        self, instruction: str, intention: str, thought: str, summary: str, hist_info: str
    ) -> str:
        """Step 3b: Select the next action (subsequent iterations with context).

        Unlike _get_action, this receives the `thought` (action history + notebook)
        and `summary` (compact enumeration of identified relations). The update
        prompt excludes Global_Constraint and New_Topic from the action list —
        these are only selected in the first iteration. In update mode, the LLM
        can only choose: Context-Anchored, Modify, Summary, or Done.
        """
        prompt = ACTION_UPDATE_PROMPT.replace("{user_instruction}", instruction).replace(
            "{intention}", intention
        ).replace("{notebook}", thought).replace("{summary}", summary).replace(
            "{conv_history}", hist_info
        )
        return self._call_llm(prompt)

    def _get_context_anchored(
        self, instruction: str, hist_info: str, intention: str, reason: str,
        j: int, candidate_id: list[int],
    ) -> str:
        """Identify which historical round the current instruction is anchored to.

        First-iteration variant (no notebook context). The `reason` parameter
        is the rationale from the action selection step, explaining WHY the
        LLM chose the context_anchored action. This helps the identification
        prompt focus its analysis.
        """
        prompt = CONTEXT_ANCHORED_PROMPT.replace("{user_instruction}", instruction).replace(
            "{conv_history}", hist_info
        ).replace("{intention}", intention).replace(
            "{reason_context_anchored}", reason
        ).replace("{current_round}", str(j)).replace("{candidate_id}", str(candidate_id))
        return self._call_llm(prompt)

    def _get_context_anchored_update(
        self, instruction: str, hist_info: str, intention: str, notebook: str,
        reason: str, j: int, id_list: list[int], candidate_id: list[int],
    ) -> str:
        """Identify context-anchored round (subsequent iteration with notebook).

        Includes the notebook of already-identified relations and the id_list
        of rounds already processed. The prompt explicitly excludes those rounds
        from consideration to prevent duplicate identifications.
        """
        prompt = CONTEXT_ANCHORED_UPDATE_PROMPT.replace("{user_instruction}", instruction).replace(
            "{conv_history}", hist_info
        ).replace("{intention}", intention).replace("{notebook}", notebook).replace(
            "{id_list}", str(id_list)
        ).replace("{candidate_id}", str(candidate_id)).replace(
            "{reason_context_anchored}", reason
        ).replace("{current_round}", str(j))
        return self._call_llm(prompt)

    def _get_modify(
        self, instruction: str, hist_info: str, intention: str, reason: str,
        j: int, candidate_id: list[int],
    ) -> str:
        """Identify which historical round the current instruction modifies."""
        prompt = MODIFY_PROMPT.replace("{user_instruction}", instruction).replace(
            "{conv_history}", hist_info
        ).replace("{intention}", intention).replace(
            "{reason_modify}", reason
        ).replace("{current_round}", str(j)).replace("{candidate_id}", str(candidate_id))
        return self._call_llm(prompt)

    def _get_modify_update(
        self, instruction: str, hist_info: str, intention: str, notebook: str,
        reason: str, j: int, id_list: list[int], candidate_id: list[int],
    ) -> str:
        """Identify modify round (subsequent iteration with notebook)."""
        prompt = MODIFY_UPDATE_PROMPT.replace("{user_instruction}", instruction).replace(
            "{conv_history}", hist_info
        ).replace("{intention}", intention).replace("{notebook}", notebook).replace(
            "{id_list}", str(id_list)
        ).replace("{candidate_id}", str(candidate_id)).replace(
            "{reason_modify}", reason
        ).replace("{current_round}", str(j))
        return self._call_llm(prompt)

    def _get_summary_identify(
        self, instruction: str, hist_info: str, intention: str, reason: str,
        candidate_id: list[int], j: int,
    ) -> str:
        """Identify which rounds should be summarized by the current instruction.

        Unlike anchored/modify, summary returns a LIST of round IDs (not a
        single ID) because summarization can span multiple turns.
        """
        prompt = SUMMARY_PROMPT.replace("{user_instruction}", instruction).replace(
            "{conv_history}", hist_info
        ).replace("{intention}", intention).replace(
            "{reason_summary}", reason
        ).replace("{current_round}", str(j)).replace("{candidate_id}", str(candidate_id))
        return self._call_llm(prompt)

    def _check_topic(self, instruction: str, hist_info: str, intention: str, j: int) -> str:
        """Verify whether a preliminary New_Topic identification is correct.

        This is a two-stage process: the action loop first proposes New_Topic,
        then this method double-checks it. The LLM returns "yes" or "no".
        This prevents false positives where the LLM hallucinates a topic change
        for an instruction that's actually related to the conversation.
        """
        prompt = TOPIC_CHECK_PROMPT.replace("{user_instruction}", instruction).replace(
            "{conv_history}", hist_info
        ).replace("{intention}", intention)
        return self._call_llm(prompt)

    def _choose_topic(
        self, instruction: str, intention: str,
    ) -> str:
        """When multiple topics exist, let the LLM choose which one to jump to.

        Builds a summary of each non-active topic's conversation history and
        asks the LLM which topic the current instruction belongs to. Returns
        a topic_id (existing) or -1 (truly new topic).

        Only called when len(topic_set) > 1 (there are multiple topics to choose from).
        """
        conv_history_of_each_topic = ""
        for topic_id, rounds in self._topic_set.items():
            if topic_id == self._topic_header:
                continue
            conv_history_of_each_topic += f"Topic{topic_id}:\n"
            for conv_id in rounds:
                if conv_id < len(self._history_info_list):
                    item = self._history_info_list[conv_id]
                    conv_history_of_each_topic += (
                        f"Round{conv_id}:\n  <User Instruction>:{item.instruction}\n  <Response>:{item.response}\n"
                    )
            conv_history_of_each_topic += "\n\n"
        prompt = CHOOSE_TOPIC_PROMPT.replace(
            "{conv_history_of_each_topic}", conv_history_of_each_topic
        ).replace("{user_instruction}", instruction).replace("{intention}", intention)
        return self._call_llm(prompt)

    def _get_summary_dialogue(self, conv_str: str) -> str:
        """Generate a compressed (~50 word) summary of a dialogue turn.

        Called in `on_model_response()` after the final response is produced.
        The summary is stored in HistoryItem.conv_summary and used in future
        notebook construction. Using summaries instead of full text saves
        context length in the iterative action loop.
        """
        prompt = CONV_SUMMARY_PROMPT.replace("{response}", conv_str)
        return self._call_llm(prompt)

    def _postprocess_resp(
        self, anchored_set: list[int], modify_set: list[int],
        summary_set: list[int], user_instruction: str, intention: str,
        initial_response: str,
    ) -> str:
        """Rewrite the initial response to satisfy all identified constraints.

        This is the most impactful step in the algorithm. It takes the model's
        raw response and uses a separate LLM call to rewrite it, incorporating:
        - Global constraints (e.g. "start with letter F")
        - Context-anchored content (referenced historical dialogue)
        - Modify requirements (refinements to previous responses)
        - Summary scope (which rounds to summarize)

        The output format is "## ANALYSIS & RATIONALE\\n...\\n## FINAL-RESPONSE\\n..."
        and the caller extracts the text after "FINAL-RESPONSE".

        If no relations were identified at all, this step is skipped (the
        initial response is used as-is).
        """
        relevant_info = self._build_postprocess_notebook(
            self._global_inst_set, anchored_set, modify_set, summary_set, user_instruction
        )
        prompt = POSTPROCESS_RESP_PROMPT.replace("{relevant_info}", relevant_info).replace(
            "{user_instruction}", user_instruction
        ).replace("{user_intention}", intention).replace("{initial_response}", initial_response)
        return self._call_llm(prompt)

    # ── Core algorithm: process one round ──────────────────────────────

    def _process_round(self, user_instruction: str) -> None:
        """Process one conversation round using the full GraphIF baseline algorithm.

        This is the heart of the GraphIF system. For each user turn, it:
        1. Connects global constraint edges from all active constraints to this round
        2. Builds topic-filtered history for the LLM
        3. Extracts the user's intention
        4. Iteratively identifies relations (action loop):
           - First iteration: use ACTION_PROMPT to choose an action
           - Subsequent iterations: use ACTION_UPDATE_PROMPT with notebook context
           - For each action: call the appropriate identification prompt, parse
             the result, add edges to the graph, and update the notebook
           - Loop terminates on "done" action, confirmed "topic" action, or
             when no new information is found (is_change == 0)
        5. Saves the identified relation sets for later use by on_model_response()

        This method does NOT generate or postprocess the response — that happens
        in on_model_response() after the model has generated its initial response.

        Corresponds to one iteration of the `for j, turn in enumerate(row['conv'])`
        loop in baselines/GraphIF/GraphIF.py (lines 89-366).
        """
        j = self._current_round

        # Step 0: Connect with global constraint nodes
        for recollection_id in self._global_inst_set:
            self._add_edge(j, recollection_id, "global constraint", 1)

        # Step 1: Build topic-filtered history
        hist_info = self._build_hist_info(j)

        # Step 2: Get user intention
        user_intention = self._get_intention(user_instruction)
        logger.info(f"Round {j}: intention={user_intention[:100]}")

        # Save for on_model_response
        self._last_intention = user_intention
        self._last_instruction = user_instruction

        # Step 3: Iterative action loop
        id_list: list[int] = []
        action_list: list[str] = []
        anchored_set: list[int] = []
        modify_set: list[int] = []
        summary_set: list[int] = []
        misjudge_topic = False
        action_answer = ""

        while "done" not in action_answer:
            is_change = 0
            is_update = bool(id_list)

            notebook = self._get_notebook(
                self._history_info_list, self._global_inst_set,
                anchored_set, modify_set, summary_set,
            )
            thought = self._get_thought(action_list, notebook)

            if not is_update:
                action_resp = self._get_action(
                    user_instruction, user_intention, hist_info, misjudge_topic
                )
            else:
                summary = self._build_summary_str(
                    self._global_inst_set, anchored_set, modify_set, summary_set, id_list
                )
                action_resp = self._get_action_update(
                    user_instruction, user_intention, thought, summary, hist_info
                )

            logger.info(f"Round {j}: action_resp={action_resp[:200]}")
            action_reason = self._extract_rationale(action_resp)
            action_answer = self._parse_answer(action_resp)
            action_list.append(action_answer)
            logger.info(f"Round {j}: action={action_answer}")

            candidate_id = self._get_candidate_ids(j, id_list)

            if "global" in action_answer:
                if j not in self._topic_set[self._topic_header]:
                    self._topic_set[self._topic_header].append(j)
                if j not in self._global_inst_set:
                    self._global_inst_set.append(j)
                    id_list.append(j)
                    is_change = 1
                    logger.info(f"Round {j}: identified as global constraint")

            elif "anchor" in action_answer:
                if j not in self._topic_set[self._topic_header]:
                    self._topic_set[self._topic_header].append(j)
                if is_update:
                    anchored_resp = self._get_context_anchored_update(
                        user_instruction, hist_info, user_intention, notebook,
                        action_reason, j, id_list, candidate_id,
                    )
                else:
                    anchored_resp = self._get_context_anchored(
                        user_instruction, hist_info, user_intention, action_reason,
                        j, candidate_id,
                    )
                logger.info(f"Round {j}: locating anchored={anchored_resp[:200]}")
                chosen_id = self._parse_round_id(anchored_resp)
                if 0 <= chosen_id < j:
                    if chosen_id not in id_list:
                        id_list.append(chosen_id)
                    is_change = 1
                    anchored_set.append(chosen_id)
                    score = self._parse_score(anchored_resp)
                    self._add_edge(j, chosen_id, "context_anchored", score)
                    logger.info(f"Round {j}: context_anchored with round {chosen_id}")
                else:
                    logger.warning(f"Round {j}: invalid anchored id {chosen_id}")

            elif "modify" in action_answer:
                if j not in self._topic_set[self._topic_header]:
                    self._topic_set[self._topic_header].append(j)
                if is_update:
                    modify_resp = self._get_modify_update(
                        user_instruction, hist_info, user_intention, notebook,
                        action_reason, j, id_list, candidate_id,
                    )
                else:
                    modify_resp = self._get_modify(
                        user_instruction, hist_info, user_intention, action_reason,
                        j, candidate_id,
                    )
                logger.info(f"Round {j}: locating modify={modify_resp[:200]}")
                chosen_id = self._parse_round_id(modify_resp)
                if 0 <= chosen_id < j:
                    if chosen_id not in id_list:
                        id_list.append(chosen_id)
                    is_change = 1
                    modify_set.append(chosen_id)
                    score = self._parse_score(modify_resp)
                    self._add_edge(j, chosen_id, "modify", score)
                    logger.info(f"Round {j}: modify with round {chosen_id}")
                else:
                    logger.warning(f"Round {j}: invalid modify id {chosen_id}")

            elif "summary" in action_answer:
                if j not in self._topic_set[self._topic_header]:
                    self._topic_set[self._topic_header].append(j)
                summary_resp = self._get_summary_identify(
                    user_instruction, hist_info, user_intention, action_reason,
                    candidate_id, j,
                )
                logger.info(f"Round {j}: locating summary={summary_resp[:200]}")
                summary_ids = self._parse_round_id_list(summary_resp)
                score = self._parse_score(summary_resp)
                for sid in summary_ids:
                    if 0 <= sid < j:
                        summary_set.append(sid)
                        if sid not in id_list:
                            id_list.append(sid)
                        is_change = 1
                        self._add_edge(j, sid, "summary", score)
                        logger.info(f"Round {j}: summary with round {sid}")

            elif "topic" in action_answer:
                logger.info(f"Round {j}: preliminary new topic identification")
                check_resp = self._check_topic(user_instruction, hist_info, user_intention, j)
                check_answer = check_resp.lower().split("answer")[-1]
                if "yes" in check_answer:
                    logger.info(f"Round {j}: confirmed new topic")
                    if len(self._topic_set) > 1:
                        choose_resp = self._choose_topic(user_instruction, user_intention)
                        chosen_id = self._parse_round_id(choose_resp)
                        if chosen_id >= 0 and chosen_id < len(self._topic_set):
                            self._topic_header = chosen_id
                        else:
                            new_topic_id = len(self._topic_set)
                            self._topic_set[new_topic_id] = [j]
                            self._topic_header = new_topic_id
                    else:
                        new_topic_id = len(self._topic_set)
                        self._topic_set[new_topic_id] = [j]
                        self._topic_header = new_topic_id
                    break
                else:
                    logger.info(f"Round {j}: corrected - not a new topic")
                    misjudge_topic = True
                    continue

            else:
                logger.info(f"Round {j}: done")
                break

            if is_change == 0:
                logger.warning(f"Round {j}: no information update, force break")
                break

        # Save per-round state for on_model_response
        self._last_round_anchored = anchored_set
        self._last_round_modify = modify_set
        self._last_round_summary = summary_set
        self._last_round_processed = j
        self._current_round += 1

    # ── Query operations ───────────────────────────────────────────────
    #
    # These methods format the graph's current state as human-readable text.
    # Used both for injecting context in auto mode (prepare_model_messages)
    # and for returning tool results in tool mode (execute).

    def _query_relations(self, target_round: int | None = None) -> str:
        """Format all relations involving a target round as readable text.

        Shows both outgoing (this round references others) and incoming
        (others reference this round) edges. Used for context injection
        and as the query_relations tool result.
        """
        if not self._edge_set:
            return "No graph built yet. Call build_graph first."
        if target_round is None:
            target_round = self._current_round - 1
        outgoing = [e for e in self._edge_set if e["head"] == target_round]
        incoming = [e for e in self._edge_set if e["tail"] == target_round]
        lines = [f"## Relations for Round {target_round}\n"]
        if outgoing:
            lines.append("### Outgoing (this round references):")
            for e in outgoing:
                label = e["label"]
                lines.append(f"- **{label}** → Round {e['tail']} [confidence: {e['score']:.2f}]")
        if incoming:
            lines.append("\n### Incoming (referenced by these rounds):")
            for e in incoming:
                lines.append(f"- Round {e['head']} → **{e['label']}** ← this round")
        if not outgoing and not incoming:
            lines.append("No relations found (new topic or standalone).")
        return "\n".join(lines)

    def _get_global_constraints(self) -> str:
        """List all active global constraints with their source instructions."""
        global_edges = [e for e in self._edge_set if e["label"] == "global constraint"]
        if not global_edges and not self._global_inst_set:
            return "No global constraints found."
        lines = ["## Active Global Constraints\n"]
        for rid in self._global_inst_set:
            if rid < len(self._history_info_list):
                item = self._history_info_list[rid]
                lines.append(f"- **Round {rid}**")
                lines.append(f"  Instruction: {item.instruction[:200]}")
                lines.append("")
        return "\n".join(lines)

    def _visualize(self) -> str:
        """Generate a text visualization of the graph, grouped by topic."""
        lines = ["## Graph Visualization\n"]
        for topic_id, rounds in self._topic_set.items():
            lines.append(f"### Topic {topic_id} {'(active)' if topic_id == self._topic_header else ''}")
            lines.append(f"Rounds: {rounds}")
            for r in rounds:
                outgoing = [e for e in self._edge_set if e["head"] == r and e["tail"] in rounds]
                for e in outgoing:
                    lines.append(f"  [{r}] --{e['label']}({e['score']:.2f})--> [{e['tail']}]")
            lines.append("")
        global_edges = [e for e in self._edge_set if e["label"] == "global constraint"]
        if global_edges:
            lines.append("### Global Constraints")
            for e in global_edges:
                lines.append(f"  [{e['head']}] --global_constraint--> [{e['tail']}]")
        return "\n".join(lines)

    # ── Environment interface ──────────────────────────────────────────

    def get_tools(self) -> list[dict]:
        """Return tool schemas for the agent. Only in tool mode."""
        if self.config.mode == "tool":
            return [GRAPHIF_TOOL]
        return []

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        """Execute a tool call from the agent.

        In tool mode, the agent can call:
        - build_graph: runs _process_round() for the latest user instruction
        - query_relations: returns the relation summary for a target round
        - get_global_constraints: lists all active global constraints
        - visualize: returns a text visualization of the graph
        """
        if tool_name == "bash":
            return {"output": action.get("command", ""), "returncode": 0, "exception_info": ""}
        if tool_name != "graphif":
            return {
                "output": json.dumps({"error": f"Unknown tool: {tool_name}"}),
                "returncode": 1,
                "exception_info": f"Unknown tool: {tool_name}",
            }
        args = action.get("args", {})
        operation = args.get("operation", "build_graph")
        target_round = args.get("target_round")
        try:
            if operation == "build_graph":
                result = self._build_graph_incremental()
            elif operation == "query_relations":
                result = self._query_relations(target_round)
            elif operation == "get_global_constraints":
                result = self._get_global_constraints()
            elif operation == "visualize":
                result = self._visualize()
            else:
                result = f"Unknown operation: {operation}"
            return self._make_output(result, returncode=0)
        except Exception as e:
            logger.exception(f"GraphIF operation failed: {e}")
            return self._make_output(f"Error: {e}", returncode=1)

    def _build_graph_incremental(self) -> str:
        """Build graph incrementally by processing any unprocessed user instructions.

        Used in tool mode when the agent calls build_graph. Extracts user/assistant
        pairs from the conversation and processes any rounds that haven't been
        processed yet (round_id >= _current_round).
        """
        pairs = self._extract_user_assistant_pairs()
        if not pairs:
            return "No conversation history to analyze."
        # Process rounds that haven't been processed yet
        # For tool mode, we process the latest unprocessed user instruction
        for round_id in range(len(pairs)):
            if round_id < self._current_round:
                continue
            # In tool mode, we may not have the assistant response yet,
            # so we process the user instruction for graph analysis only
            user_instruction = pairs[round_id][0]
            self._process_round(user_instruction)
        return (
            f"Graph built: {len(self._history_info_list)} history items, "
            f"{len(self._edge_set)} edges, {len(self._topic_set)} topics. "
            f"Last processed: Round {self._current_round - 1}"
        )

    def prepare_model_messages(self, messages: list[dict], _template_vars: dict | None = None) -> list[dict]:
        """Auto-mode hook: analyze the user message and inject graph context.

        Called by DefaultAgent.query() before sending messages to the model.

        In default mode:
        1. Detect if there's a new user message (different from last processed)
        2. If so, run _process_round() to build the relation graph for this turn
        3. Build a text summary of the identified relations and global constraints
        4. Inject that summary into the latest user message (append or replace)

        In tool mode: returns messages unchanged (the agent manages analysis itself).
        """
        if self.config.mode != "default":
            return messages
        latest = self._latest_user_index_and_content(messages)
        if latest is None:
            return messages
        idx, content = latest
        if idx != self._last_auto_user_idx or content != self._last_auto_user_content:
            self._process_round(content)
            relation = self._query_relations()
            constraints = self._get_global_constraints()
            self._last_auto_summary = f"{relation}\n\n{constraints}".strip()
            self._last_auto_user_idx = idx
            self._last_auto_user_content = content
        if not self._last_auto_summary:
            return messages
        return self._inject_into_latest_user(messages, self._last_auto_summary)

    def on_model_response(self, messages: list[dict], response: dict) -> None:
        """Post-model hook: postprocess response, generate summary, update history.

        Called by DefaultAgent after the model generates a response. This is where
        the final response is produced:

        1. Extract the assistant's response content (the "initial response")
        2. If any relations were identified (anchored/modify/summary/global):
           Call _postprocess_resp() to rewrite the response satisfying all constraints
           Parse "## FINAL-RESPONSE" section from the postprocessed output
        3. If no relations: use the initial response as-is
        4. Replace the response content in-place (mutates the response dict)
        5. Generate a dialogue summary via CONV_SUMMARY_PROMPT
        6. Append a HistoryItem to _history_info_list for future rounds

        This corresponds to baseline's post-processing + summary generation
        (GraphIF.py lines 338-363).
        """
        # Extract assistant content
        assistant_content = response.get("content", "")
        if isinstance(assistant_content, list):
            assistant_content = " ".join(
                c.get("text", "") for c in assistant_content if isinstance(c, dict)
            )
        if not assistant_content or self._last_round_processed < 0:
            return

        user_instruction = self._last_instruction
        intention = self._last_intention
        j = self._last_round_processed

        # Postprocess response
        if self._last_round_anchored or self._last_round_modify or self._last_round_summary or self._global_inst_set:
            post_resp = self._postprocess_resp(
                self._last_round_anchored, self._last_round_modify,
                self._last_round_summary, user_instruction, intention,
                assistant_content,
            )
            parts = re.split(r"final-response", post_resp, flags=re.IGNORECASE)
            if len(parts) > 1:
                final_response = parts[-1].strip()
            else:
                logger.warning("'final response' not found in postprocessed output")
                final_response = assistant_content
        else:
            final_response = assistant_content

        # Update response content in-place
        response["content"] = final_response

        # Generate dialogue summary
        conv_str = f"Instruction:{user_instruction}\nResponse:{final_response}"
        conv_summary_raw = self._get_summary_dialogue(conv_str)

        # Parse summary - try JSON, fallback to raw
        conv_summary = conv_summary_raw
        try:
            # Try to extract JSON from summary
            match = re.search(r'\{.*\}', conv_summary_raw, re.DOTALL)
            if match:
                summary_json = json.loads(match.group(0))
                inst = summary_json.get("Instruction", "")
                resp = summary_json.get("Response", "")
                if inst and resp:
                    conv_summary = f"Instruction: {inst}\nResponse: {resp}"
        except (json.JSONDecodeError, AttributeError):
            pass

        # Update history
        self._history_info_list.append(HistoryItem(
            instruction=user_instruction,
            response=final_response,
            conv_summary=conv_summary,
            initial_response=assistant_content,
            intention=intention,
            anchored_set=list(self._last_round_anchored),
            modify_set=list(self._last_round_modify),
            summary_set=list(self._last_round_summary),
            topic_id=self._topic_header,
        ))

        # Ensure current round is in topic set
        if j not in self._topic_set[self._topic_header]:
            self._topic_set[self._topic_header].append(j)

        logger.info(f"Round {j}: history updated, final response length={len(final_response)}")

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        """Provide template variables for the agent's system/instance Jinja2 templates.

        These variables are used in graphif.yaml / graphif-auto.yaml templates:
        - graph_summary: human-readable graph status line
        - graph_active_constraints: count of global constraints
        - graph_related_turns: list of round IDs referenced by the last round
        - graphif_mode: current mode string ("tool" or "default")
        - _suppress_tools: in default mode, prevents tool calling by the model
        """
        last_round = self._current_round - 1 if self._current_round > 0 else 0
        global_count = len(self._global_inst_set)
        related_edges = [
            e for e in self._edge_set
            if e["head"] == last_round and e["label"] != "global constraint"
        ]
        mode_hint = (
            "Graph analysis is automatic in current mode. No tool call needed."
            if self.config.mode == "default"
            else "Graph analysis is tool-driven. Call graphif when needed."
        )
        return {
            "graph_summary": f"Graph: {len(self._history_info_list)} history items, {len(self._edge_set)} edges, {global_count} global constraints",
            "graph_active_constraints": global_count,
            "graph_related_turns": [e["tail"] for e in related_edges],
            "graph_topic_id": self._topic_header,
            "graphif_mode": self.config.mode,
            "graphif_prompt_hint": mode_hint,
            "graphif_auto_prompt_hint": mode_hint,
            "_suppress_tools": self.config.mode == "default",
        }

    def serialize(self) -> dict:
        """Serialize the environment state for trajectory logging.

        Includes all graph state (history, edges, topics) so the trajectory
        can be analyzed after execution to understand what relations were
        identified and how the graph evolved.
        """
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            },
            "history_info_list": [
                {
                    "instruction": h.instruction,
                    "response": h.response,
                    "conv_summary": h.conv_summary,
                    "initial_response": h.initial_response,
                    "intention": h.intention,
                    "anchored_set": h.anchored_set,
                    "modify_set": h.modify_set,
                    "summary_set": h.summary_set,
                    "topic_id": h.topic_id,
                }
                for h in self._history_info_list
            ],
            "global_inst_set": self._global_inst_set,
            "edge_set": self._edge_set,
            "topic_set": self._topic_set,
            "topic_header": self._topic_header,
            "current_round": self._current_round,
        }

    # ── Utility methods ────────────────────────────────────────────────

    def _make_output(self, output_text: str, *, returncode: int = 0) -> dict[str, Any]:
        """Standard output format for execute() results."""
        return {"output": output_text, "returncode": returncode, "exception_info": "", "extra": {"visible": True}}

    @staticmethod
    def _latest_user_index_and_content(messages: list[dict]) -> tuple[int, str] | None:
        """Find the last user message in the message list.

        Searches backwards from the end. Returns (index, content) or None.
        Handles both string content and list-of-dict content (multimodal).
        """
        for idx in range(len(messages) - 1, -1, -1):
            msg = messages[idx]
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, list):
                    content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
                return idx, str(content)
        return None

    def _extract_user_assistant_pairs(self) -> list[tuple[str, str]]:
        """Extract (user, assistant) message pairs from the conversation.

        Used in tool mode by _build_graph_incremental() to find unprocessed
        user instructions. Each pair represents one dialogue turn.
        """
        if self._get_messages is None:
            return []
        messages = self._get_messages()
        pairs = []
        for i in range(len(messages)):
            msg = messages[i]
            if msg.get("role") == "user":
                content = msg.get("content", "") or ""
                if isinstance(content, list):
                    content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
                for j in range(i + 1, len(messages)):
                    if messages[j].get("role") == "assistant":
                        resp_content = messages[j].get("content", "") or ""
                        if isinstance(resp_content, list):
                            resp_content = " ".join(c.get("text", "") for c in resp_content if isinstance(c, dict))
                        pairs.append((str(content), str(resp_content)))
                        break
                    elif messages[j].get("role") == "user":
                        pairs.append((str(content), ""))
                        break
        return pairs

    def _inject_into_latest_user(self, messages: list[dict], summary: str) -> list[dict]:
        """Inject graph context into the latest user message (default mode).

        Creates a shallow copy of messages to avoid mutating the agent's message list.
        Strategy "append": adds context after the user's content.
        Strategy "replace": overwrites the user's content entirely.
        """
        out = [dict(m) for m in messages]
        latest = self._latest_user_index_and_content(out)
        if latest is None:
            return messages
        idx, content = latest
        if self.config.injection_strategy == "replace":
            out[idx]["content"] = f"{self.config.auto_prompt_prefix}{summary}"
        else:
            out[idx]["content"] = f"{content}\n\n{self.config.auto_prompt_prefix}{summary}"
        return out
