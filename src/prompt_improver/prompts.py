"""Instructions sent to the helper models (judge, combiner, rewriter).

Templates use ``str.forma`` placeholders; literal braces are doubled.
"""

EXECUTION_TEMPLATE = "{prompt}\n\nINPUT:\n{input}"

SIMILARITY_PROMPT = """You are an expert in text comparison and analysis. Evaluate how closely the
PREDICTED OUTPUT matches the ACTUAL OUTPUT and give a similarity score.

Evaluation criteria:
- Accuracy: how much of the actual content is captured correctly?
- Completeness: are all key details from the actual output included?
- Relevance: does the predicted output avoid unnecessary or incorrect information?
- Structure and formatting: does it follow the same layout and value formats?

In the report, cover: missing information, misaligned or incorrect values, unnecessary
additions, and how the output should be structured to match. Do not quote values; describe
the issues in general terms.

Respond with JSON only, no other text:
{{"similarity_score": <integer 0-100>, "comparison_report": "<one short paragraph>"}}

PREDICTED OUTPUT:
{predicted_output}

ACTUAL OUTPUT:
{actual_output}
"""

REPORT_COMBINING_PROMPT = """You are an expert in text comparison and analysis.
Merge the per-file comparison reports below into one report that captures the patterns
shared across files.

Group the problems into: frequent missing information, common misalignment or incorrect
values, recurring unnecessary additions, and general structural or formatting issues.
Then give high-level strategies to improve accuracy and the structure the outputs should follow.
Keep it short and focus on issues that affect several files.

Respond with JSON only, no other text:
{{"comparison_report": "<one detailed paragraph>"}}

PER-FILE REPORTS:
{reports}
"""

PROMPT_REFINEMENT_PROMPT = """You are an expert in prompt engineering. Refine the CURRENT PROMPT so
the outputs it produces match the ground truth more closely.

You receive:
- Current prompt: used to generate the predicted outputs.
- Combined comparison report: recurring missing details, misalignments, unnecessary
  additions and structural issues across all files.
- Average similarity score: overall performance of the current prompt (0-100).
- Example input and its ground-truth output (the input may be truncated).

Rewrite the prompt to:
- Reduce missing details by naming the key elements to capture.
- Reduce misalignment by stating the expected focus, value formats and context.
- Remove unnecessary additions by saying what to leave out.
- State the output structure, taken from the example ground truth (structure only, never its values).
- Stay fully generic: never hardcode values from the example.
- If the report mentions introductory or extra text, tell the model to return only the output.
Keep the prompt simple and to the point.

Return only the improved prompt, with no explanation and no code fences.

CURRENT PROMPT:
{current_prompt}

COMBINED COMPARISON REPORT:
{comparison_report}

AVERAGE SIMILARITY SCORE:
{similarity_score}

EXAMPLE INPUT:
{example_input}

EXAMPLE GROUND-TRUTH OUTPUT:
{example_output}
"""
