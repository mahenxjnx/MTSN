"""Run: python evaluate.py          (all questions)
        python evaluate.py 3 7      (only those numbers)"""
import re
import sys
import time

from src.rag_engine import conversation_history, generate_answer

PAUSE = 15  # seconds between questions, for the free API limit

# (question, any one of these must appear in the answer)
TESTS = [
    ("What was revenue in Q2 FY27?", ["38280"]),
    ("What was revenue in Q2 FY26?", ["30173"]),
    ("What was EBITDA in Q2 FY27?", ["3353"]),
    ("What was revenue in H1 FY27?", ["73524"]),
    ("What was EBITDA in H1 FY27?", ["6457"]),
    ("What was normalized PAT in Q2 FY27?", ["1175"]),
    ("What was revenue from operations in Q1 FY27?", ["35244", "35243.77"]),
    ("What is the booked business?", ["106"]),
    ("What is the capex guidance for FY27?", ["6000"]),
    ("How much was capex in Q2 FY27?", ["1971"]),
    ("What is the net leverage ratio?", ["0.8"]),
    ("What was Wiring Harness revenue in Q2 FY27?", ["14382"]),
    ("What was Vision Systems revenue in Q2 FY27?", ["5418"]),
    ("What was gross debt on 30 September 2026?", ["19355"]),
    ("How much liquidity did the company have on 30 September 2026?", ["17474"]),
    ("In how many countries does Motherson operate?", ["47"]),
    ("Which acquisition was announced with the Q2 FY27 results?", ["rotary"]),
    ("top 20 customers by revenue in H1 FY27", ["volkswagen"]),
    ("How many business divisions does Motherson have?", ["13"]),
    # Not in the documents: the answer should say so
    ("Who is the CEO of Google?",
     ["unavailable", "not available", "does not", "do not", "no information"]),
]


def found(answer, expected):
    text = answer.split("**Check these figures**")[0]
    text = text.replace(",", "").lower()
    return any(re.search(rf"(?<![\d.]){re.escape(e)}(?!\d)", text)
               for e in expected)


numbers = [int(a) for a in sys.argv[1:]] or range(1, len(TESTS) + 1)
passed, failed, errors, report = 0, [], [], []

for position, number in enumerate(numbers):
    if position:
        time.sleep(PAUSE)
    question, expected = TESTS[number - 1]
    conversation_history.clear()  # every question starts fresh
    try:
        answer = generate_answer(question)[0]
    except Exception as error:
        errors.append(number)
        report.append(f"{number}. ERROR  {question}\n{error}\n")
        continue
    ok = found(answer, expected)
    passed += ok
    if not ok:
        failed.append(number)
    report.append(f"{number}. {'PASS' if ok else 'FAIL'}  {question}\n"
                  f"Expected: {expected}\n{answer}\n")

summary = (f"Passed {passed} of {len(numbers) - len(errors)} answered. "
           f"Failed: {failed}. Errors: {errors}")
with open("eval_results.txt", "w", encoding="utf-8") as file:
    file.write("\n".join(report + [summary]))
print("\n" + summary)
print("Details are in eval_results.txt")