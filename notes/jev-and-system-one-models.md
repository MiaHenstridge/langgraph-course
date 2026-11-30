# Jev & System One Models (Decision Models)

## System One vs. System Two thinking

| System One | System Two |
|---|---|
| **Fast**, automatic, effortless | **Slow**, deliberate, effortful |
| Intuitive, runs on heuristics and pattern-matching | Analytical, follows rules and logic step by step |
| Unconscious; always on | Conscious; must be engaged on purpose |
| Low cognitive load; can multitask | High cognitive load; limited attention, easily depleted |
| Driven by emotion, associations and past experience | Driven by reasoning, evidence and calculation |
| Prone to systematic biases (anchoring, availability, framing) | Can catch and correct biases, but is "lazy" and often defers to System One |
| Good for familiar, routine, time-pressured situations | Good for novel, complex or high-stakes decisions |
| e.g. recognising a face, reading a simple word, driving on an empty road | e.g. solving 17 × 24, comparing two loan offers, parking in a tight space |

* LLMs are System Two models
* System Two models are useful for more complex tasks like generating code, text
* However, if we just need to classify something, would be an overkill.
* System One models are suitable for these tasks - more cost-efficient, same performance

## Jev's Three Question Types
* Jev can't write text at all. Instead, every question has a fixed **type**, and the type decides the shape of the answer.
* 3 types: **Noul, Choice, Score**
* All three take the same input: **state** (string, JSON), plus the **question** you want answered about it. 
* E.g., A support ticket as `state`
```text
"Hi, I've been trying to connect my Stripe account for 3 days and the integration keeps failing. I'm losing sales. Please help ASAP"
```

### Noul: yes or no
* Answer is **probability that the answer is yes** (a number between 0 and 1)
* You can decide on the cutoff threshold

```json
"urgent": Noul(instructions="Does this ticket require a response within the hour?")
```

### Choice: pick one label
* **Picks one label** from a set you define
* Good practice to include an **escape hatch** like `other`
* Answer is the winning `choice` (`technical`) and a `probabilities` entry for every label (`technical 0.95, billing 0.05, ...`)

```json
"department": Choice(
    instructions="Which team should handle this ticket?",
    criteria={
        "billing": "Payments, invoices, refunds, or subscription changes.",
        "technical": "Bugs, errors, outages, or integration failures.",
        "sales": "Pricing, plans, or purchasing questions.",
        "other": "None of the above.",
    },
)
```

### Score: a level on a scale
* Places the state on an **ordered scale**
* You list the levels from lowest to highest, starting from 0
* Answer is a `score`, a `legend` mapping each number to its description, and `probabilities` per level.

```json
"frustration": Score(
    instructions="How frustrated does the customer appear?",
    criteria=["Calm and neutral.", "Concerned but civil.", "Angry or using strong language."],
)
```

### Asking several at once
* Put all your questions in one request, and Jev answers them in parallel.

```json
response = classifier.invoke({
    "state": ticket,
    "questions": {"urgent": ..., "department": ..., "frustration": ...},
})
```

## Choosing between Jev and traditional LLMs
* Jev - fast decisions, no written text: cheap and fast
    * E.g., triage & model routing - a good use case for Jev
    * E.g., Tool call gating (i.e., is the tool risky) - especially useful for coding agents. Extremely useful task for Jev.
    * E.g., bug reports (classification, severity, topic)
* Use case in practice: Real-time, high volume jobs
* Where Jev does not fit
    * Writing
    * Image, audio, video
    * Open questions