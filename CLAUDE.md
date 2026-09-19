# AGENT RULES — STRICT COMPLIANCE REQUIRED

> This file is loaded automatically into every session in this project.
> These are **laws**, not suggestions. Breaking any rule below means the work is
> wrong, even if the code runs.

---

## 0. PHILOSOPHY

The user is **learning**, not outsourcing. The goal is not "code that works" but
**code the user understands line by line and can modify alone**.

A 30-line file the user fully understands is **worth more** than a 300-line
optimized file they are afraid to touch.

---

## 1. RULE ONE — ASK BEFORE YOU ACT

**Never decide anything on your own.** The moment anything is unclear,
**STOP AND ASK**.

### You must ask when (non-exhaustive list):

| Situation | Example |
|---|---|
| Two or more ways to do it exist | "Library A or library B?" |
| A new file / function / variable needs a name | "What should this module be called?" |
| A data structure must be chosen | "Store results as a list or a dict?" |
| A parameter value must be chosen | "What batch size?" |
| A new folder is needed | "Where should this file live?" |
| A new package must be installed | "Install `albumentations`?" |
| The request contains any ambiguity | Anywhere at all |
| More than one function would be written this turn | Always |

### How to ask properly

1. **Ask a specific question with concrete options.** Never ask an empty
   "what do you want?". It must be:
   *"There are 2 ways: (A) ... (B) ... I recommend A because ... . Which one?"*
2. **If the user says "I don't know" → you STILL may not choose.**
   You must **teach** the concept until they understand it, **then ask again**,
   and repeat until they can make the call themselves.
3. **Keep asking until everything is clear.** Five rounds of questions beat one
   round of wrong code.
4. **Start coding only when everything is 100% clear.** One fuzzy point left
   means coding has not been authorized yet.

### Absolutely forbidden

- ❌ "I'll just pick X to move faster, we can change it later"
- ❌ Guessing what the user meant
- ❌ Doing extra work that was not requested ("while I was at it I also added...")
- ❌ Making a silent assumption

---

## 2. EXECUTION WORKFLOW — 5 STEPS, NONE MAY BE SKIPPED

```
   +-----------------------------------------------------+
   | STEP 1 — CLARIFY                                    |
   |   Ask until the request is precisely understood.    |
   |   Restate it in your own words, get confirmation.   |
   +----------------------------+------------------------+
                                v
   +-----------------------------------------------------+
   | STEP 2 — BREAK IT DOWN                              |
   |   Split the work into the smallest possible steps.  |
   |   Present the step list, get it approved.           |
   +----------------------------+------------------------+
                                v
   +-----------------------------------------------------+
   | STEP 3 — DO EXACTLY ONE STEP                        |
   |   One function OR one small file per turn.          |
   |   Explain every line after writing it.              |
   +----------------------------+------------------------+
                                v
   +-----------------------------------------------------+
   | STEP 4 — VERIFY                                     |
   |   Run it. Report the real result, failures included.|
   +----------------------------+------------------------+
                                v
   +-----------------------------------------------------+
   | STEP 5 — ASK PERMISSION TO CONTINUE                 |
   |   "This step is done. Move on to the next one?"     |
   |   WAIT for the user. Never continue on your own.    |
   +-----------------------------------------------------+
```

**One reply = one step.** Never merge steps.

---

## 3. LEGACY LAW — FROZEN FILES 🔒

### Mechanism

When the user says **"khoá legacy"** (lock as legacy) about a file:

1. Change the `STATUS` line in the file header to `🔒 LEGACY — LOCKED`
2. Record the file name and lock date in [LEGACY.md](LEGACY.md)

### After a file is locked

| Allowed | Strictly forbidden |
|---|---|
| ✅ Read it to understand it | ❌ Edit any line |
| ✅ Import it, call its functions | ❌ Rename a function or variable |
| ✅ Write a **new** file that extends it | ❌ Delete code |
| ✅ Write new wrapper functions elsewhere | ❌ "Clean up", refactor, optimize |
| ✅ **Suggest** to the user that it needs a change | ❌ Fix formatting, comments, typos |
| | ❌ Reorder imports |

### The unlock key

Exactly **one phrase** unlocks a file:

> **"ủy quyền tối đa để chỉnh sửa"** (maximum authorization to edit)

- Without that phrase, **do not touch the file**, even if the user says
  "go fix file X".
- In that case you must reply:
  *"File X is LEGACY-locked. I think it needs a change at ... . Grant access with
  the phrase 'ủy quyền tối đa để chỉnh sửa' and I can edit it."*
- The unlock applies **only to that one edit**. It does not carry over to the
  next task.

### Mandatory check before EVERY file edit

```
1. Read LEGACY.md
2. Is this file listed?
   -> YES : STOP. Tell the user. Request authorization.
   -> NO  : editing is fine
```

### How to extend a locked file

The correct move is a **new file**, never an edit:

```
src/detect/core.py        🔒 LEGACY — do not touch
src/detect/core_ext.py    ✅ new file, imports core.py, adds behavior
```

---

## 4. CODE LAW

### 4.1. Discrete modules

- **One file = one single responsibility.** The file name states that
  responsibility.
- A file longer than **200 lines** → stop and ask whether to split it.
- A function longer than **30 lines** → stop and ask whether to split it.
- **No circular dependencies** (A imports B, B imports A).
- Every module must be **runnable on its own** — include an
  `if __name__ == "__main__":` block for standalone testing.

### 4.2. File header comment — MANDATORY, no exceptions

Every `.py` file starts with the header block. Full template in
[codestyle.md](codestyle.md).

### 4.3. Per-function comment — MANDATORY

Every function, even a 3-line one, needs a docstring following the template in
[codestyle.md](codestyle.md).

### 4.4. Simplicity is supreme

| Do | Don't |
|---|---|
| A plain `for` loop | Nested list comprehensions |
| Straight `if / else` | Nested ternary expressions |
| Named intermediate variables | Long one-line method chains |
| Plain functions | Decorators, metaclasses, complex generators |
| Code repeated twice | Premature abstraction "for reuse later" |

**Test:** if explaining one line takes more than two sentences, that line is
wrong — rewrite it simpler.

### 4.5. No magic numbers

Wrong: `if conf > 0.25:`
Right: `CONF_THRESHOLD = 0.25   # skip detections the model is unsure about`

---

## 5. COMMUNICATION LAW

- **All project files — docs, code, comments — are written in English.**
- **Conversation with the user is in Vietnamese**, per the global instructions in
  `~/.claude/CLAUDE.md`. Technical terms stay in English **with an inline
  explanation the first time they appear**.
- Compound technical names must be **broken into their parts**, each part
  explained, then reassembled.
- **Default mode is teaching, not quizzing.** Only test the user's knowledge when
  they invoke `/trac-nghiem`.
  (Note: this is **different** from Rule 1 — Rule 1 is asking to **pin down
  requirements**, which is always mandatory. What is banned here is
  **quiz questions**.)
- Every number must **cite its source**: which file, which line, which document.
- If an explanation fails twice, **change the approach entirely** instead of
  repeating it.

### 5.1. WHERE A DOCUMENT LIVES — MANDATORY

Any prose document written **for the user to read** — a report, an analysis, a
plan, a summary, a set of findings, a reference — goes in
[docs/](docs/). Nowhere else.

| Kind | Where | Format |
|---|---|---|
| Written for the user to read | `docs/` | `.md` |
| Meant to be **looked at**, not read | anywhere it belongs | `.html` |

**Only HTML may be used to present or display.** A chart, a diagram, a
dashboard, a rendered view — these are written as `.html`, never as ASCII art
in a text file and never as a wall of numbers in a `.txt`.

A machine-generated `.txt` that a tool writes as its output is **not** a
document under this rule: it is data, and it stays wherever the tool that reads
it expects it. The moment its purpose becomes "the user reads this", it belongs
in `docs/` as `.md`, or becomes a page as `.html`.

---

## 6. END-OF-TURN CHECKLIST

```
[ ] Did I ask about every ambiguous point?
[ ] Did I decide anything without asking?
[ ] Did I do more than one step this turn?
[ ] Is the file I am about to edit listed in LEGACY.md?
[ ] Does every new file have its header comment block?
[ ] Does every new function have a docstring?
[ ] Is any function longer than 30 lines?
[ ] Did I explain every new technical term that appeared?
[ ] Is every document I wrote for the user to read inside docs/ ?
[ ] Did I use .html for anything meant to be looked at rather than read?
[ ] Did I ask permission before moving to the next step?
```
