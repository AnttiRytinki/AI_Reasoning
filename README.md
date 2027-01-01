# AI Reasoning Benchmark

Compare search and refinement strategies around a fixed small language model. The initial benchmark uses ten independently generated arithmetic problems with `qwen3:1.7b` on Ollama.

## Installation on Linux Mint

Use the distribution's Python 3.12 and APT packages.

```bash
sudo apt update
sudo apt install python3 python3-requests python3-matplotlib python3-tk
```

The default Ollama endpoint is `http://192.168.1.32:11434/api/generate`. The model must be installed on that Ollama host. If needed, run `ollama pull qwen3:1.7b` on the host. GPU inference runs on the Ollama host. The benchmark client needs network access to that host.

## Run the experiment

From the project directory, run the default ten-problem benchmark.

```bash
python3 benchmark.py
```

A live Matplotlib window updates after each completed problem/algorithm run. The three plots show accuracy versus mean cumulative output tokens, mean cumulative wall-clock seconds, and generation. Close the window after the final results to exit.

You can customize the problem seed, compute limits and output directory.

```bash
python3 benchmark.py --problems 10 --seed 42 \
  --generations 3 --population 3 --max-calls 16 \
  --max-output-tokens 4096 --num-predict 256 \
  --output benchmark_results/my_test
```

For a machine without a graphical display, use `--headless` to save the PNG or `--no-plot` to run with only `python3-requests` installed. The default output directory is uniquely timestamped under `benchmark_results/`. An explicitly supplied output directory must be new.

Use `python3 benchmark.py --help` to see additional options, including the model, complete generate API URL, context size, temperature, request timeout and `--verbose` for printing individual LLM responses.

## ScoutsD model comparison

The Scout algorithms use the same generator, evaluator and budgets as the other search algorithms. The short default budget is suitable for a smoke test. Use a larger budget to give ScoutsD time to examine a valley and attempt an escape.

On the Ollama host, ensure that all three models are available.

```bash
ollama pull qwen3:1.7b
ollama pull qwen3:4b-q4_K_M
ollama pull qwen3:8b
```

Run the same ten paired problems on each model, serially, using the following comparison configuration. The three model names use the original Qwen3 Q4_K_M checkpoints with switchable thinking. The explicit `qwen3:4b-q4_K_M` tag is important because Ollama's `qwen3:4b` alias selects the 2507 dedicated thinking checkpoint. Its template starts a thinking block regardless of the requested `think:false` setting. A fresh seed (43) separates this experiment from the initial seed-42 development examples.

```bash
python3 benchmark.py --models qwen3:1.7b qwen3:4b-q4_K_M qwen3:8b \
  --algorithms direct sequential evolutionary scouts_local scouts_d \
  --problems 10 --seed 43 --generations 48 --population 3 \
  --max-calls 48 --max-output-tokens 4096 --num-predict 256 \
  --headless --output benchmark_results/my_model_comparison
```

The comparison command saves one complete result directory per model and creates a combined `comparison.csv` with final metrics from every completed model. The same problem IDs, problem questions, LLM seeds, and randomized execution orders are reused across all models. Per-model configuration files also record the model build, quantization and loaded memory reported by Ollama. A 4096-token context is used by default.

Analyze the Scout search events after the experiment to see how well the LLM's scores rank correct and incorrect candidates and whether a discovered correct answer was selected. The optional plot summarizes accuracy and costs across models.

```bash
python3 analyze_scouts.py benchmark_results/my_model_comparison --plot
```

This writes `scout_diagnostics.csv` with valid judgment counts, average model scores by independently verified correctness, within-problem score ranking (ties receive half credit), correct-candidate discovery and selection, and counts of local moves, scope reductions, valley visits, ridge crossings and restarts. The separate post-experiment `format_audit.csv` regrades final responses with a conservative parser that also recognizes Markdown-decorated final answers, boxed integers, comma grouping, and the final right-hand side of explicitly labeled arithmetic equalities. This audit preserves the original exact-format accuracy and applies the same additional extraction rules to every model and algorithm. `--plot` also saves `model_comparison.png` showing strict accuracy, hatched format-audit additions, output tokens and wall-clock costs.

For a focused experiment you can choose a subset with `--algorithms direct scouts_local scouts_d`. Include the direct baseline for paired improvement and regression metrics.

## Comprehensive nine-system comparison (Qwen3:1.7B)

`benchmark_comprehensive.py` freezes a single-model paired experiment with these nine systems: direct, native thinking, sequential refinement, self-consistency, beam search, evolutionary reasoning, ScoutsD, ScoutsD_2 and ScoutsD_3. Native thinking uses Ollama's `think:true` and allocates its whole output-token budget to one request. The other systems use non-thinking completions, a 512-token per-request cap, and the same total LLM budgets. Self-consistency votes on independently sampled, explicitly claimed integer answers. Beam search expands two alternative complete solutions per retained candidate and keeps a bounded beam ranked by the same LLM judge used for evolutionary and Scout selection.

Each of the seeds 101 and 102 generates ten new problems in each of three families, for 60 held-out problems in total. Arithmetic varies the number of operations, logic uses uniquely solvable ordering constraints, and bounded linear integer optimization uses natural-language resource and demand restrictions with both minimization and maximization objectives. Independent Python arithmetic and exhaustive enumeration establish every ground-truth answer. The same questions, sampling seeds and randomized method order are used at each budget. The main tiers are 16 calls / 1,024 generated tokens and 48 calls / 4,096 generated tokens. Both tiers use an 8,192-token context window, at most 48 iterations, and population three. The native thinking request may allocate all remaining tier tokens, while each other request has an upper limit of 512 generated tokens (judgments and schema requests can use smaller caps). All LLM calls and generated tokens, including validation and native thinking, count toward the tier limits.

Run the short, separate-seed smoke test first, then the full 1,080-run comparison. The smoke problems are excluded from the final comparison.

```bash
python3 benchmark_comprehensive.py --smoke --output benchmark_results/my_smoke
python3 benchmark_comprehensive.py --output benchmark_results/my_comprehensive
python3 analyze_comprehensive.py benchmark_results/my_comprehensive
```

If the run is interrupted, use `python3 benchmark_comprehensive.py --resume --output benchmark_results/my_comprehensive`. The runner verifies the matching protocol, preserves completed cohorts, and archives incomplete cohorts before repeating them. `--no-plot` skips cohort PNGs and `analyze_comprehensive.py --partial` analyzes completed cohorts without waiting for the full suite.

For a server interruption during a cohort, `python3 recover_comprehensive.py benchmark_results/my_comprehensive` also preserves individual committed runs in that cohort. It resumes missing runs with their original problem order and seeds. If Ollama's repeat-limit guard aborts a generation during recovery, the request counts as an invalid response and its entire requested output allowance is conservatively charged to the token budget. Actual input and output token counts for that failed request are unavailable; the cohort's `config.json` records the affected runs and budget charges. Transient server errors are retried separately.

The primary grade recognizes an explicit integer conclusion, including clear Markdown, boxed, and explicitly labeled equality formatting. The strict `FINAL: <signed integer>` parser is reported separately. Both rules are fixed before the experiment, and only the independent grader sees the expected answers. ScoutsD_3's Python-rendered mathematical objective includes the final integer when the benchmark requests it. Its deterministic point evaluations remain separately capped and counted. On optimization problems, the analyzer also independently checks recorded decisions against the original resource constraints and objective whenever variable names can be mapped to the generated problem.

The combined `comparison_summary.csv` reports accuracy, Wilson intervals, paired baseline improvement with a stratified paired-bootstrap interval, regression, LLM costs and formal point counts by budget, problem family and difficulty. `pairwise_comparison.csv` additionally reports paired differences and exact McNemar p-values between every pair of methods. The descriptive tests are unadjusted for multiple comparisons. `scout_run_diagnostics.csv` and `scout_diagnostics.csv` record dimension discovery, formal model acceptance/fallback, actual feasibility, judge-score discrimination, point evaluations, movements, ridge crossings and restarts. Combined run and checkpoint CSVs, source hashes and the exact protocol are also saved. The generated plots summarize accuracy by budget and problem family and accuracy versus tokens, time and generation.

## ScoutsD_2 coordinate search

ScoutsD_2 (`scouts_d_2`) is a separate algorithm with a dynamically discovered search space. The original `scouts_d` algorithm remains available. Run the paired comparison on the 1.7B checkpoint with the same ten problems and computational limits used in the earlier Scout experiment.

```bash
python3 benchmark.py --model qwen3:1.7b --algorithms direct scouts_d scouts_d_2 \
  --problems 10 --seed 43 --generations 48 --population 3 \
  --max-calls 48 --max-output-tokens 4096 --num-predict 256 \
  --headless --output benchmark_results/my_scouts_d_2_comparison
python3 analyze_scouts.py benchmark_results/my_scouts_d_2_comparison
```

The model's first call proposes independently adjustable, problem-specific reasoning dimensions, each with a meaningful name, a description of what its value controls, a type, domain, initial coordinate and importance weight (1–3). Python validates the proposed domains and discards individual malformed axes and generic type names presented as dimension names. If the schema has no usable dimensions, the algorithm records the failure and produces a direct answer. Discovery is included in the LLM call and token budgets.

| Dimension type | Coordinates and movements |
| --- | --- |
| Continuous | A numerical interval represented on a 16-interval grid |
| Discrete | Integer coordinates between the proposed bounds |
| Ordinal | Indices into an explicitly ordered list of levels |
| Categorical | Unordered alternatives, with an edge between each distinct pair |

Distance is the weighted mean of dimension-wise distances. Numerical and ordinal distances are the absolute coordinate difference divided by the domain width. Categorical distance is 0 for identical alternatives and 1 for distinct alternatives. The initial numerical/ordinal stride is 25% of the domain, rounded up to a feasible index step. On stagnation, one independently selected axis reduces its stride by half until reaching its minimum feasible step. Categorical axes have a fixed unit move.

The controller probes valid axial neighbors, prioritizing the last successful axis/direction, followed by up to two new diagonal combinations. The LLM generates a solution from the original question and the full target coordinates. Each scored position is cached for the rest of the run so repeated visits reuse the same observed objective value. The shared model-based judge evaluates each newly generated candidate, while the independent grader remains outside the search. Strict score improvements move the agent and update its global best.

At a fine-scale plateau, the agent remembers the coordinate in a valley list (weighted distance threshold 0.10). It examines up to three two-step ridge paths. A drop in score followed by recovery in a new valley qualifies as an escape candidate, with the smallest score loss selected. Numerical and ordinal rays continue in the same direction when possible. Categorical paths follow valid graph edges. If no crossing is available, the agent restarts at an unvisited position distant from remembered valleys, or stops when its sampled search space is exhausted.

The first prototype uses independent product domains. Semantic quality, genuine independence and model adherence to proposed settings remain empirical questions, and a schema-valid dimension can still be a poor reasoning choice. The trace stores the raw and validated dimension definitions, candidate and origin coordinates, normalized step sizes, movement distances, discarded-axis details, cache reuse, judge scores and search decisions for auditing. The same evaluator is used by both versions for a controlled algorithm comparison. ScoutsD_2 discovers its geometry before generating the initial answer, so its initial prompt differs from the direct baseline.

The analysis command additionally writes `scout_dimensions.csv` (one accepted axis per row) and `scout_spaces.csv` (one problem per row with discovery status, domain size, explored coverage, search events and final resource usage).

## ScoutsD_3 formal optimization

ScoutsD_3 (`scouts_d_3`) adds a separate formal reasoning stage. Qwen proposes a structured linear model consisting of nonnegative integer decision variables, linear constraints, and a linear objective to maximize or minimize. A second LLM request checks the proposed formulation against the original question. Python validates the schema and derives finite coordinate bounds from the resource constraints, using exact rational arithmetic to evaluate each coordinate's feasibility and objective value.

The search reuses the coordinate geometry from ScoutsD_2. It explores axial and diagonal positions, reduces individual strides at a plateau, remembers valleys, crosses feasible lower-fitness positions, and retains the global best feasible solution. It caches exact evaluations and permits at most 512 unique deterministic point evaluations per run. These inexpensive point evaluations are counted separately from LLM calls. The LLM supplies the formulation, checks it, and can provide a short explanation of the certified result. Python renders the returned assignment, objective and constraint checks directly. A malformed or mismatched explanation is recorded and discarded. A global optimality claim is made for the formulated model when all grid positions have been evaluated.

For the first prototype, the formal evaluator supports bounded linear optimization over nonnegative integers. It derives upper bounds from nonnegative resource inequalities and equivalent equality or sign-reversed inequalities. Coupled constraints are checked on each candidate. Problems outside this evaluator's scope use the existing ScoutsD_2 semantic search, with formulation attempts included in the LLM budget. Structural validation gives exact arithmetic for the discovered model, while fidelity of the model to the original natural-language question remains an experimental question.

Run the independently graded workshop example with Qwen3:1.7B.

```bash
python3 benchmark_workshop.py --model qwen3:1.7b --seed 42 --generations 20
```

This selects a new timestamped output folder. The `result.json` includes the original question, model identity, formulation and validation responses, independent exhaustive optimum, checkpoints, search trace and resource usage. `trace.csv` records the individual coordinates, feasibility, objective values, exact point-evaluation counts and search events. The independent enumeration is used only to grade the final result and identify when the true optimum was first visited.

For interactive use, run `python3 reasoning.py --algorithm scouts_d_3 --generations 20`. The standard arithmetic benchmark keeps the previous six algorithms as its default selection. ScoutsD_3 can also be explicitly selected there, while the workshop test exercises its formal evaluator directly.

## ScoutsD_3 logical deduction

Select `scouts_d_3_logic` to try the logic-capable extension. The model extracts named entities, a shared finite integer domain, distinctness, the queried variable and explicitly typed clues. Python converts those clues to mathematical constraints. For example, “Ada is immediately before Ben” becomes `Ada = Ben - 1`, and “Cora occupies position 3” becomes `Cora = 3`. A second model call audits the transcription against the question.

The constraint search explores assignments deterministically, pruning violated constraints and trying variables with more associated constraints first. It certifies the queried integer when every feasible assignment yields that value, even if other variables remain undetermined. Two different feasible target values establish ambiguity. Infeasibility and search exhaustion are reported separately. An unsuccessful formulation or search can trigger one more translation attempt. The original D3 handles unsupported problem types, and D2 provides semantic reasoning for recognized logic problems that remain unresolved, subject to the remaining LLM budget.

The prototype accepts up to eight variables, a shared domain of up to 24 consecutive integers and up to 32 constraints. The separate Python search cap is 50,000 partial assignments per attempt. Attempts, model validation, solver outcomes, witnesses and cumulative search node counts are recorded in `scout_trace.csv`. The exact proof applies to the translated model. Independent verification against the original question is still necessary because the LLM can mistranscribe or approve erroneous clues. The currently supported language covers ordering, exact gaps, positions, equality and inequality. General propositional formulas, disjunctions and arbitrary multi-attribute categorical puzzles require a richer model.

```bash
python3 reasoning.py --algorithm scouts_d_3_logic
python3 benchmark.py --generator challenge_logic --model qwen3:1.7b \
  --algorithms direct scouts_d_3 scouts_d_3_logic --seed 101 --problems 10 \
  --generations 48 --population 3 --max-calls 16 --max-output-tokens 1024 \
  --num-predict 512 --num-ctx 8192 --headless
```

The focused logic extension experiment in `benchmark_results/scouts_d_3_logic_comparison` uses the 20 ordering problems and two resource budgets from the earlier comprehensive experiment. Its historical comparison and independent constraint audit can be regenerated with:

```bash
python3 analyze_scouts_logic.py benchmark_results/scouts_d_3_logic_comparison \
  benchmark_results/comprehensive_1_7b
```

The analyzer checks identical questions, seeds, model digest and computational limits. It enumerates the original clues and the proposed model independently to check the full solution set and the reported witness. The CSVs contain paired accuracy, resource usage and formal-model fidelity. This is a development comparison on the existing benchmark. The three seed-999 trial questions used to refine the extraction prompt are outside the comparison.

## Automatic ScoutsD_3

`scouts_d_3_auto` combines the formal optimization and finite-domain deduction engines in a single entry point. A small structured LLM request classifies the original question into one of three methods:

| Selected method | Solver |
| --- | --- |
| Bounded nonnegative integer linear optimization | ScoutsD_3 formal coordinate search |
| Finite-domain integer deduction | ScoutsD_3_Logic constraint search |
| General reasoning | ScoutsD_2 semantic coordinate search |

The selected solver uses its existing formulation, validation, deterministic search and fallback behavior. The router and solver share one `RunContext`, including LLM token and call limits, seed, timings and trace. The router uses temperature 0 and a maximum of 48 generated tokens. An invalid routing response selects semantic search, while a budget supporting only one answer request uses the direct method. The independent grader and generated problem metadata are available only to the benchmark and analyzer. The earlier solver entry points remain available for reproducing experiments and measuring the routing overhead.

For interactive use:

```bash
python3 reasoning.py --algorithm scouts_d_3_auto --model qwen3:1.7b --generations 20
```

The `challenge_mixed` generator interleaves independently graded arithmetic, ordering and bounded integer optimization problems in a reproducibly shuffled order. Run a paired mixed benchmark and audit the selected methods with:

```bash
python3 benchmark.py --generator challenge_mixed --model qwen3:1.7b \
  --algorithms direct scouts_d_3_auto --seed 303 --problems 12 \
  --generations 48 --population 3 --max-calls 16 --max-output-tokens 1024 \
  --num-predict 512 --num-ctx 8192 --headless --output benchmark_results/my_auto_mixed
python3 analyze_scouts_auto.py benchmark_results/my_auto_mixed
```

The additional `routing_audit.csv` records the selected method, actual solver result, routing tokens and independent formal-result verification for each problem. `family_summary.csv` reports accuracy and resource measurements by problem family.

## Algorithms

- **Direct answer** makes one LLM call with the arithmetic question and final-answer format. This is the baseline.
- **Sequential refinement** starts with the same direct-answer prompt, then asks the model to review and improve its previous answer once per subsequent generation.
- **Evolutionary reasoning** generates a population of candidate answers, asks the model to score each, keeps the highest-scored candidate, refines it and adds a new candidate. It re-evaluates the entire population in each generation. Ties keep the earlier candidate, as in the original algorithm. The default population for benchmarking is three.
- **Scouts Local** begins with the direct answer, evaluates it, and probes directions around the current solution. The most recently successful direction has first priority, followed by its opposite, orthogonal directions, and diagonal directions. It moves only to a higher-scored candidate. When every direction fails, it narrows the modification scope. It stops upon stagnation at the finest scope.
- **ScoutsD** adds valley memory and ridge crossing to the local algorithm. When fine-scale search stalls, it recognizes previously visited conclusions, scouts alternate routes and permits a move through a lower-scored candidate when a subsequent move recovers score in a new valley. It selects the route with the smallest score loss and restarts from a fresh answer if no route is found. Both variants retain the highest-scoring candidate encountered anywhere in the search as their reported answer.
- **ScoutsD_2** discovers a mixed-variable coordinate space for each question and adapts directional search, step size, distance-based valley memory, ridge crossing and restarts to those axes.
- **ScoutsD_3** discovers a formal constrained optimization model when supported, derives its variable bounds and evaluates the resulting coordinates numerically. It uses ScoutsD_2 for other reasoning tasks.
- **Automatic ScoutsD_3** classifies the question, dispatches optimization, logical deduction or semantic search, and accounts for all routing and solving calls in the same budget.

Generation 1 is the initial direct answer, initial sequential answer, first evaluated evolutionary population or initial scored Scout solution. Each later generation is another refinement, evolutionary round or directional Scout iteration (including a valley escape when applicable). Direct has one checkpoint.

The evaluator used by evolutionary reasoning and all Scout variants requests a short independent check and an integer score between 0 and 100 using Ollama's JSON schema output. Scoring calls use temperature 0 and at most 128 generated tokens. An invalid or incomplete judgment receives score 0 and is flagged in Scout traces. This is an experimental scoring change relative to the original unstructured 32-token evaluator. The independent Python grader only scores the candidates after reasoning has completed. Solutions and refinements all use the same configured sampling temperature (default 0.7). Ollama's thinking mode is disabled as in the original implementation.

### ScoutsD directions and discrete search

The eight directions are semantic operations on a candidate solution. They continue the approach, decompose the problem, independently derive the answer, work backward, reverse an assumption, change representation, challenge an inference and explore a different strategy. The initial coarse and subsequent focused prompts are the discrete analogue of the original optimizer's adaptive step size. The direction groups retain ScoutsD's forward, opposite, orthogonal and diagonal search priority.

The full variant examines up to three prioritized escape directions with two scored candidate samples per direction. A drop in score followed by a rise identifies a ridge crossing candidate. The normalized final conclusion (or the full response when no final line exists) is the valley fingerprint. If possible, the agent moves through the lowest detected score-loss barrier to a conclusion absent from its valley memory. Since candidate solutions on that route have already been generated and evaluated during scanning, the two crossing moves reuse those candidates. Every evaluation, including off-route ridge probes, can update the global best. This is a finite text-space adaptation of the original C optimizer.

## Experimental protocol

- Arithmetic expressions use integer addition, subtraction and multiplication with explicit grouping and standard precedence. The Python generator calculates the correct integer at generation time, independently of the LLM.
- All algorithms receive identical questions. Correct answers stay in the independent grader. Evolutionary and Scout selection use the model's evaluation exclusively.
- The generator, problem execution order and per-problem LLM seeds are reproducible from `--seed`. Each algorithm starts with the same seed sequence for a given problem, using a distinct seed per call. Algorithms are executed serially in seeded, shuffled order within each problem.
- By default, the benchmark unloads and preloads the model immediately before each measured run to clear cross-run prompt caching. Caching within an algorithm is permitted and measured. Model loading is excluded from timed results. Use the Ollama server without competing requests for reliable timing. The `--reuse-model` option avoids repeated model unloading if needed, but allows cross-run cache effects that can affect both timing and sampled answers.
- Each algorithm has the same upper limits per problem. `--max-calls` counts all LLM requests used in reasoning, including evaluations. `--max-output-tokens` limits total generated tokens, and `--num-predict` caps each request. When a token limit is near, the request cap is reduced to the remaining budget. Algorithms terminate when their generation or compute budget is reached. A partially evaluated evolutionary generation selects the best scored candidate found so far, or falls back to the incumbent/first available candidate when no scores exist.
- Different algorithms can use different amounts of the common budget. The default sequential run uses three calls, and the complete three-generation evolutionary run uses 16. To let both refinement algorithms use up to 16 calls, try `--generations 16 --max-calls 16`. Compare measured costs using the token and time plots and CSVs.
- The grader recognizes a final line `FINAL: <signed integer>` (case-insensitive label), or a response consisting only of an integer. Ambiguous or unparseable answers are counted as incorrect and their frequency is reported in the summary.

A seeded experiment records reproducible inputs and sampling settings. Actual completions and timing can still vary across model builds, servers, hardware, concurrent workloads and inference implementations. Record the model digest and Ollama version alongside the results and repeat experiments across multiple seeds for broader conclusions.

## Results and metrics

Every completed algorithm run is saved to CSV before the next run. The output directory contains the following files.

| File | Contents |
| --- | --- |
| `problems.csv` | Problem ID, text, independently calculated answer, LLM seed and execution order |
| `checkpoints.csv` | Individual problem, algorithm and generation results, expected and parsed answers, selected response, completion/final flags and cumulative resource usage |
| `summary.csv` | Per-generation and final statistics, paired baseline comparisons, accuracy and mean/total costs |
| `scout_trace.csv` | Scout evaluations and decisions, scope and direction, model score and independent check, valley/restart events and independently graded candidate answers |
| `config.json` | Effective configuration, model digest and quantization, Ollama and Python versions, loaded memory, timestamps and source file hashes |
| `accuracy.png` | The three accuracy plots (unless `--no-plot` is supplied) |

Accuracy is the exact-correct count divided by the number of problems. CSV accuracy and regression rate are fractions, while improvement is in percentage points.

- **Improvement over baseline (pp)** equals 100 × (algorithm accuracy − direct accuracy), on paired problems.
- **Regression rate** is the number of problems solved correctly by the baseline and answered incorrectly by the algorithm, divided by the number solved by the baseline. This is undefined if the baseline never succeeds, and is saved as a blank cell in that case.
- **Token counts** are cumulative Ollama `prompt_eval_count` and `eval_count` across all reasoning requests, including evaluation calls. Cached prompt tokens are reported separately as returned by the server, when available. The prompt total uses `prompt_eval_count` itself, with cached tokens available as a separate field.
- **Wall-clock seconds** are measured from the start of the independent reasoning run, including LLM/network latency and local reasoning bookkeeping. Server metadata queries, preloading, grading, CSV writes and plotting are outside this metric.
- For **accuracy per generation**, once the full benchmark is complete, every generation summary uses the same problem cohort. When a run terminates due to the budget, its last observed answer and costs carry forward for subsequent generation summaries. `completed_generation` counts how many runs actually completed that generation. The checkpoint CSV also records incomplete generations explicitly.

The live figure is provisional while the benchmark is running. Legend labels show completed problem counts and final paired statistics use all common problems. The console prints one compact line per run and the final totals. Selected intermediate answers are stored in the checkpoint CSV for independent verification.

## Interactive question answering

The terminal accepts multiline problems. Paste the entire question, including paragraph breaks, and submit `/done` on a line by itself. You can also press Ctrl+D on an empty line to submit. Piped input and shell here-documents submit automatically at end of input.

The existing terminal workflow remains available with its original default evolutionary algorithm, population of four and five generations.

```bash
python3 reasoning.py
```

Choose a different algorithm or enable detailed output as desired.

```bash
python3 reasoning.py --algorithm sequential --generations 5
python3 reasoning.py --algorithm scouts_d --generations 5
python3 reasoning.py --algorithm scouts_d_2 --generations 5
python3 reasoning.py --algorithm scouts_d_3 --generations 20
python3 reasoning.py --verbose
```

## Extending and testing

`reasoning.py` defines `OllamaClient`, the instrumented `RunContext`, the budget/checkpoint types and the interchangeable algorithm registry `ALGORITHMS`. A new algorithm accepts a context and problem, makes requests via `context.ask`, and returns ordered checkpoints numbered from one using `context.checkpoint`. It must stop when the context's budget is exhausted. Algorithms receive only the question and reasoning context.

`benchmark.py` contains the problem generator registry `GENERATORS`, grading, experiment orchestration, metrics, CSV persistence and Matplotlib plotting. To add an integer-answer problem family, implement `generate(count, seed)`, `parse_answer(answer)` and an `answer_format` instruction, then register it with a unique name. The benchmark selects the generator using `--generator`.

Run the automated tests without requiring Ollama or Matplotlib.

```bash
python3 -m unittest -v
```

The tests cover deterministic generation and independent ground-truth verification, answer parsing, direct/refinement prompt parity, evolutionary selection, directional Scout priority, scope reduction, ridge crossing and global-best preservation, repeated-valley restart, resource caps, paired regression metrics, carry-forward generation summaries and end-to-end CSV output using a simulated LLM.
