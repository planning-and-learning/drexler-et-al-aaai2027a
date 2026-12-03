These hard rules apply to every step. They are non-negotiable.

- **Do not capture multi-step subgoals via policy rules.**
  We learn general policies that define immediate successors as subgoals.
- **Do not subclass or narrow** the domain, generator, task family, tool options, or language. Do not hide generator parameters or redefine a benchmark subclass.
- **Bounded-step features are banned.** Do not encode plan depth or reachability with separate 0-step, 1-step, 2-step, ... features, rules, phases, or names. Use a general distance, transitive-closure, count, or structural feature instead of unrolling a fixed number of steps.
- **Top goal: Generality** — learn a policy that proves on the scaled training frontier and executes beyond it rather than merely fitting current tasks; **Soft goal 1: Total syntactic feature complexity** — among equally general correct policies, minimize the sum of the DL constructor-node counts of all declared feature expressions.

You will emit only text. The orchestrator runs all tools, numbers and saves all files, and controls the loop. Follow the Output Contract exactly.
