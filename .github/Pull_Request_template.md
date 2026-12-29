## Description

<!--
Add a comprehensive description and describe the impact of proposed changes

List associated issue number(s) and documentation or benchmark PR(s), if any.
-->

## AI assistance

<!--
Which parts of the change were AI-generated and which of those you have not reviewed in detail, or "None".
For example: "The tests are AI-generated and I only checked that they pass; I wrote the kernel changes."
-->

---

<!--
Start the PR as a draft and mark it ready for review once every box is ticked and CI passes or its failures are justified.
Each item is worded so it can be ticked truthfully on any PR, so don't delete items.
-->

**Checklist**

- [ ] I have reviewed the changes myself, can explain why it is needed, and can answer reviewer questions about it.
- [ ] The description is concise and clearly communicates the impact of the changes.
- [ ] Code is commented as necessary and long blocks have been rewritten to be concise.
- [ ] This PR contains one logical change and unrelated fixes and large work have been split into separate PRs as needed.
- [ ] Tests, benchmarks and docs are extended where the change needs it, and no existing test was weakened or removed to make CI pass.
- [ ] All CI jobs are green or I have provided justification why they aren't.
- [ ] If a performance change is expected, I have measured the affected algorithms using [scikit-learn_bench](https://github.com/IntelPython/scikit-learn_bench) (or a relevant alternative) and provided at least a summary table with measured data.
