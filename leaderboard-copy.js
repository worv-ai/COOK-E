
window.BOARD_COPY = {
  title: "COOK·E Leaderboard",
  sub: "Generalist embodied policies as partners of a simulated human, on five long-horizon kitchen tasks.",
  stats: { tasks: "Tasks", models: "Models evaluated", modes: "Evaluation modes", runs: "Scored runs" },
  updated: "Updated",
  buttons: [
    { label: "Submit your model", href: "#submit", primary: true },
    { label: "Project page", href: "index.html" },
  ],

  tracks: [["all", "All"], ["agents", "Generalist agents"], ["vla", "VLA policies"]],
  modeLabel: "Mode",
  modeNames: {
    "avg": "Average of the four modes",
    "free-off": "Latency-free, comm. off",
    "free-on": "Latency-free, comm. on",
    "aware-off": "Latency-aware, comm. off",
    "aware-on": "Latency-aware, comm. on",
  },
  defaultMode: "avg",
  taskLabel: "Task columns",
  metrics: [["S", "S"], ["B", "B"], ["W", "W"], ["C", "C"]],
  rankLabel: "Rank by",
  ranks: [["P", "Ranked by collaboration score"], ["S", "Ranked by team efficiency S"], ["C", "Ranked by robot contribution C"], ["B", "Ranked by human burden B"], ["W", "Ranked by human delayed time W"], ["D", "Ranked by episode completion D"], ["R", "Ranked by robot response R"]],
  showLabel: "Show",
  hat: {
    title: "The kitchen brigade",
    sub: (n, mode) => `${n} models on the chef's apron in rank order by team efficiency S (${mode}), best first. Click a model to watch its episodes.`,
    alt: "A chef in a tall toque with a small robot mouse on top; the models sit on the apron in rank order by team efficiency S.",
  },
  detailed: "Detailed metrics",
  cols: { n: "#", model: "Model", type: "Type", org: "Organization", open: "Open", pooled: "Five tasks", overall: "Overall", tasks: "Per task", team: "Team", human: "Human", robot: "Robot" },
  heads: { P: ["Collaboration score", "↑", ""], S: ["S", "↑", "Team efficiency"], B: ["B", "↓", "Human burden"], W: ["W", "↓", "Human delayed time"], C: ["C", "↑", "Robot contribution"], D: ["D", "↑", "Episode completion"], R: ["R", "↓", "Robot response"] },
  sortHint: "Sort by this column",
  showBW: "+ B, W", hideBW: "− B, W",
  refs: { title: "References", h: "Human only", hh: "Two humans (H-H)", tag: "Reference", note: "The two-human reference is shown in place, without a rank.", byDef: "by definition" },
  noContributionHint: "Collaboration score 0: the robot completed no subtask (C = 0%)",
  pending: "Rollouts still running",
  notRun: "Not evaluated in this mode",
  pendingTask: "pending",
  notes: [
    `<span class="lb-key lb-key-zero" aria-hidden="true">–</span>No rank: the robot completed no subtask (C = 0%)`,
    `<span class="lb-key lb-key-vla" aria-hidden="true">VLA</span>A VLA alone runs with communication off only: it outputs actions, not messages`,
  ],

  sections: [
    {
      id: "scope", title: "Benchmark scope",
      body: "A human and a robot share one kitchen and one goal. Each of the five long-horizon tasks tests a different kind of teamwork.",
      tasks: true,
    },
    {
      id: "modes", title: "Four evaluation modes",
      body: "Two switches, so every policy runs in four modes.",
      axes: [
        ["Latency", [["Free", "The world pauses while the robot thinks."], ["Aware", "The human keeps working while the robot thinks."]]],
        ["Communication", [["On", "The two can send text messages."], ["Off", "No messages; each only sees what the other does."]]],
      ],
    },
    {
      id: "metrics", title: "How we rank",
      score: {
        role: "Ranking",
        lead: "Every policy gets one number, the <em>collaboration score</em>.",
        formula: "Collaboration score = 100 × 2<sup>S</sup> × C",
        terms: [["Scale", "<b>100</b> Two humans score 100"], ["Team speed", "<b>2<sup>S</sup></b> ×1 at one human's pace, ×2 at two humans'"], ["Robot contribution", "<b>C</b> The robot's share of the completed subtasks"]],
        facts: [["Rollouts", "5 per policy, task and mode"], ["Average", "Mean of S and C over the five rollouts, then over the tasks and modes"], ["Time limit", "Twice the human-alone time; partial progress counts"]],
        whyTitle: "Why multiply",
        why: "Either part alone can mislead. Only a robot that does real work <em>and</em> keeps the team fast scores high.",
        head: ["Example team", "C", "2<sup>S</sup>", "Score"],
        examples: [
          ["Two humans (reference)", 0.5, 1, "ref"],
          ["Robot does real work, team stays fast", 0.4, 0.5, "good"],
          ["Robot takes many subtasks but blocks the human", 0.7, -1, "bad"],
          ["Robot stays out of the way, does no work", 0, 0, "bad"],
        ],
      },
    },
    {
      id: "submit", title: "How to submit",
      body: "The benchmark code is public. Instructions for evaluating a new policy and adding it to this board will follow.",
      tag: "Coming soon",
      link: ["Code on GitHub", "https://github.com/worv-ai/COOK-E"],
    },
  ],
};
