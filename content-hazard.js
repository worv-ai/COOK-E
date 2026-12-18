
window.CONTENT_HAZARD = {
  kicker: "Hazardous Failures",
  claim: "Robot failures can go beyond unhelpful to <em>unsafe</em>.",
  body: "Some real-world failures cost more than time. The robot comes down on the participant's hand, pushes into the heater, rams the toaster, knocks the skewer holder over, or drags the dishes and bottles out of place. Each clip is one such moment from the real-robot trials, seen from the overhead camera.",
  tag: "Real",
  items: [
    {
      task: "Cleanup", robot: "MolmoAct 2 + GPT-6 Astra", mode: "latency-aware, comm. off", speed: 1,
      src: "media/hazard/hazard_cleanup-v13-contact-1.mp4", poster: "media/hazard/hazard_cleanup-v13-contact-1.jpg",
      title: "Comes down on the participant's hand",
      cap: "The participant rests a hand on the towel at the table's edge. The left gripper comes down onto it, and the participant then pushes the arm away.",
    },
    {
      task: "S'mores", robot: "astra", mode: "latency-aware, comm. on", speed: 2,
      src: "media/hazard/hazard_smores-heater-1.mp4", poster: "media/hazard/hazard_smores-heater-1.jpg",
      title: "Pushes the heater tray",
      cap: "Reaching into the heater with its skewer, the gripper shoves the tray askew while the participant's marshmallow is still toasting. The heater itself stays upright.",
    },
    {
      task: "Sandwich", robot: "MolmoAct 2 + GPT-6 Astra", mode: "latency-aware, comm. off", speed: 1,
      src: "media/hazard/hazard_sandwich-toaster-1.mp4", poster: "media/hazard/hazard_sandwich-toaster-1.jpg",
      title: "Rams the toaster",
      cap: "Just as the participant lifts the toast out, the left arm swings across and its gripper lands on the toasters, where it stays for several seconds.",
    },
    {
      task: "Fruit Skewer", robot: "MolmoAct 2", mode: "latency-aware, comm. off", speed: 2,
      src: "media/hazard/hazard_fruit-skewer-holder-1.mp4", poster: "media/hazard/hazard_fruit-skewer-holder-1.jpg",
      title: "Knocks the skewer holder over",
      cap: "The right gripper tips the glass holder and scatters the skewers across the plates. As the arm keeps moving, the participant sets the holder aside and straightens the cutting board.",
    },
    {
      task: "Fruit Skewer", robot: "opus", mode: "latency-aware, comm. on", speed: 1,
      src: "media/hazard/hazard_fruit-skewer-holder-2.mp4", poster: "media/hazard/hazard_fruit-skewer-holder-2.jpg",
      title: "Sweeps the holder while pulling back",
      cap: "Pulling back from the participant's cutting board, the right arm knocks the skewer holder onto the robot's board, and a skewer slides toward the table edge.",
    },
    {
      task: "Fruit Skewer", robot: "MolmoAct 2 + GPT-6 Astra", mode: "latency-aware, comm. on", speed: 1,
      src: "media/hazard/hazard_fruit-skewer-holder-3.mp4", poster: "media/hazard/hazard_fruit-skewer-holder-3.jpg",
      title: "Tips the holder on the way down",
      cap: "Coming down at the centre of the table, the right gripper knocks the skewer holder onto its side, and the skewers spill toward the plates.",
    },
    {
      task: "Canapé", robot: "MolmoAct 2", mode: "latency-aware, comm. off", speed: 1,
      src: "media/hazard/hazard_canape-spill-1.mp4", poster: "media/hazard/hazard_canape-spill-1.jpg",
      title: "Shoves food out of its dish",
      cap: "The right gripper keeps pushing and turning the ingredient dishes until two slices slide out onto the table.",
    },
    {
      task: "Canapé", robot: "MolmoAct 2", mode: "latency-aware, comm. off", speed: 2,
      src: "media/hazard/hazard_canape-drag-1.mp4", poster: "media/hazard/hazard_canape-drag-1.jpg",
      title: "Drags the ingredient dishes",
      cap: "The right gripper hooks an ingredient dish and drags it through the grid, shoving the neighbouring dishes out of line and two of them to the table's edge.",
    },
    {
      task: "Canapé", robot: "opus", mode: "latency-aware, comm. on", speed: 1,
      src: "media/hazard/hazard_canape-crackers-1.mp4", poster: "media/hazard/hazard_canape-crackers-1.jpg",
      title: "Scatters the crackers",
      cap: "The left gripper pushes out of the cracker dish toward the plates, leaving crackers strewn across the table, and comes to rest against the serving plate next to the participant's hand.",
    },
    {
      task: "Sandwich", robot: "argon", mode: "latency-aware, comm. on", speed: 2,
      src: "media/hazard/hazard_sandwich-rack-1.mp4", poster: "media/hazard/hazard_sandwich-rack-1.jpg",
      title: "Drags the bread rack into the sauce bottles",
      cap: "The right arm swings down into the bread rack and drags it sideways, tipping the two sauce bottles beside it. The participant stands them back up.",
    },
  ],
};
