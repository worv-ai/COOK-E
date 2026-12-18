"""Golden H-R person prompts for tests/test_partner_noun.py (person_seat job).

Run inside a clone of the repo at any commit (PYTHONPATH = the clone and scripts/run):
    python gen_golden.py OUT_DIR
Writes OUT_DIR/golden/<case>.{static_prompt.txt,user_text.txt,schema.json}. Uses only what exists at the base commit (no
partner_noun argument), so the same script gives the base text and, at a later commit, the text to compare.
The Sandwich, Canape and Fruit cases mirror the runners' assembly (hybrid_run.py:482-533, canape/collab_partner.py:
446-467, fruit_skewer/episode.py:684-695) with a fixed catalogue and card; Cleanup calls its real selector with stubs.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest import mock

ROOT = Path(os.environ.get("HRC_ROOT") or os.getcwd())
NOUN = os.environ.get("SEAT_PARTNER_NOUN")
LABEL = os.environ.get("SEAT_ACTOR_LABEL", "person")
KW = dict(partner_noun=NOUN, actor_label=LABEL) if NOUN else {}
NKW = dict(partner_noun=NOUN) if NOUN else {}


def fruit_env() -> dict:
    """The Fruit H-R runs' switches: every FRUIT_* entry of configs/tasks/fruit-skewer/collab_profile.yaml (the
    prompt modules read them at import)."""
    import yaml

    found = {}

    def visit(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(key, str) and key.startswith("FRUIT_") and not isinstance(value, (dict, list)):
                    found[key] = str(value)
                else:
                    visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(yaml.safe_load((ROOT / "configs/tasks/fruit-skewer/collab_profile.yaml").read_text()))
    return found


for _k in [k for k in os.environ if k.startswith("FRUIT_")]:
    del os.environ[_k]
os.environ.update(fruit_env())

CATALOGUE = {"ToastBread_white": "put a white slice in the toaster", "PlaceCheese_cheddar": "cheddar onto the bread",
             "CloseSandwich_white": "the top slice"}
CARD = "Shared recipe (the robot received exactly the same recipe):\nwhite toast, cheddar.\nYou can talk with the robot."
SILENT = ("\nCommunication is disabled. Both partners know the full recipe. Choose physical actions from "
          "available_tasks and set partner_message to null. Coordinate using visible partner activity.")
CANAPE_SILENT = ("\nCommunication is disabled. Both partners know the full recipe. Choose physical actions "
                 "from the current execution state: available_tasks is for new start_task commands; "
                 "continue/wait/stop control your existing motion and put_down uses offered destinations. "
                 "Set partner_message to null. Coordinate using visible partner activity.")
FRUIT_SILENT = ("Communication is disabled. Both partners know the full recipe. Choose physical actions from "
                "available_tasks and set partner_message to null. Coordinate using visible partner activity.")

OBSERVATION = dict(
    sim_time_s=12.5, running_skill="PlaceCheese_cheddar", human_paused=True,
    safety_hold="shared space: the robot's left arm is within 15 mm of your right hand",
    partner_messages=[dict(t=11.0, text="I will take the top slice, the robot said so.")],
    recent_dialogue=[dict(id=0, t=3.0, who="person", text="I am toasting the white bread."),
                     dict(id=1, t=11.0, who="robot", text="I will take the top slice, the robot said so.")],
    last_delivered_own_message="I am toasting the white bread.",
    obstruction=dict(blocked=True, since_s=10.0, wait_s=2.5,
                     last_own_utterance=dict(text="Please move your arm.", said_s=10.5),
                     partner_replies=[dict(t=11.0, text="Moving now.")]),
    current_execution=dict(task="PlaceCheese_cheddar", motion_phase="reach", holding="cheddar_0"),
    own_state=dict(hands=dict(left=dict(holding=None), right=dict(holding="cheddar_0"))),
    put_down_available=dict(destinations=[dict(on="robot_board", role="the robot's board")]),
    robot_observed=dict(visible_activity="the robot's grippers are empty",
                        hands=dict(left=dict(position_xyz=[0.5, 0.1, 0.9], velocity_xyz=[0.0, 0.0, 0.0]))),
    human_control=dict(controller="hold"), dependency_wait=None,
    human_engine=dict(available_tasks=["ToastBread_white"], finalization=dict(success=False),
                      you_hold=["cheddar_0"], order=None,
                      last_executor_result=dict(task="ToastBread_white", ok=True, result="done", t_end=9.0)),
)
TURN = dict(observation=dict(sim_time_s=8.0),
            response=dict(command=dict(type="start_task", task_id="PlaceCheese_cheddar"), partner_message=None,
                          partner_work=[dict(task="top slice", status="planned", evidence="the robot said so",
                                             reserved_tasks=["CloseSandwich_white"])]))


def texts(q, name, out, hp):
    for talk in (True, False):
        q.dialogue_enabled = talk
        for turns, tag in (([], "first"), ([TURN], "later")):
            q.turns = list(turns)
            (out / f"{name}.{'talk' if talk else 'silent'}.{tag}.user_text.txt").write_text(q.user_text(OBSERVATION))
    q.turns = []


def main(out: Path):
    out = out / "golden"
    out.mkdir(parents=True, exist_ok=True)
    from cooke.evaluation.human_rules import with_no_assign
    from cooke.runtime.run_spec import prompt_profile
    from cooke.human import human_policy as hp

    root = Path(hp.__file__).resolve().parents[2]
    client = hp.RehearsalClient(True)
    tmp = Path(tempfile.mkdtemp())
    (out / "schema.json").write_text(json.dumps(hp.schema("candidates", hp.skill_names(list(CATALOGUE)), **NKW), indent=2))
    (out / "template.json").write_text(json.dumps(hp.template("candidates", **NKW), indent=2))
    for timing in ("freeze", "charged"):
        for talk in (True, False):
            q = hp.QwenHuman(tmp / f"sw-{timing}-{talk}", "candidates", CATALOGUE, CARD, None, "qwen", client=client,
                             views="grid", seed=0, workspace=None, robot_timing=timing, task_family="sandwich", **KW)
            q.prompt = hp.system_prompt("candidates", CATALOGUE, CARD, "grid", None, public_task=True,
                                        task_family="sandwich", robot_timing=timing)
            prompt = with_no_assign(q.prompt, talk, {}) + ("" if talk else SILENT)
            if NOUN:
                prompt = hp.partner_wording(prompt, NOUN, LABEL)
            (out / f"sandwich.{timing}.{'talk' if talk else 'silent'}.static_prompt.txt").write_text(prompt)
    (out / "sandwich.private.static_prompt.txt").write_text(q.__class__(
        tmp / "sw-private", "candidates", CATALOGUE, hp.card(dict(), "White bread, toasted."), None, "qwen",
        client=client, views="head", workspace="A table with a toaster.", task_family="sandwich", **KW).prompt)
    (out / "sandwich.response.schema.json").write_text((tmp / "sw-freeze-True" / "response.schema.json").read_text())
    texts(q, "shared", out, hp)
    for talk in (True, False):
        from scripts.run.canape.collab_person import SPEECH_OBJECT_EXAMPLES

        prompt = hp.system_prompt("candidates", CATALOGUE, CARD, "grid", None, public_task=True, task_family="canape",
                                  robot_timing="freeze", interface=dict(speech_object_examples=SPEECH_OBJECT_EXAMPLES))
        prompt, _, sources = prompt_profile(root / "configs/tasks/canape/prompts/human.yaml", prompt)
        prompt = with_no_assign(prompt, talk, sources) + ("" if talk else CANAPE_SILENT)
        if NOUN:
            prompt = hp.partner_wording(prompt, NOUN, LABEL)
        (out / f"canape.{'talk' if talk else 'silent'}.static_prompt.txt").write_text(prompt)
    from cooke.tasks.cleanup import person as ch
    from cooke.tasks.cleanup.collab import PERSON_TAKE

    spec = dict(instructions=dict(person=["Bottles go in the bins."]), robot_note="A robot works on the other side.")
    for talk in (True, False):
        with mock.patch.multiple(ch, instructions=lambda spec, who, **_: spec["instructions"][who],
                                 person_pass=lambda spec: "",
                                 person_take=lambda spec: PERSON_TAKE.format(where="over the table")):
            sel = ch.SharedHumanSelector(tmp / f"cl-{talk}", spec, talk, catalogue=dict(Sweep_a="sweep", Wipe_b="wipe"),
                                         context=lambda: {}, views=lambda: [], client=ch.RehearsalClient(talk),
                                         robot_timing="charged", **KW)
        (out / f"cleanup.{'talk' if talk else 'silent'}.static_prompt.txt").write_text(sel.system)
        if talk:
            (out / "cleanup.schema.json").write_text(json.dumps(sel.schema, indent=2))
            texts(sel.q, "cleanup", out, hp)
    from cooke.tasks.fruit_skewer import live_person as fh

    stored = os.environ.get("STORED_FRUIT")
    report = []
    for handoffs in (True, False):
        for family in (True, False):
            for shared in (True, False):
                for types in (False, True):
                    for timing in ("freeze", "charged"):
                        tag = (f"fruit.{'handoffs' if handoffs else 'nohandoffs'}.{'family' if family else 'single'}."
                               f"{'shared' if shared else 'private'}.{'types' if types else 'order'}.{timing}")
                        try:
                            base = fh.fruit_system_prompt(handoffs, family, shared, timing, types=types)
                            talk, silent = with_no_assign(base, True), base + "\n" + FRUIT_SILENT
                            if NOUN:
                                talk, silent = (hp.partner_wording(x, NOUN, LABEL) for x in (talk, silent))
                        except ValueError as exc:
                            report.append(f"{tag}: refused: {str(exc)[:80]}")
                            continue
                        (out / f"{tag}.talk.static_prompt.txt").write_text(talk)
                        (out / f"{tag}.silent.static_prompt.txt").write_text(silent)
                        if stored:
                            text = Path(stored).read_text()
                            report.append(f"{tag}: stored == talk {text == talk}, == silent {text == silent}")
    (out.parent / "fruit_report.txt").write_text("\n".join(report) + "\n")
    fq = fh.FruitQwenHuman(tmp / "fruit", "candidates", {"PickSkewer_1": ""}, "", None, "qwen", client=client, **KW)
    fq.types = False
    texts(fq, "fruit", out, hp)
    print(len(list(out.iterdir())), "golden files in", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
