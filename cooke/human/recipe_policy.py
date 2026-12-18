"""Goal-directed solo baseline. Select from current state, never substitute a wrong ingredient."""

from cooke.tasks.state_rules import filling_targets


def choose(profile, sandwich, toaster, available, running=None, success=False):
    """Return command, explanation, and an unrecoverable/unsupported condition if any.

    Current v10 baseline uses the person's /a toaster half and a 10 s light cycle.
    Blocking is a diagnostic outcome, never a successful completion claim.
    """

    def command(kind, task=None):
        return dict(type=kind, task_id=task, duration_s=3.0 if kind == "wait" else None)

    def blocked(reason):
        return command("wait"), reason, reason

    def start(task, reason):
        why = available.get(task, "skill not implemented")
        if why:
            return blocked(f"{task} required, but unavailable: {why}")
        return command("start_task", task), reason, None

    if running:
        return command("continue"), f"complete current skill: {running}", None
    if success:
        return command("stop"), "physical evaluator confirms complete order and serving", None
    bread, toast = profile.get("bread", "white"), profile.get("toast", "none")
    if toast not in ("none", "light"):
        return blocked("this recipe runner has only the v10 10-second light toast cycle")
    sw = sandwich
    if sw.get("closed"):
        return blocked("sandwich closed without full success; no reopen skill exists")
    if sw.get("bottom"):
        if (sw.get("bread_colours") or [None])[0] != bread:
            return blocked("wrong bottom bread; no replacement skill exists")
        if (sw.get("toast") or ["none"])[0] != toast:
            return blocked("bottom bread has wrong toast level; no re-toast-on-plate skill exists")
    inside = sw.get("inside") or {}
    fillings = filling_targets(profile)
    expected = {k: (None if v is None else int(v)) for k, v in fillings.items() if v is None or v}
    cheese = profile.get("cheese", "none")
    if cheese != "none":
        expected[cheese] = 1
    if any(k not in expected or (expected[k] is not None and int(v) > expected[k]) for k, v in inside.items() if v):
        return blocked("unwanted or excess ingredient; no removal skill exists")
    sauces = profile.get("sauces") or []
    if set(sw.get("sauces") or []) - set(sauces):
        return blocked("unwanted sauce already applied; cannot undo")
    half = next((v for k, v in (toaster or {}).items() if k.endswith("/a")), {})
    slices = half.get("slices") or []
    if not sw.get("bottom"):
        if toast == "none":
            return start(f"PlaceBottomBread_{bread}", "place required untoasted bottom bread")
        if available.get(f"PlaceBottomBread_{bread}") == "":
            return start(f"PlaceBottomBread_{bread}", "place the matching prepared slice already outside the toaster")
        if half.get("toasting"):
            return command("wait"), "wait for the running toaster cycle", None
        if half.get("popped") and len(slices) >= 2:
            return start("TakeToastOut", "both slices toasted; place only the bottom slice now")
        if len(slices) < 2:
            return start(f"ToastBread_{bread}", f"load both required slices before assembly ({len(slices)}/2 loaded)")
        return start("PressToasterLever", "both slices loaded; start the light toast cycle")
    for sauce in sauces:
        if sauce not in (sw.get("sauces") or []):
            return start(f"SqueezeSauce_{sauce}", "apply required sauce before thick fillings")
    if cheese != "none" and not inside.get(cheese):
        return start(f"PlaceCheese_{cheese}", "add exactly the requested cheese")
    for filling, target in fillings.items():
        count = 1 if target is None else target
        if int(inside.get(filling, 0)) < int(count):
            task = f"PlaceFilling_{filling}"
            if filling == "tomato" and available.get(task):
                task = "CutTomato" if available.get("CutTomato") == "" else "PlaceTomatoOnBoard"
            return start(task, f"complete requested {filling}: {inside.get(filling, 0)}/{count}")
    if toast == "none":
        return start(f"CloseSandwich_{bread}", "all ingredients verified; close with required bread")
    if available.get(f"CloseSandwich_{bread}") == "":
        return start(f"CloseSandwich_{bread}", "close with the matching prepared slice already outside the toaster")
    if half.get("toasting"):
        return command("wait"), "wait for top bread to finish toasting", None
    if half.get("popped") and slices:
        return start("TakeToastOut", "all ingredients verified; close with the toasted top slice")
    if slices and not half.get("popped"):
        return start("PressToasterLever", "toast the remaining top slice before closing")
    return start(f"ToastBread_{bread}", "load the required top slice; do not substitute wrong bread")
