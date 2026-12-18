"""카나페의 전체 실행 후보를 보존하고 기존 정책의 동점만 seed로 추첨한다.

현재 atomic에는 실측 소요시간이 없으므로 baseline의 duration=1은 비용 근거가
아니다. 여기서 동점 집합은 정책상 같은 점수인 후보이며 전역 최적해라는 뜻이 아니다.
관측 fact, 자원 예약, 시작/성공 조건은 기존 State Engine이 판정한다.
"""

from cooke.state_engine.core.policy import BaselineBranchPolicy, Preferences


class CanapeBranchPolicy(BaselineBranchPolicy):
    def __init__(self, recipe, rng):
        super().__init__(recipe)
        self.rng = rng

    def equally_ranked(self, agent, executable, prefs=None):
        prefs = prefs or Preferences()
        candidates = list(executable)
        own = [tid for tid in candidates if prefs.owner_of(tid) in (None, agent)]
        candidates = own or candidates
        if not candidates:
            return []
        support = self._support_tasks(agent, prefs)
        scores = {tid: self._score(agent, self.recipe.task(tid), prefs, support)[:-1]
                  for tid in candidates}
        best = max(scores.values())
        return sorted(tid for tid in candidates if scores[tid] == best)

    def select(self, agent, executable, prefs=None):
        choices = self.equally_ranked(agent, executable, prefs)
        return self.rng.choice(choices) if choices else None


def slot_options(observed, plans, blocked):
    """One decision snapshot's per-slot observations and all feasible actions."""
    result = {}
    for place, row in (observed.get("canape") or {}).get("slots", {}).items():
        result[place] = dict(
            menu=row.get("kind"), plate=row.get("plate"), base=row.get("base"),
            cream=bool(row.get("cheese")), toppings=row.get("toppings", {}),
            complete=bool(row.get("complete")),
            available_tasks=[task for task, info in plans.items()
                             if info.get("place") == place and blocked.get(task) == ""],
        )
    return result
