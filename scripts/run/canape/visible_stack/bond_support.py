"""Opt-in human provenance support; never installed in robot/package runners.

A live, verified human bond can carry weight instead of the contact solver.
Keep current contact, penetration and common-base alignment requirements.
"""
from contextvars import ContextVar
from functools import wraps

import numpy as np
from scripts.run.canape import placement_queries as original
from .stack_alignment import centre
from scripts.run.canape.layer_anchor import PickPlaceLayerAnchor
from .flat_recipe_pose import SHRIMP_OFFSET, LEMON_OFFSET
from cooke.evaluation import placement


class TomatoAnchor(PickPlaceLayerAnchor):
    def retain_additional_human_pair(self, bond, count, gap):
        proof = self.human_collision_centres.get(bond.upper)
        valid = bool(bond.upper.startswith('cherry_tomato_')
                     and bond.lower.startswith('salmon_') and proof
                     and proof['verified'] and proof['bond'] is bond
                     and self._centered(bond) and count and gap is not None
                     and -.002 <= gap <= .002)
        if valid and bond.upper not in self.retained_caper_logged:
            self.retained_caper_logged.add(bond.upper)
            self.events.append(dict(t=float(self.data.time),
                action='retain_verified_human_tomato_salmon_bond',
                upper=bond.upper, lower=bond.lower, upward_contacts=count,
                min_gap_mm=gap*1000,
                reason='an earlier run lost tomato after friction handoff; actual human release required'))
        return valid


class RootAnchor(TomatoAnchor):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.human_roots_logged=set()

    def retain_additional_human_pair(self,bond,count,gap):
        if super().retain_additional_human_pair(bond,count,gap):
            return True
        proof=self.human_collision_centres.get(bond.upper)
        valid=bool(bond.upper.startswith('herb_cheese_')
                   and bond.lower.startswith('cracker_')
                   and proof and proof['verified'] and proof['bond'] is bond
                   and proof['base']==bond.lower
                   and self._centered(bond) and count and gap is not None
                   and -.002<=gap<=.002)
        if valid and bond.upper not in self.human_roots_logged:
            self.human_roots_logged.add(bond.upper)
            self.events.append(dict(t=float(self.data.time),
                action='retain_verified_human_root_cheese',upper=bond.upper,
                lower=bond.lower,base=proof['base'],upward_contacts=count,
                min_gap_mm=gap*1000,provenance='actual verified human release only'))
        return valid


class HamAnchor(RootAnchor):
    def retain_additional_human_pair(self,bond,count,gap):
        if super().retain_additional_human_pair(bond,count,gap):return True
        proof=self.human_collision_centres.get(bond.upper)
        root_pair=bond.upper.startswith('cheese_') and bond.lower.startswith('cracker_')
        ham_pair=bond.upper.startswith('ham_') and bond.lower.startswith('cheese_')
        valid=bool((root_pair or ham_pair) and proof and proof['verified']
            and proof['bond'] is bond and proof['base'].startswith('cracker_')
            and (not root_pair or proof['base']==bond.lower)
            and self._centered(bond) and count and gap is not None and -.002<=gap<=.002)
        if valid and bond.upper not in self.human_roots_logged:
            self.human_roots_logged.add(bond.upper)
            self.events.append(dict(t=float(self.data.time),action='retain_verified_human_ham_layer',
                upper=bond.upper,lower=bond.lower,base=proof['base'],upward_contacts=count,
                min_gap_mm=gap*1000,provenance='actual verified human release only'))
        return valid


class HandoffAnchor(HamAnchor):
    def observe(self,state):
        for upper,holder in state.get('holders',{}).items():
            actor=holder[0] if isinstance(holder,(list,tuple)) and holder else holder
            if str(actor).startswith(('robot','yam')) and upper in self.bonds:
                self.verified_release_grace.pop(upper,None)
        return super().observe(state)


class FlatAnchor(HandoffAnchor):
    def bind_verified(self,upper_name,lower_name,depth):
        accepted=super().bind_verified(upper_name,lower_name,depth)
        if accepted and upper_name.startswith('ham_') and lower_name.startswith('cheese_'):
            up=self.model.body('prop_'+upper_name).id;lo=self.model.body('prop_'+lower_name).id
            self.bonds[upper_name].position=self.data.xmat[lo].reshape(3,3).T@(self.data.xpos[up]-self.data.xpos[lo])
            self.events[-1]['ham_cheese_load_preload_mm']=0.
        return accepted
    def observe(self,state):
        for upper,holder in state.get('holders',{}).items():
            actor=holder[0] if isinstance(holder,(list,tuple)) and holder else holder
            if str(actor).startswith(('robot','yam')):
                getattr(self,'human_stack_release_owners_v1',{}).pop(upper,None)
                self.human_collision_centres.pop(upper,None)
        filtered=dict(state,canape=dict(state.get('canape') or {},slots={}))
        return super().observe(filtered)
    def mark_human_release(self,upper,base):
        bond=self.bonds.get(upper)
        if not bond:return False
        if upper==base and upper.startswith(('cracker_','cucumber_')):
            owned=getattr(self,'human_stack_release_owners_v1',{}).get(upper)==base
            count,gap=self._contact(upper,bond.lower)
            verified=bool(owned and count and gap is not None and -.0008<=gap<=.0003)
            self.human_collision_centres[upper]=dict(bond=bond,verified=verified,base=base,human_base=True,collision_center_offset_mm=0,common_base_offset_mm=0)
            self.events.append(dict(t=float(self.data.time),action='human_verified_base_retention_check',upper=upper,lower=bond.lower,verified=verified))
            return verified
        if upper.startswith('shrimp_') or (upper.startswith('lemon_') and bond.lower.startswith('shrimp_')):
            owned=getattr(self,'human_stack_release_owners_v1',{}).get(upper)==base
            root=centre(self.model,self.data,base);up=centre(self.model,self.data,upper)
            offset=np.array(SHRIMP_OFFSET if upper.startswith('shrimp_') else LEMON_OFFSET)
            rot=self.data.xmat[self.model.body('prop_'+base).id].reshape(3,3)
            error=float(np.linalg.norm((up-root-rot@offset)[:2]));count,gap=self._contact(upper,bond.lower)
            verified=bool(owned and error<=.002 and count and gap is not None and -.0008<=gap<=.0003)
            self.human_collision_centres[upper]=dict(bond=bond,verified=verified,base=base,recipe_pose=True,collision_center_offset_mm=float(np.linalg.norm((up-centre(self.model,self.data,bond.lower))[:2])*1000),common_base_offset_mm=float(np.linalg.norm((up-root)[:2])*1000),recipe_error_mm=error*1000)
            self.events.append(dict(t=float(self.data.time),action='human_recipe_pose_retention_check',upper=upper,base=base,verified=verified,recipe_error_mm=error*1000))
            return verified
        return super().mark_human_release(upper,base)
    def retain_additional_human_pair(self,bond,count,gap):
        proof=self.human_collision_centres.get(bond.upper,{})
        if proof.get('human_base') and proof.get('verified') and proof.get('bond') is bond:
            return bool(count and gap is not None and -.0008<=gap<=.0003)
        return super().retain_additional_human_pair(bond,count,gap)


class HumanLayerAnchor(FlatAnchor):
    def observe(self,state):
        holders=state.get('holders',{})
        roots=set()
        for name,holder in holders.items():
            actor=holder[0] if isinstance(holder,(tuple,list)) and holder else holder
            if str(actor).startswith(('robot','yam')):roots.add(name)
        if not roots:return super().observe(state)
        affected=set(roots)
        while True:
            added={up for up,bond in self.bonds.items() if bond.lower in affected}
            added.update(up for up,row in self.friction_only.items() if row[0] in affected)
            if added.issubset(affected):break
            affected.update(added)
        dependent=sorted(affected-roots)
        if dependent:
            self.events.append(dict(t=float(self.data.time),action='robot_chain_assistance_revoked',
                robot_held=sorted(roots),dependent_layers=dependent,
                scope='human anchor only; live StateEngine holders unchanged'))
        local_holders=dict(holders)
        for name in affected:
            local_holders[name]=['robot_dependency','r']
        return super().observe(dict(state,holders=local_holders))


class HumanBondSupport:
    def __init__(self):
        self.anchors = []
        self._query_scope = ContextVar("human_support_query_scope", default=None)
        self.query_metrics = dict(scopes=0, scoped_reads=0, cache_hits=0, unscoped_reads=0)

    def make_anchor(self, model, data, task_doc):
        anchor = HumanLayerAnchor(model, data, task_doc)
        self.anchors.append(anchor)
        return anchor

    def scoped_observer(self, observe):
        """Reuse provenance only inside the read-only canape observation.

        The adapter installs this around StateBase._canape, not around a
        physics tick or a timestamp. _canape reads geometry and updates logical
        bindings, but never moves food or changes human release ownership.
        Each nested observation gets its own scope, reset even on exceptions.
        """
        @wraps(observe)
        def measured(engine, *args, **kwargs):
            self.query_metrics["scopes"] += 1
            token = self._query_scope.set(dict(model=engine.model, data=engine.data, pairs=None))
            try:
                return observe(engine, *args, **kwargs)
            finally:
                self._query_scope.reset(token)
        return measured

    def _current_pairs(self, model, data):
        variable = getattr(self, "_query_scope", None)
        scope = variable.get() if variable is not None else None
        if scope is None or scope["model"] is not model or scope["data"] is not data:
            if hasattr(self, "query_metrics"):
                self.query_metrics["unscoped_reads"] += 1
            return self.verified_pairs(model, data)
        if scope["pairs"] is None:
            self.query_metrics["scoped_reads"] += 1
            scope["pairs"] = self.verified_pairs(model, data)
        else:
            self.query_metrics["cache_hits"] += 1
        return scope["pairs"]

    def _centered_pairs(self, model, data):
        pairs = {}
        for anchor in self.anchors:
            if anchor.model is not model or anchor.data is not data:
                continue
            for upper, proof in anchor.human_collision_centres.items():
                bond = anchor.bonds.get(upper)
                if not proof['verified'] or bond is None or proof['bond'] is not bond:
                    continue
                up, lo, root = [centre(model, data, n) for n in (upper, bond.lower, proof['base'])]
                if max(np.linalg.norm(up[:2]-lo[:2]), np.linalg.norm(up[:2]-root[:2])) > .008:
                    continue
                ids = [int(model.body_rootid[model.body('prop_'+n).id]) for n in (upper,bond.lower)]
                pairs[ids[0]] = ids[1]
        return pairs

    def supported_bodies(self, model, data, base, centres, *, held=(), contacts=None, require_settled=True, history=None):
        pairs = self._current_pairs(model, data) if not require_settled else {}
        if not pairs:
            return original.supported_bodies(model,data,base,centres,held=held,contacts=contacts,
                                             require_settled=require_settled,history=history)
        bodies = set(centres) | {base}
        contacts = placement.read_contacts(model,data,bodies) if contacts is None else contacts
        found = {base}; pending = bodies-set(held)-found
        if base in held:
            return set()
        if isinstance(contacts, placement.IndexedSupportContacts):
            by_body, neighbours = contacts.support_index
        else:
            by_body = {b: [] for b in bodies}
            neighbours = {b: set() for b in bodies}
            for c in contacts:
                for b in {c.body_a,c.body_b} & bodies:
                    by_body[b].append(c)
                    neighbours[b].add(c.body_b if b == c.body_a else c.body_a)
        while pending:
            additions = set()
            for body in pending:
                if placement.POLICY.min_load_n > 0 and not neighbours.get(body, set()) & found:
                    continue
                cs=by_body.get(body, ())
                report=placement._support(model,body,cs,found,require_weight=False)
                if report['supported']:
                    additions.add(body); continue
                lower=pairs.get(body)
                if lower not in found:
                    continue
                if report['contact_local_true_penetrations']:
                    continue
                for c in cs:
                    first=c.body_a==body
                    other=c.body_b if first else c.body_a
                    up=-c.normal_z if first else c.normal_z
                    if (other==lower and -placement.POLICY.max_penetration_m <= c.gap <= 0
                            and up>=placement.POLICY.min_upward_normal):
                        additions.add(body); break
            if not additions:break
            found.update(additions);pending-=additions
        return found-{base}

    def verified_pairs(self,model,data):
        pairs=self._centered_pairs(model,data)
        for anchor in self.anchors:
            if anchor.model is not model or anchor.data is not data:continue
            for upper,proof in anchor.human_collision_centres.items():
                bond=anchor.bonds.get(upper)
                if not(proof.get('recipe_pose') and proof['verified'] and bond is proof['bond'] and getattr(anchor,'human_stack_release_owners_v1',{}).get(upper)==proof['base']):continue
                root=centre(model,data,proof['base']);up=centre(model,data,upper);rot=data.xmat[model.body('prop_'+proof['base']).id].reshape(3,3)
                expected=rot@np.array(SHRIMP_OFFSET if upper.startswith('shrimp_') else LEMON_OFFSET)
                if np.linalg.norm((up-root-expected)[:2])>.002:continue
                count,gap=anchor._contact(upper,bond.lower)
                if not count or gap is None or not -.0008<=gap<=.0003:continue
                pairs[int(model.body_rootid[model.body('prop_'+upper).id])]=int(model.body_rootid[model.body('prop_'+bond.lower).id])
        return pairs
