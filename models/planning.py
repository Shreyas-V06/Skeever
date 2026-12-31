from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class StepStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class PlanStep(BaseModel):
    id: int
    description: str
    status: StepStatus = StepStatus.PENDING
    note: str | None = None


class Plan(BaseModel):
    name: str
    goal: str
    steps: list[PlanStep] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)


class PlanStore(BaseModel):
    """Stores plans scoped by execution ID and plan name.

    Mapping structure: ``plans[execution_id][plan_name] = Plan``.
    """

    plans: dict[str, dict[str, Plan]] = Field(default_factory=dict)

    def _require_plan(self, execution_id: str, name: str) -> Plan:
        plan = self.get_plan(execution_id, name)
        if plan is None:
            raise KeyError(
                f"Plan '{name}' not found for execution '{execution_id}'."
            )
        return plan

    def _require_step(self, plan: Plan, step_id: int) -> PlanStep:
        for step in plan.steps:
            if step.id == step_id:
                return step
        raise KeyError(f"Step {step_id} not found in plan '{plan.name}'.")

    def create_plan(
        self,
        execution_id: str,
        name: str,
        goal: str,
        steps: list[str] | None = None,
    ) -> Plan:
        execution_plans = self.plans.setdefault(execution_id, {})
        if name in execution_plans:
            raise ValueError(
                f"Plan '{name}' already exists for execution '{execution_id}'."
            )
        plan_steps = [
            PlanStep(id=index, description=desc)
            for index, desc in enumerate(steps or [], start=1)
        ]
        plan = Plan(name=name, goal=goal, steps=plan_steps)
        execution_plans[name] = plan
        return plan

    def get_plan(self, execution_id: str, name: str) -> Plan | None:
        return self.plans.get(execution_id, {}).get(name)

    def list_plans(self, execution_id: str) -> list[str]:
        return list(self.plans.get(execution_id, {}).keys())

    def add_plan_steps(
        self,
        execution_id: str,
        name: str,
        steps: list[str],
    ) -> Plan:
        plan = self._require_plan(execution_id, name)
        next_id = max((step.id for step in plan.steps), default=0) + 1
        for offset, desc in enumerate(steps):
            plan.steps.append(PlanStep(id=next_id + offset, description=desc))
        plan.updated_at = _utc_now()
        return plan

    def edit_plan_step(
        self,
        execution_id: str,
        name: str,
        step_id: int,
        description: str,
    ) -> Plan:
        plan = self._require_plan(execution_id, name)
        step = self._require_step(plan, step_id)
        step.description = description
        plan.updated_at = _utc_now()
        return plan

    def mark_plan_step(
        self,
        execution_id: str,
        name: str,
        step_id: int,
        status: StepStatus,
        note: str | None = None,
    ) -> Plan:
        plan = self._require_plan(execution_id, name)
        step = self._require_step(plan, step_id)
        step.status = status
        if note is not None:
            step.note = note
        plan.updated_at = _utc_now()
        return plan

    def remove_plan_step(
        self,
        execution_id: str,
        name: str,
        step_id: int,
    ) -> Plan:
        plan = self._require_plan(execution_id, name)
        step = self._require_step(plan, step_id)
        plan.steps.remove(step)
        plan.updated_at = _utc_now()
        return plan

    def delete_plan(self, execution_id: str, name: str) -> bool:
        execution_plans = self.plans.get(execution_id)
        if not execution_plans or name not in execution_plans:
            return False
        del execution_plans[name]
        return True

    def clear_execution(self, execution_id: str) -> None:
        self.plans.pop(execution_id, None)
