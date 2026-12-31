from difflib import get_close_matches
from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from models.planning import Plan, PlanStore, StepStatus

# Single in-memory store holding all Plan objects scoped by execution_id and name.
plan_store = PlanStore()


def _missing_execution_error() -> dict:
    return {
        "status": "error",
        "error": "Plan context is unavailable because execution_id is missing.",
        "suggestion": "Ensure execution_id is present in the agent state before calling plan tools.",
    }


def _invalid_name_error(name: str) -> dict:
    return {
        "status": "error",
        "error": f"Invalid plan name: {name!r}. Plan name must be a non-empty string.",
        "suggestion": "Provide a short, unique, non-empty name for the plan (e.g., 'data_analysis').",
    }


def _plan_not_found(execution_id: str, name: str) -> dict:
    available = sorted(plan_store.list_plans(execution_id))
    close_matches = get_close_matches(name, available, n=3, cutoff=0.4)

    if not available:
        suggestion = (
            "No plans exist in this execution yet. "
            "Call create_plan(name=..., steps=[...]) to create one."
        )
    elif close_matches:
        suggestion = (
            f"Did you mean {', '.join(repr(m) for m in close_matches)}? "
            "Call list_plans() to inspect all plans and their progress."
        )
    else:
        suggestion = (
            f"Call list_plans() to see existing plans, or create_plan(name={name!r}, steps=[...]) "
            "to create a new one."
        )

    response = {
        "status": "error",
        "error": f"Plan '{name}' was not found.",
        "available_plans": available,
        "suggestion": suggestion,
    }
    if close_matches:
        response["did_you_mean"] = close_matches
    return response


def _invalid_step_index(plan: Plan, step_index: int) -> dict:
    total = len(plan.steps)
    if total == 0:
        return {
            "status": "error",
            "name": plan.name,
            "step_index": step_index,
            "total_steps": 0,
            "error": f"Plan '{plan.name}' has no steps.",
            "suggestion": (
                f"Use add_plan_steps(name={plan.name!r}, steps=[...]) "
                "to add steps before editing, marking, or removing them."
            ),
        }

    max_index = total - 1
    if step_index == total:
        hint = (
            f"step_index is zero-indexed (valid range is 0 to {max_index}). "
            f"Did you mean step_index={max_index} ('{plan.steps[max_index].description}')?"
        )
    elif step_index < 0:
        hint = (
            f"step_index must be non-negative and zero-indexed (valid range is 0 to {max_index}). "
            "Call get_plan() to inspect current step indices."
        )
    else:
        hint = (
            f"Valid zero-indexed positions are 0 to {max_index}. "
            "Call get_plan() to inspect current step indices."
        )

    return {
        "status": "error",
        "name": plan.name,
        "step_index": step_index,
        "total_steps": total,
        "valid_range": f"0-{max_index}",
        "error": f"Invalid step_index {step_index} for plan '{plan.name}'.",
        "steps_preview": [
            {"index": idx, "description": step.description}
            for idx, step in enumerate(plan.steps)
        ],
        "suggestion": hint,
    }


def _clean_steps(steps: list[str]) -> tuple[list[str], list[int]]:
    cleaned: list[str] = []
    empty_indices: list[int] = []
    for idx, desc in enumerate(steps):
        if isinstance(desc, str) and desc.strip():
            cleaned.append(desc.strip())
        else:
            empty_indices.append(idx)
    return cleaned, empty_indices


def _serialize_plan(plan: Plan) -> dict:
    total = len(plan.steps)
    completed_count = sum(1 for s in plan.steps if s.status == StepStatus.COMPLETED)
    remaining_count = total - completed_count
    percent_complete = round((completed_count / total) * 100, 1) if total else 0.0

    steps_data = []
    next_incomplete = None
    for idx, step in enumerate(plan.steps):
        is_completed = step.status == StepStatus.COMPLETED
        item = {
            "index": idx,
            "id": step.id,
            "description": step.description,
            "completed": is_completed,
            "status": step.status.value,
        }
        steps_data.append(item)
        if not is_completed and next_incomplete is None:
            next_incomplete = {"index": idx, "description": step.description}

    return {
        "name": plan.name,
        "goal": plan.goal,
        "total_steps": total,
        "completed_steps": completed_count,
        "remaining_steps": remaining_count,
        "percent_complete": percent_complete,
        "all_completed": total > 0 and remaining_count == 0,
        "next_incomplete_step": next_incomplete,
        "steps": steps_data,
        "updated_at": plan.updated_at.isoformat(),
    }


def _next_step_suggestion(plan: Plan) -> str:
    total = len(plan.steps)
    if total == 0:
        return f"Use add_plan_steps(name={plan.name!r}, steps=[...]) to add tasks to this plan."
    for idx, step in enumerate(plan.steps):
        if step.status != StepStatus.COMPLETED:
            return (
                f"Next incomplete step is index {idx}: '{step.description}'. "
                f"Mark it done with mark_plan_step(name={plan.name!r}, step_index={idx}, completed=True)."
            )
    return f"All steps in plan '{plan.name}' are complete."


@tool
def create_plan(
    name: str,
    steps: list[str],
    execution_id: Annotated[str, InjectedState("execution_id")] = None,
) -> dict:
    """Create a new execution plan.

    Args:
        name: Unique name for the plan.
        steps: Ordered list of planned task descriptions.

    All steps are initially marked incomplete.
    """
    if not execution_id:
        return _missing_execution_error()

    clean_name = name.strip() if isinstance(name, str) else ""
    if not clean_name:
        return _invalid_name_error(name)

    existing = plan_store.get_plan(execution_id, clean_name)
    if existing is not None:
        return {
            "status": "error",
            "error": f"Plan '{clean_name}' already exists in this execution.",
            "existing_plan": _serialize_plan(existing),
            "available_plans": sorted(plan_store.list_plans(execution_id)),
            "suggestion": (
                f"Use get_plan(name={clean_name!r}) to view it, "
                f"add_plan_steps(name={clean_name!r}, steps=[...]) to extend it, "
                "or choose a different unique plan name."
            ),
        }

    cleaned_steps, empty_indices = _clean_steps(steps)
    if not steps or empty_indices:
        return {
            "status": "error",
            "error": (
                "steps must be a non-empty list of non-empty task descriptions."
                if not steps
                else f"Empty step description(s) found at index(es): {empty_indices}."
            ),
            "suggestion": "Provide a list of clear, non-empty strings describing each planned step.",
        }

    plan = plan_store.create_plan(
        execution_id=execution_id,
        name=clean_name,
        goal=clean_name,
        steps=cleaned_steps,
    )
    return {
        "status": "created",
        **_serialize_plan(plan),
        "message": f"Created plan '{clean_name}' with {len(cleaned_steps)} step(s).",
        "suggestion": _next_step_suggestion(plan),
    }


@tool
def get_plan(
    name: str,
    execution_id: Annotated[str, InjectedState("execution_id")] = None,
) -> dict:
    """Retrieve a plan and its steps.

    Args:
        name: Name of the plan to retrieve.

    Returns all steps with their completion status.
    """
    if not execution_id:
        return _missing_execution_error()

    clean_name = name.strip() if isinstance(name, str) else ""
    if not clean_name:
        return _invalid_name_error(name)

    plan = plan_store.get_plan(execution_id, clean_name)
    if plan is None:
        return _plan_not_found(execution_id, clean_name)

    serialized = _serialize_plan(plan)
    return {
        "status": "ok",
        **serialized,
        "message": (
            f"Plan '{clean_name}': {serialized['completed_steps']}/{serialized['total_steps']} "
            f"step(s) completed ({serialized['percent_complete']}%)."
        ),
        "suggestion": _next_step_suggestion(plan),
    }


@tool
def list_plans(
    execution_id: Annotated[str, InjectedState("execution_id")] = None,
) -> dict:
    """List all plans in the current execution.

    Returns plan names and basic progress information.
    """
    if not execution_id:
        return _missing_execution_error()

    plan_names = sorted(plan_store.list_plans(execution_id))
    summaries = []
    for plan_name in plan_names:
        plan = plan_store.get_plan(execution_id, plan_name)
        if plan is None:
            continue
        total = len(plan.steps)
        completed_count = sum(1 for s in plan.steps if s.status == StepStatus.COMPLETED)
        summaries.append(
            {
                "name": plan.name,
                "total_steps": total,
                "completed_steps": completed_count,
                "remaining_steps": total - completed_count,
                "percent_complete": round((completed_count / total) * 100, 1) if total else 0.0,
                "all_completed": total > 0 and completed_count == total,
            }
        )

    suggestion = (
        "Call create_plan(name=..., steps=[...]) to create your first plan."
        if not summaries
        else "Call get_plan(name=...) to inspect full steps for any plan."
    )
    return {
        "status": "ok",
        "plan_count": len(summaries),
        "plans": summaries,
        "message": f"Found {len(summaries)} plan{'' if len(summaries) == 1 else 's'} in this execution.",
        "suggestion": suggestion,
    }


@tool
def add_plan_steps(
    name: str,
    steps: list[str],
    execution_id: Annotated[str, InjectedState("execution_id")] = None,
) -> dict:
    """Add new steps to an existing plan.

    Args:
        name: Name of the plan.
        steps: New step descriptions to append.
    """
    if not execution_id:
        return _missing_execution_error()

    clean_name = name.strip() if isinstance(name, str) else ""
    if not clean_name:
        return _invalid_name_error(name)

    plan = plan_store.get_plan(execution_id, clean_name)
    if plan is None:
        return _plan_not_found(execution_id, clean_name)

    cleaned_steps, empty_indices = _clean_steps(steps)
    if not steps or empty_indices:
        return {
            "status": "error",
            "name": clean_name,
            "error": (
                "steps must be a non-empty list of non-empty task descriptions."
                if not steps
                else f"Empty step description(s) found at index(es): {empty_indices}."
            ),
            "suggestion": "Provide one or more non-empty step descriptions to append.",
        }

    previous_total = len(plan.steps)
    updated_plan = plan_store.add_plan_steps(execution_id, clean_name, cleaned_steps)
    added_indices = list(range(previous_total, len(updated_plan.steps)))

    return {
        "status": "updated",
        "added_count": len(cleaned_steps),
        "added_indices": added_indices,
        **_serialize_plan(updated_plan),
        "message": f"Added {len(cleaned_steps)} step(s) to plan '{clean_name}'.",
        "suggestion": _next_step_suggestion(updated_plan),
    }


@tool
def edit_plan_step(
    name: str,
    step_index: int,
    new_description: str,
    execution_id: Annotated[str, InjectedState("execution_id")] = None,
) -> dict:
    """Edit an existing plan step.

    Args:
        name: Name of the plan.
        step_index: Zero-indexed position of the step.
        new_description: Replacement step description.
    """
    if not execution_id:
        return _missing_execution_error()

    clean_name = name.strip() if isinstance(name, str) else ""
    if not clean_name:
        return _invalid_name_error(name)

    plan = plan_store.get_plan(execution_id, clean_name)
    if plan is None:
        return _plan_not_found(execution_id, clean_name)

    if step_index < 0 or step_index >= len(plan.steps):
        return _invalid_step_index(plan, step_index)

    clean_desc = new_description.strip() if isinstance(new_description, str) else ""
    if not clean_desc:
        return {
            "status": "error",
            "name": clean_name,
            "step_index": step_index,
            "error": "new_description must be a non-empty string.",
            "suggestion": (
                f"Provide a clear replacement description, or use "
                f"remove_plan_step(name={clean_name!r}, step_index={step_index}) to delete the step."
            ),
        }

    target_step = plan.steps[step_index]
    previous_description = target_step.description
    updated_plan = plan_store.edit_plan_step(
        execution_id=execution_id,
        name=clean_name,
        step_id=target_step.id,
        description=clean_desc,
    )

    return {
        "status": "updated",
        "step_index": step_index,
        "previous_description": previous_description,
        "new_description": clean_desc,
        **_serialize_plan(updated_plan),
        "message": f"Updated step {step_index} in plan '{clean_name}'.",
        "suggestion": _next_step_suggestion(updated_plan),
    }


@tool
def mark_plan_step(
    name: str,
    step_index: int,
    completed: bool,
    execution_id: Annotated[str, InjectedState("execution_id")] = None,
) -> dict:
    """Update the completion status of a plan step.

    Args:
        name: Name of the plan.
        step_index: Zero-indexed position of the step.
        completed: True to mark complete, False to mark incomplete.
    """
    if not execution_id:
        return _missing_execution_error()

    clean_name = name.strip() if isinstance(name, str) else ""
    if not clean_name:
        return _invalid_name_error(name)

    plan = plan_store.get_plan(execution_id, clean_name)
    if plan is None:
        return _plan_not_found(execution_id, clean_name)

    if step_index < 0 or step_index >= len(plan.steps):
        return _invalid_step_index(plan, step_index)

    target_step = plan.steps[step_index]
    previous_completed = target_step.status == StepStatus.COMPLETED
    new_status = StepStatus.COMPLETED if completed else StepStatus.PENDING
    updated_plan = plan_store.mark_plan_step(
        execution_id=execution_id,
        name=clean_name,
        step_id=target_step.id,
        status=new_status,
    )

    state_label = "complete" if completed else "incomplete"
    return {
        "status": "updated",
        "step_index": step_index,
        "description": target_step.description,
        "previous_completed": previous_completed,
        "completed": completed,
        "unchanged": previous_completed == completed,
        **_serialize_plan(updated_plan),
        "message": (
            f"Step {step_index} ('{target_step.description}') in plan '{clean_name}' "
            f"was already marked {state_label}."
            if previous_completed == completed
            else f"Marked step {step_index} ('{target_step.description}') in plan '{clean_name}' as {state_label}."
        ),
        "suggestion": _next_step_suggestion(updated_plan),
    }


@tool
def remove_plan_step(
    name: str,
    step_index: int,
    execution_id: Annotated[str, InjectedState("execution_id")] = None,
) -> dict:
    """Remove a specific step from a plan.

    Args:
        name: Name of the plan.
        step_index: Zero-indexed position of the step to remove.
    """
    if not execution_id:
        return _missing_execution_error()

    clean_name = name.strip() if isinstance(name, str) else ""
    if not clean_name:
        return _invalid_name_error(name)

    plan = plan_store.get_plan(execution_id, clean_name)
    if plan is None:
        return _plan_not_found(execution_id, clean_name)

    if step_index < 0 or step_index >= len(plan.steps):
        return _invalid_step_index(plan, step_index)

    target_step = plan.steps[step_index]
    removed_description = target_step.description
    updated_plan = plan_store.remove_plan_step(
        execution_id=execution_id,
        name=clean_name,
        step_id=target_step.id,
    )

    shift_note = (
        f" Steps after index {step_index} have shifted down by 1."
        if step_index < len(updated_plan.steps)
        else ""
    )
    return {
        "status": "updated",
        "removed_step_index": step_index,
        "removed_description": removed_description,
        **_serialize_plan(updated_plan),
        "message": f"Removed step {step_index} ('{removed_description}') from plan '{clean_name}'.{shift_note}",
        "suggestion": _next_step_suggestion(updated_plan),
    }


PLAN_TOOLS = [
    create_plan,
    get_plan,
    list_plans,
    add_plan_steps,
    edit_plan_step,
    mark_plan_step,
    remove_plan_step,
]
