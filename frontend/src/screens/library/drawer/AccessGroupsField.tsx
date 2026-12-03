import type { User } from "@/api/types";

import { accessWarning, splitGroups, toggleGroup } from "./documentForm";
import { GroupChip } from "./GroupChip";

interface AccessGroupsFieldProps {
  /** Every group on the document as edited. */
  value: string[];
  onChange: (accessGroups: string[]) => void;
  editor: User;
  disabled?: boolean;
}

/**
 * "Who can see it": a checkbox for each of the editor's own groups. Groups on the document that
 * the editor is not in are listed read-only and kept on save.
 */
export function AccessGroupsField({ value, onChange, editor, disabled }: AccessGroupsFieldProps) {
  const { offered, kept } = splitGroups(value, editor.groups);
  const warning = accessWarning(value, editor);

  return (
    <fieldset className="m-0 flex flex-col gap-1.5 border-0 p-0" aria-describedby="access-hint">
      <legend className="mb-1.5 p-0 text-[13px] font-medium">Who can see it</legend>
      <div className="flex flex-wrap gap-x-4 gap-y-2">
        {offered.map((group) => (
          <label key={group} className="inline-flex min-h-9 items-center gap-1.5 font-mono text-xs">
            <input
              type="checkbox"
              className="size-4 accent-primary"
              checked={value.includes(group)}
              disabled={disabled}
              onChange={(event) => onChange(toggleGroup(value, group, event.target.checked))}
            />
            {group}
          </label>
        ))}
      </div>
      {kept.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 text-[13px] text-muted-foreground">
          <span>Also shared with</span>
          {kept.map((group) => (
            <GroupChip key={group} group={group} />
          ))}
          <span>: you're not in {kept.length === 1 ? "this group" : "these groups"}, so it stays.</span>
        </div>
      )}
      <span id="access-hint" className="text-[13px] text-muted-foreground">
        You can grant only groups you belong to. Changing access takes effect on the next search;
        nothing is re-embedded.
      </span>
      {warning === "loses-access" && (
        <p role="alert" className="m-0 rounded-lg bg-warning-bg px-3.5 py-3 text-[13px] text-warning-fg">
          None of these groups is yours: after saving, you will no longer see this document.
        </p>
      )}
      {warning === "none" && (
        <p role="status" className="m-0 rounded-lg bg-chip px-3.5 py-3 text-[13px] text-primary">
          No group chosen: only you will see it.
        </p>
      )}
    </fieldset>
  );
}
