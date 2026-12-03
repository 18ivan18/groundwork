/** An access group, as in 03-library.html: private groups dashed, the others tinted. */
export function GroupChip({ group }: { group: string }) {
  const base = "inline-flex items-center rounded-full px-2 py-0.5 font-mono text-[11px] font-medium";
  return group.startsWith("private:") ? (
    <span className={`${base} border border-dashed border-input bg-muted text-secondary-foreground`}>
      {group}
    </span>
  ) : (
    <span className={`${base} bg-chip text-primary`}>{group}</span>
  );
}
