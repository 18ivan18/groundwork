import { useId } from "react";

import type { DocumentDetail, User } from "@/api/types";
import { docTypeLabel } from "@/lib/format";

import { AccessGroupsField } from "./AccessGroupsField";
import type { DocumentFormErrors, DocumentFormValues } from "./documentForm";
import { GroupChip } from "./GroupChip";

const INPUT =
  "h-9 w-full rounded-lg border border-input bg-card px-3 text-sm focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary aria-invalid:border-destructive disabled:opacity-60";
// No flex-1 here: in the drawer's column it would stretch a field to fill the height.
const FIELD = "flex min-w-0 flex-col gap-1.5 text-[13px] font-medium";
const ERROR = "text-[13px] font-normal text-error-fg";

interface TextFieldProps {
  label: string;
  value: string;
  onChange: (value: string) => void;
  error?: string;
  type?: "text" | "date";
  disabled?: boolean;
  /** Share a row's width with the fields beside it. */
  grow?: boolean;
}

function TextField({ label, value, onChange, error, type = "text", disabled, grow }: TextFieldProps) {
  const id = useId();
  return (
    <div className={grow ? `${FIELD} flex-1` : FIELD}>
      <label htmlFor={id}>{label}</label>
      <input
        id={id}
        type={type}
        className={INPUT}
        value={value}
        disabled={disabled}
        aria-invalid={error ? true : undefined}
        aria-describedby={error ? `${id}-error` : undefined}
        onChange={(event) => onChange(event.target.value)}
      />
      {error && (
        <span id={`${id}-error`} className={ERROR}>
          {error}
        </span>
      )}
    </div>
  );
}

interface EditableFieldsProps {
  values: DocumentFormValues;
  errors: DocumentFormErrors;
  onChange: (values: DocumentFormValues) => void;
  editor: User;
  disabled?: boolean;
}

/** Title, type, date and groups, for someone who may change them. */
export function EditableFields({ values, errors, onChange, editor, disabled }: EditableFieldsProps) {
  return (
    <>
      <TextField
        label="Title"
        value={values.title}
        error={errors.title}
        disabled={disabled}
        onChange={(title) => onChange({ ...values, title })}
      />
      <div className="flex flex-wrap gap-3">
        <TextField
          label="Type"
          grow
          value={values.docType}
          error={errors.docType}
          disabled={disabled}
          onChange={(docType) => onChange({ ...values, docType })}
        />
        <TextField
          label="Date"
          grow
          type="date"
          value={values.docDate}
          error={errors.docDate}
          disabled={disabled}
          onChange={(docDate) => onChange({ ...values, docDate })}
        />
      </div>
      <AccessGroupsField
        value={values.accessGroups}
        editor={editor}
        disabled={disabled}
        onChange={(accessGroups) => onChange({ ...values, accessGroups })}
      />
    </>
  );
}

const TERM = "text-[13px] font-medium";
const VALUE = "m-0 text-sm";

/** The same facts for someone who may only read them, and why they can't change them. */
export function ReadOnlyFields({ document }: { document: DocumentDetail }) {
  return (
    <>
      <p className="m-0 rounded-lg bg-secondary px-3.5 py-3 text-[13px] text-secondary-foreground">
        {document.owner_id === null
          ? "Documents from a corpus change only through the corpus, so nobody edits them here."
          : "Only its owner or an admin can change it."}
      </p>
      <dl className="m-0 grid grid-cols-[max-content_1fr] gap-x-4 gap-y-2.5">
        <dt className={TERM}>Type</dt>
        <dd className={VALUE}>{docTypeLabel(document.doc_type)}</dd>
        <dt className={TERM}>Date</dt>
        <dd className={`${VALUE} font-mono text-[13px]`}>{document.doc_date ?? "—"}</dd>
        <dt className={TERM}>Who can see it</dt>
        <dd className={`${VALUE} flex flex-wrap gap-1.5`}>
          {document.access_groups.map((group) => (
            <GroupChip key={group} group={group} />
          ))}
        </dd>
      </dl>
    </>
  );
}

/** Metadata from ingestion, such as a filing's ticker. The API doesn't edit it. */
export function MetadataList({ metadata }: { metadata: Record<string, string> }) {
  const entries = Object.entries(metadata);
  if (entries.length === 0) return null;
  return (
    <section className="flex flex-col gap-2" aria-labelledby="drawer-metadata">
      <h3
        id="drawer-metadata"
        className="text-[11px] font-semibold tracking-[0.06em] text-muted-foreground uppercase"
      >
        Metadata
      </h3>
      <dl className="m-0 grid grid-cols-[max-content_1fr] gap-x-4 gap-y-1.5 font-mono text-[13px]">
        {entries.map(([key, value]) => (
          <div key={key} className="contents">
            <dt className="text-muted-foreground">{key}</dt>
            <dd className="m-0 wrap-anywhere">{value}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}
