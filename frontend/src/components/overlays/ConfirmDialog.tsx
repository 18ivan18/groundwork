import { AlertDialog } from "radix-ui";
import { useState, type ReactNode, type RefObject } from "react";

import { useReturnFocus } from "./useReturnFocus";

export interface ConfirmDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: ReactNode;
  /** One line saying what will happen. */
  description: ReactNode;
  /** Anything more: a list of what is removed, a typed confirmation, an error. */
  children?: ReactNode;
  confirmLabel: string;
  cancelLabel?: string;
  /** `danger` for deletes. */
  variant?: "danger" | "primary";
  /**
   * Runs on confirm. If it returns a promise, the dialog shows it is working and stays open until
   * it settles: it closes when it resolves and stays open when it rejects, so the caller can show
   * the error in `children` or a toast.
   */
  onConfirm: () => unknown;
  /** Disable confirm, for example until the number of documents has been typed. */
  confirmDisabled?: boolean;
  returnFocusTo?: RefObject<HTMLElement | null>;
}

const BUTTON =
  "inline-flex min-h-11 items-center justify-center gap-2 rounded-lg border px-[18px] font-medium disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary";

/**
 * Asks before something that can't be undone (05-library-delete.html). Focus starts on Cancel,
 * Escape cancels, and focus returns to what opened it.
 */
export function ConfirmDialog({
  open,
  onOpenChange,
  title,
  description,
  children,
  confirmLabel,
  cancelLabel = "Cancel",
  variant = "danger",
  onConfirm,
  confirmDisabled = false,
  returnFocusTo,
}: ConfirmDialogProps) {
  const [pending, setPending] = useState(false);
  const onCloseAutoFocus = useReturnFocus(open, returnFocusTo);

  async function confirm() {
    const result = onConfirm();
    if (!(result instanceof Promise)) {
      onOpenChange(false);
      return;
    }
    setPending(true);
    try {
      await result;
      onOpenChange(false);
    } catch {
      // The caller reports the error; the dialog stays open so the user can retry or cancel.
    } finally {
      setPending(false);
    }
  }

  return (
    <AlertDialog.Root open={open} onOpenChange={(next) => !pending && onOpenChange(next)}>
      <AlertDialog.Portal>
        <AlertDialog.Overlay className="fixed inset-0 z-50 bg-foreground/35" />
        <AlertDialog.Content
          onCloseAutoFocus={onCloseAutoFocus}
          className="fixed top-1/2 left-1/2 z-50 flex w-[min(520px,calc(100%-32px))] -translate-x-1/2 -translate-y-1/2 flex-col rounded-[14px] bg-card shadow-[0_24px_60px_rgba(21,23,28,0.25)] outline-none"
        >
          <div className="px-[22px] pt-5">
            <AlertDialog.Title className="text-lg font-semibold">{title}</AlertDialog.Title>
          </div>
          <div className="flex flex-col gap-3 px-[22px] py-3.5">
            <AlertDialog.Description className="text-sm">{description}</AlertDialog.Description>
            {children}
          </div>
          <div className="flex justify-end gap-2 px-[22px] pt-3.5 pb-5">
            <AlertDialog.Cancel className={`${BUTTON} border-input bg-card hover:bg-muted`}>
              {cancelLabel}
            </AlertDialog.Cancel>
            <button
              type="button"
              onClick={() => void confirm()}
              disabled={confirmDisabled || pending}
              aria-busy={pending}
              className={`${BUTTON} text-white ${
                variant === "danger"
                  ? "border-destructive bg-destructive hover:bg-destructive/90"
                  : "border-primary bg-primary hover:bg-primary/90"
              }`}
            >
              {confirmLabel}
            </button>
          </div>
        </AlertDialog.Content>
      </AlertDialog.Portal>
    </AlertDialog.Root>
  );
}
