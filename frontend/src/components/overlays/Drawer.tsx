import { X } from "lucide-react";
import { Dialog as DialogPrimitive } from "radix-ui";
import { useRef, type ReactNode, type RefObject } from "react";

import { useReturnFocus } from "./useReturnFocus";

export interface DrawerProps {
  open: boolean;
  /**
   * Called with false on Escape, the close button or a click outside. To ask before closing
   * (unsaved changes), don't pass false on: open a ConfirmDialog instead.
   */
  onOpenChange: (open: boolean) => void;
  title: ReactNode;
  /** A line under the title. Screen readers read it with the title. */
  description?: ReactNode;
  /** Badges or meta shown under the title. */
  meta?: ReactNode;
  children: ReactNode;
  /** Actions pinned to the bottom, such as Delete on the left and Save on the right. */
  footer?: ReactNode;
  /** Focused on close when the element that opened the drawer is gone. */
  returnFocusTo?: RefObject<HTMLElement | null>;
}

/**
 * A panel from the right edge (04-library-drawer.html). Focus moves to the close button, stays in
 * the drawer, and returns to what opened it on close; Escape closes it.
 */
export function Drawer({
  open,
  onOpenChange,
  title,
  description,
  meta,
  children,
  footer,
  returnFocusTo,
}: DrawerProps) {
  const closeRef = useRef<HTMLButtonElement>(null);
  const onCloseAutoFocus = useReturnFocus(open, returnFocusTo);

  return (
    <DialogPrimitive.Root open={open} onOpenChange={onOpenChange}>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className="fixed inset-0 z-40 bg-foreground/35" />
        <DialogPrimitive.Content
          className="fixed top-0 right-0 bottom-0 z-50 flex w-[min(520px,100%)] flex-col border-l bg-card shadow-[-12px_0_32px_rgba(21,23,28,0.12)] outline-none"
          onOpenAutoFocus={(event) => {
            event.preventDefault();
            closeRef.current?.focus();
          }}
          onCloseAutoFocus={onCloseAutoFocus}
          {...(description ? {} : { "aria-describedby": undefined })}
        >
          <div className="flex items-start justify-between gap-3 border-b px-5 py-[18px]">
            <div className="flex min-w-0 flex-col gap-1.5">
              <DialogPrimitive.Title className="text-lg font-semibold wrap-anywhere">
                {title}
              </DialogPrimitive.Title>
              {description && (
                <DialogPrimitive.Description className="text-sm text-muted-foreground">
                  {description}
                </DialogPrimitive.Description>
              )}
              {meta}
            </div>
            <DialogPrimitive.Close
              ref={closeRef}
              aria-label="Close"
              className="inline-flex size-9 flex-none items-center justify-center rounded-lg border border-input bg-card hover:bg-muted focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
            >
              <X className="size-4" aria-hidden="true" />
            </DialogPrimitive.Close>
          </div>
          <div className="flex flex-1 flex-col gap-[18px] overflow-auto px-5 py-[18px]">
            {children}
          </div>
          {footer && (
            <div className="flex justify-between gap-2 border-t px-5 py-3.5">{footer}</div>
          )}
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  );
}
