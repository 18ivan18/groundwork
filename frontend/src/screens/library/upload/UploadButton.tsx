import { Upload } from "lucide-react";
import { useState } from "react";

import { PRIMARY_BUTTON } from "@/components/states";

import { UploadDialog } from "./UploadDialog";

/** The Library header's primary action: opens the upload dialog, and focus returns here after. */
export function UploadButton() {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button
        type="button"
        aria-haspopup="dialog"
        onClick={() => setOpen(true)}
        className={PRIMARY_BUTTON}
      >
        <Upload aria-hidden="true" className="size-4" />
        Upload documents
      </button>
      <UploadDialog open={open} onOpenChange={setOpen} />
    </>
  );
}
