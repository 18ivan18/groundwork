import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Trash2 } from "lucide-react";
import { useState } from "react";

import { deleteMemory, listMemories } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import type { UserMemory } from "@/api/types";
import { whenLabel } from "@/components/ApprovalCard";
import { ConfirmDialog } from "@/components/overlays";
import { PageHeader } from "@/components/PageHeader";
import { BUTTON, CARD, ErrorBanner } from "@/components/states";
import { LoadingLines } from "@/components/states/Loading";

/** The user's memories (17-settings.html). The rest of that screen comes with M12. */
export function SettingsPage() {
  return (
    <div className="flex flex-col gap-5">
      <PageHeader title="Settings" description="What the assistant keeps about you." />
      <Memories />
    </div>
  );
}

function Memories() {
  const queryClient = useQueryClient();
  const memories = useQuery({ queryKey: queryKeys.memories(), queryFn: listMemories });
  const [deleting, setDeleting] = useState<UserMemory | null>(null);
  const [failed, setFailed] = useState(false);

  async function remove(memory: UserMemory) {
    setFailed(false);
    try {
      await deleteMemory(memory.id);
    } catch (error) {
      setFailed(true);
      throw error;
    } finally {
      await queryClient.invalidateQueries({ queryKey: queryKeys.memories() });
    }
  }

  return (
    <section
      aria-labelledby="memories-title"
      className={`${CARD} flex max-w-[760px] flex-col gap-3 px-5 py-[18px]`}
    >
      <div>
        <h2 id="memories-title" className="text-base font-semibold">
          Memories
        </h2>
        <p className="text-[13px] text-muted-foreground">
          Things the assistant was asked to remember. Each came from a conversation and was approved
          by you. Ask it to remember something in the chat to add one.
        </p>
      </div>
      {memories.isPending && <LoadingLines lines={2} label="Loading memories" />}
      {memories.isError && (
        <ErrorBanner error={memories.error} onRetry={() => void memories.refetch()} />
      )}
      {memories.data?.length === 0 && <p className="text-sm">Nothing is remembered.</p>}
      {memories.data && memories.data.length > 0 && (
        <ul aria-label="Memories" className="flex flex-col divide-y">
          {memories.data.map((memory) => (
            <li key={memory.id} className="flex items-center justify-between gap-3 py-2.5">
              <span className="min-w-0">
                <span className="block text-sm">{memory.content}</span>
                <span className="text-[13px] text-muted-foreground">
                  {memory.conversation_title && `from “${memory.conversation_title}” · `}
                  {whenLabel(memory.created_at)}
                </span>
              </span>
              <button
                type="button"
                className={BUTTON}
                aria-label={`Delete memory: ${memory.content}`}
                onClick={() => {
                  setFailed(false);
                  setDeleting(memory);
                }}
              >
                <Trash2 aria-hidden="true" className="size-3.5" />
              </button>
            </li>
          ))}
        </ul>
      )}
      <ConfirmDialog
        open={deleting !== null}
        onOpenChange={(open) => !open && setDeleting(null)}
        title="Delete this memory?"
        description="The assistant's next answer no longer knows it. This can't be undone."
        confirmLabel="Delete memory"
        onConfirm={() => deleting && remove(deleting)}
      >
        <p className="rounded-lg bg-muted px-3 py-2 text-sm">{deleting?.content}</p>
        {failed && (
          <p role="alert" className="text-sm text-error-fg">
            It could not be deleted. Try again.
          </p>
        )}
      </ConfirmDialog>
    </section>
  );
}
