import { useQuery } from "@tanstack/react-query";
import { getRouteApi } from "@tanstack/react-router";
import { AlignLeft } from "lucide-react";
import { useId, useRef, type ReactNode, type RefObject } from "react";

import { getLabChunks, listLabDocuments } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import type { LabChunk, LabChunksResponse, LabDocument, LabIndex } from "@/api/types";
import { PageHeader } from "@/components/PageHeader";
import { CARD, EmptyState, ErrorBanner, LoadingLines } from "@/components/states";

import { chunkHeading, chunkMeta, chunkSegments, statsLine } from "./chunks";
import { hasChunks } from "./indexes";
import { CHIP, INPUT } from "./styles";
import { useLabIndexes } from "./useLabIndexes";

const route = getRouteApi("/lab/chunks");

type Side = "a" | "b";

function defaultPair(indexes: LabIndex[]): { a?: number; b?: number } {
  const viewable = indexes.filter(hasChunks);
  const a = viewable.find((index) => index.is_active) ?? viewable[0];
  const b = viewable.find((index) => index.id !== a?.id) ?? a;
  return { a: a?.id, b: b?.id };
}

function DocumentPicker({
  value,
  onChange,
}: {
  value: string | undefined;
  onChange: (documentId: string) => void;
}) {
  const id = useId();
  const documents = useQuery({
    queryKey: queryKeys.lab.documents(),
    queryFn: () => listLabDocuments(),
    staleTime: 60_000,
  });
  const byCollection = new Map<string, LabDocument[]>();
  for (const document of documents.data ?? []) {
    byCollection.set(document.collection, [...(byCollection.get(document.collection) ?? []), document]);
  }
  return (
    <div className="flex items-center gap-2">
      <label htmlFor={id} className="text-[13px] font-medium">
        Document
      </label>
      <select
        id={id}
        className={`${INPUT} w-[min(360px,70vw)]`}
        value={value ?? ""}
        onChange={(event) => event.target.value && onChange(event.target.value)}
      >
        <option value="" disabled>
          {documents.isPending ? "Loading documents…" : "Choose a document"}
        </option>
        {[...byCollection].map(([collection, items]) => (
          <optgroup key={collection} label={collection}>
            {items.map((document) => (
              <option key={document.id} value={document.id}>
                {document.title}
              </option>
            ))}
          </optgroup>
        ))}
      </select>
    </div>
  );
}

function ChunkCard({ chunks, position, odd }: { chunks: LabChunk[]; position: number; odd: boolean }) {
  const chunk = chunks[position];
  return (
    <div
      data-start={chunk.char_start}
      data-end={chunk.char_end}
      className={`mb-2 rounded-r-lg border-l-[3px] px-3 py-2 ${
        odd ? "border-l-[#7C8BC0] bg-[#FBFBFD]" : "border-l-primary bg-card"
      }`}
    >
      <div className="mb-1 flex justify-between gap-3 font-mono text-[11px] text-muted-foreground">
        <span>{chunkHeading(chunk)}</span>
        <span className="whitespace-nowrap">{chunkMeta(chunk)}</span>
      </div>
      {chunk.context && (
        <p
          aria-label={`Context for chunk ${chunk.ordinal} (indexed, not cited)`}
          title="Context: indexed with the chunk, never cited"
          className="mb-1.5 rounded-md bg-chip px-2 py-1.5 text-[12.5px] italic text-primary"
        >
          {chunk.context}
        </p>
      )}
      <p className="text-[13.5px] leading-[1.65] whitespace-pre-wrap">
        {chunkSegments(chunks, position).map((segment, index) =>
          segment.overlap ? (
            <mark
              key={index}
              title="Shared with the neighbouring chunk"
              className="rounded-sm bg-[#EEF0F4] text-inherit"
            >
              {segment.text}
            </mark>
          ) : (
            <span key={index}>{segment.text}</span>
          ),
        )}
      </p>
    </div>
  );
}

/** The first character shown at the top of a scrolled column. */
function topOffset(container: HTMLElement): number | null {
  const cards = container.querySelectorAll<HTMLElement>("[data-start]");
  for (const card of cards) {
    const bottom = card.offsetTop + card.offsetHeight;
    if (bottom <= container.scrollTop) continue;
    const start = Number(card.dataset.start);
    const end = Number(card.dataset.end);
    const fraction = Math.min(1, Math.max(0, (container.scrollTop - card.offsetTop) / (card.offsetHeight || 1)));
    return start + fraction * (end - start);
  }
  return null;
}

/** Scroll a column so the chunk holding `offset` is at the top, as far into it as `offset` is. */
function scrollToOffset(container: HTMLElement, offset: number) {
  const cards = [...container.querySelectorAll<HTMLElement>("[data-start]")];
  const card = cards.findLast((candidate) => Number(candidate.dataset.start) <= offset) ?? cards[0];
  if (!card) return;
  const start = Number(card.dataset.start);
  const end = Number(card.dataset.end);
  const fraction = end > start ? Math.min(1, (offset - start) / (end - start)) : 0;
  container.scrollTop = card.offsetTop + fraction * card.offsetHeight;
}

function ChunkColumn({
  view,
  indexSelect,
  scrollRef,
  onScroll,
}: {
  view: LabChunksResponse["indexes"][number];
  indexSelect: ReactNode;
  scrollRef: RefObject<HTMLDivElement | null>;
  onScroll: () => void;
}) {
  const headingId = useId();
  return (
    <section aria-labelledby={headingId} className="flex min-w-0 flex-col gap-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 id={headingId} className="font-mono text-sm font-semibold">
          {view.name}
        </h2>
        {indexSelect}
      </div>
      <span className={`${CHIP} self-start`}>{statsLine(view.stats)}</span>
      <div
        ref={scrollRef}
        onScroll={onScroll}
        className={`${CARD} relative max-h-[70vh] overflow-y-auto bg-muted/40 p-2`}
      >
        {view.chunks.length === 0 ? (
          <p className="p-2 text-sm text-muted-foreground">No chunks in this index.</p>
        ) : (
          view.chunks.map((chunk, position) => (
            <ChunkCard key={chunk.ordinal} chunks={view.chunks} position={position} odd={position % 2 === 1} />
          ))
        )}
      </div>
    </section>
  );
}

/** How two indexes split one document (docs/design/11-lab-chunks.html). */
export function ChunksPage() {
  const search = route.useSearch();
  const navigate = route.useNavigate();
  const indexes = useLabIndexes();
  const defaults = defaultPair(indexes.data ?? []);
  const a = search.a ?? defaults.a;
  const b = search.b ?? defaults.b;
  const ready = search.doc !== undefined && a !== undefined && b !== undefined;

  const chunks = useQuery({
    queryKey: queryKeys.lab.chunks(search.doc ?? "", [a ?? 0, b ?? 0]),
    queryFn: () => getLabChunks(search.doc ?? "", [a ?? 0, b ?? 0]),
    enabled: ready,
  });

  const columns = { a: useRef<HTMLDivElement>(null), b: useRef<HTMLDivElement>(null) };
  // The column being scrolled by the other one, whose next scroll event is ours, not the user's.
  const following = useRef<Side | null>(null);

  function scrolled(side: Side) {
    if (following.current === side) {
      following.current = null;
      return;
    }
    const source = columns[side].current;
    const other: Side = side === "a" ? "b" : "a";
    const target = columns[other].current;
    if (!source || !target) return;
    const offset = topOffset(source);
    if (offset === null) return;
    following.current = other;
    const before = target.scrollTop;
    scrollToOffset(target, offset);
    // No scroll event comes when nothing moved.
    if (target.scrollTop === before) following.current = null;
  }

  const select = (side: Side) => {
    const viewable = (indexes.data ?? []).filter(hasChunks);
    return (
      <select
        aria-label={side === "a" ? "Left index" : "Right index"}
        className={`${INPUT} w-auto`}
        value={String(side === "a" ? a : b)}
        onChange={(event) => void navigate({ search: { ...search, a, b, [side]: Number(event.target.value) } })}
      >
        {viewable.map((index) => (
          <option key={index.id} value={index.id}>
            {index.name}
          </option>
        ))}
      </select>
    );
  };

  let body: ReactNode;
  if (indexes.isError) {
    body = <ErrorBanner error={indexes.error} onRetry={() => void indexes.refetch()} />;
  } else if (search.doc === undefined) {
    body = (
      <EmptyState
        icon={<AlignLeft />}
        title="Pick a document"
        description="Its chunks from two indexes are shown side by side, aligned as you scroll."
      />
    );
  } else if (!ready || chunks.isPending) {
    body = <LoadingLines label="Loading chunks" />;
  } else if (chunks.isError) {
    body = <ErrorBanner error={chunks.error} onRetry={() => void chunks.refetch()} />;
  } else {
    const [left, right] = chunks.data.indexes;
    const { document } = chunks.data;
    body = (
      <>
        <p className="text-sm text-muted-foreground">
          {document.title} ({document.collection}) · {document.length.toLocaleString("en-US")} characters.
          Shaded text is shared with the neighbouring chunk; context in italics is indexed but never
          cited.
        </p>
        <div className="grid gap-4 lg:grid-cols-2">
          {left && (
            <ChunkColumn view={left} indexSelect={select("a")} scrollRef={columns.a} onScroll={() => scrolled("a")} />
          )}
          {right && (
            <ChunkColumn view={right} indexSelect={select("b")} scrollRef={columns.b} onScroll={() => scrolled("b")} />
          )}
        </div>
      </>
    );
  }

  return (
    <>
      <PageHeader
        title="Chunk viewer"
        description="How each strategy splits one document."
        actions={
          <DocumentPicker
            value={search.doc}
            onChange={(doc) => void navigate({ search: { ...search, doc, a, b } })}
          />
        }
      />
      {body}
    </>
  );
}
