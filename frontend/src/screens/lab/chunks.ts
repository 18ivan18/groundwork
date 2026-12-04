// The chunk viewer's logic: what text a chunk shares with its neighbours, and its labels.
import type { LabChunk, LabChunkStats } from "@/api/types";

export interface Segment {
  text: string;
  /** Shared with the chunk before or after it (window overlap). */
  overlap: boolean;
}

/**
 * A chunk's text split into the parts it shares with its neighbours and the rest. Offsets only
 * say which characters are shared when the text is exactly the document's characters, so a chunk
 * whose text length differs from its range is shown unshaded.
 */
export function chunkSegments(chunks: LabChunk[], position: number): Segment[] {
  const chunk = chunks[position];
  const length = chunk.text.length;
  if (length !== chunk.char_end - chunk.char_start) return [{ text: chunk.text, overlap: false }];

  const clamp = (value: number) => Math.min(length, Math.max(0, value));
  const previous = chunks[position - 1];
  const next = chunks[position + 1];
  const lead = previous ? clamp(previous.char_end - chunk.char_start) : 0;
  const trail = next ? clamp(chunk.char_end - next.char_start) : 0;
  const plainEnd = Math.max(lead, length - trail);

  const segments: Segment[] = [
    { text: chunk.text.slice(0, lead), overlap: true },
    { text: chunk.text.slice(lead, plainEnd), overlap: false },
    { text: chunk.text.slice(plainEnd), overlap: true },
  ];
  return segments.filter((segment) => segment.text);
}

/** "#4 · Escalation › Paging the secondary". */
export function chunkHeading(chunk: LabChunk): string {
  const section = chunk.section_path.join(" › ");
  return section ? `#${chunk.ordinal} · ${section}` : `#${chunk.ordinal}`;
}

/** "212 tokens · cut at distance 0.41". */
export function chunkMeta(chunk: LabChunk): string {
  const parts = [chunk.token_count === null ? null : `${chunk.token_count} tokens`];
  if (chunk.cut_distance !== null) parts.push(`cut at distance ${chunk.cut_distance.toFixed(2)}`);
  return parts.filter(Boolean).join(" · ");
}

/** "19 chunks · avg 241 tokens · min 64 · max 320". */
export function statsLine(stats: LabChunkStats): string {
  const parts = [`${stats.count} chunk${stats.count === 1 ? "" : "s"}`];
  if (stats.avg_tokens !== null) parts.push(`avg ${Math.round(stats.avg_tokens)} tokens`);
  if (stats.min_tokens !== null) parts.push(`min ${stats.min_tokens}`);
  if (stats.max_tokens !== null) parts.push(`max ${stats.max_tokens}`);
  return parts.join(" · ");
}
