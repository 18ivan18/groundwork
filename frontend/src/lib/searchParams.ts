// How search params look in the URL: plain `?collection=northwind&collection=books&page=2`,
// not TanStack Router's default JSON, so a shared link reads as it does in the mockups.
// Every value arrives as a string or a list of strings; route schemas coerce them.
import { z } from "zod";

export type RawSearch = Record<string, string | string[]>;

/** `?a=1&a=2&b=x` → `{ a: ["1", "2"], b: "x" }`. */
export function parseSearch(searchString: string): RawSearch {
  const params = new URLSearchParams(searchString);
  const result: RawSearch = {};
  for (const key of new Set(params.keys())) {
    const values = params.getAll(key);
    result[key] = values.length === 1 ? values[0] : values;
  }
  return result;
}

/** The reverse: lists repeat their key; undefined, null and empty lists are left out. */
export function stringifySearch(search: Record<string, unknown>): string {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(search)) {
    if (value === undefined || value === null) continue;
    const values: unknown[] = Array.isArray(value) ? value : [value];
    for (const item of values) params.append(key, String(item));
  }
  const text = params.toString();
  return text ? `?${text}` : "";
}

function toList(value: unknown): unknown[] {
  if (value === undefined || value === null || value === "") return [];
  return Array.isArray(value) ? value : [value];
}

/**
 * A list search param: one value or several, invalid ones dropped, duplicates removed.
 * Missing means an empty list.
 */
export function searchList<T extends z.ZodType>(item: T) {
  // optional(): zod 4 treats a missing key as absent unless the schema accepts undefined.
  return z
    .unknown()
    .optional()
    .transform((value) => {
      const valid = toList(value).flatMap((entry) => {
        const parsed = item.safeParse(entry);
        return parsed.success ? [parsed.data as z.output<T>] : [];
      });
      return [...new Set(valid)];
    });
}
