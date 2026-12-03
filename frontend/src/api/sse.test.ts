import { describe, expect, it } from "vitest";

import { SseParser } from "./sse";

function parseAll(chunks: string[]) {
  const parser = new SseParser();
  const messages = chunks.flatMap((chunk) => parser.push(chunk));
  return [...messages, ...parser.end()];
}

describe("SseParser", () => {
  it("reads one event with its name and data", () => {
    expect(parseAll(['event: token\ndata: {"text":"Hi"}\n\n'])).toEqual([
      { event: "token", data: '{"text":"Hi"}' },
    ]);
  });

  it("reads several events from one chunk", () => {
    const chunk = 'event: token\ndata: {"text":"a"}\n\nevent: token\ndata: {"text":"b"}\n\n';
    expect(parseAll([chunk]).map((message) => message.data)).toEqual([
      '{"text":"a"}',
      '{"text":"b"}',
    ]);
  });

  it("joins an event split across chunks, even inside a field name or a line ending", () => {
    const text = 'event: answer\r\ndata: {"answer":"€150"}\r\n\r\nevent: done\r\ndata: {}\r\n\r\n';
    // Every split point, so no boundary is missed.
    for (let cut = 1; cut < text.length; cut++) {
      expect(parseAll([text.slice(0, cut), text.slice(cut)])).toEqual([
        { event: "answer", data: '{"answer":"€150"}' },
        { event: "done", data: "{}" },
      ]);
    }
  });

  it("reads one character at a time", () => {
    const text = 'event: rewrite\ndata: {"a":1}\n\n';
    expect(parseAll([...text])).toEqual([{ event: "rewrite", data: '{"a":1}' }]);
  });

  it("joins several data lines with newlines and ignores comments, ids and unknown fields", () => {
    const text = ": keep-alive\nid: 7\nretry: 100\nevent: x\ndata: one\ndata:two\nfoo: bar\n\n";
    expect(parseAll([text])).toEqual([{ event: "x", data: "one\ntwo" }]);
  });

  it("names an event without an event field 'message'", () => {
    expect(parseAll(["data: hi\n\n"])).toEqual([{ event: "message", data: "hi" }]);
  });

  it("skips a blank line with no data", () => {
    expect(parseAll(["\n\nevent: lonely\n\n"])).toEqual([]);
  });

  it("drops an unfinished event when the stream ends", () => {
    expect(parseAll(['event: token\ndata: {"text":"cut'])).toEqual([]);
  });
});
