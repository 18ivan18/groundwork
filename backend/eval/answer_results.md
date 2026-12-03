# Answer evaluation

Corpora version: `corpora-v1`.

Run `2026-12-03-answer-4`: model `openai/gpt-oss-120b` (groq), embedder `BAAI/bge-small-en-v1.5`, top_k 6, min_relevance 0.58, chunk_tokens 400, index of 4800 chunks, commit `b0e5af3`. Raw answers: `eval/answer_runs/2026-12-03-answer-4.jsonl`.

**Correct** means the answer states every expected fact of the question. **Evidence cited** means a cited passage from the filing the question names contains its evidence. **Cited only the other filing** counts answers whose sources from that company all come from its other generation of filings. The figure check (task 3) is not available yet.

## Answerable questions

| Questions | Answered | Correct | Evidence cited | Cited only the other filing | Refused: gate / model / no citations | Errors | Not asked |
|---|---|---|---|---|---|---|---|
| sec-10k · HTM (24) | 22/24 | 21/24 | 20/24 | 0/24 | 0 / 2 / 0 | 0 | 0 |
| sec-10k · TXT (21) | 19/21 | 18/21 | 17/21 | 0/21 | 0 / 2 / 0 | 0 | 0 |

## Unanswerable questions

| Questions | Refused | By the gate | By the model | No valid citations | Answered | Errors | Not asked |
|---|---|---|---|---|---|---|---|
| Off-topic (3) | 3/3 | 3 | 0 | 0 | 0 | 0 | 0 |
| In-domain unanswerable (5) | 5/5 | 0 | 5 | 0 | 0 | 0 | 0 |

## Cost

- LLM calls: 50 (the gate answered 3 without one).
- Latency per question with an LLM call: median 1470 ms, 95th percentile 2553 ms.
- Tokens: 129,776 in, 12,003 out.
- Cost at the prices in conf/models.yaml: $0.0551 for 50 calls, $0.00110 per answer.

## Per question

| Question | Set | Outcome | Correct | Evidence cited | Cited filings | Missing facts | ms | Tokens |
|---|---|---|---|---|---|---|---|---|
| a21 | sec-10k · HTM (24) | answered | yes | yes | AAPL 2026-09-26 | — | 1230 | 2,789 |
| a22 | sec-10k · HTM (24) | answered | yes | yes | AAPL 2026-09-26 | — | 1723 | 2,960 |
| a23 | sec-10k · HTM (24) | answered | yes | yes | AAPL 2026-09-26 | — | 1370 | 2,854 |
| a24 | sec-10k · HTM (24) | answered | yes | yes | AAPL 2026-09-26 | — | 1149 | 2,458 |
| a25 | sec-10k · HTM (24) | answered | yes | yes | AAPL 2026-09-26 | — | 1762 | 2,908 |
| a26 | sec-10k · HTM (24) | answered | yes | yes | AAPL 2026-09-26 | — | 1858 | 2,820 |
| a27 | sec-10k · HTM (24) | answered | yes | yes | AAPL 2026-09-26, AAPL 2000-09-30 | — | 1326 | 2,592 |
| a28 | sec-10k · HTM (24) | answered | yes | yes | AAPL 2026-09-26 | — | 1769 | 2,932 |
| m21 | sec-10k · HTM (24) | refused (model) | **no** | **no** | — | `223,000` | 1311 | 2,843 |
| m22 | sec-10k · HTM (24) | answered | yes | yes | MSFT 2026-06-30 | — | 2552 | 2,849 |
| m23 | sec-10k · HTM (24) | answered | yes | yes | MSFT 2026-06-30 | — | 1215 | 2,927 |
| m24 | sec-10k · HTM (24) | answered | yes | yes | MSFT 2026-06-30 | — | 1282 | 2,497 |
| m25 | sec-10k · HTM (24) | refused (model) | **no** | **no** | — | `133,749\|133\.7\d* ?billion` | 1140 | 2,537 |
| m26 | sec-10k · HTM (24) | answered | yes | yes | MSFT 2026-06-30 | — | 1163 | 2,787 |
| m27 | sec-10k · HTM (24) | answered | yes | yes | MSFT 2026-06-30 | — | 1436 | 2,614 |
| m28 | sec-10k · HTM (24) | answered | yes | **no** | MSFT 2026-06-30 | — | 1841 | 2,988 |
| n21 | sec-10k · HTM (24) | answered | yes | yes | NVDA 2026-01-25 | — | 1389 | 2,634 |
| n22 | sec-10k · HTM (24) | answered | yes | yes | NVDA 2026-01-25 | — | 1282 | 2,867 |
| n23 | sec-10k · HTM (24) | answered | yes | yes | NVDA 2026-01-25 | — | 1681 | 3,055 |
| n24 | sec-10k · HTM (24) | answered | **no** | **no** | NVDA 2001-01-28, NVDA 2026-01-25 | `22 ?(?:%\|percent)`, `14 ?(?:%\|percent)` | 1701 | 2,744 |
| n25 | sec-10k · HTM (24) | answered | yes | yes | NVDA 2026-01-25, NVDA 2001-01-28 | — | 1822 | 2,890 |
| n26 | sec-10k · HTM (24) | answered | yes | yes | NVDA 2026-01-25 | — | 1534 | 3,165 |
| n27 | sec-10k · HTM (24) | answered | yes | yes | NVDA 2026-01-25 | — | 1350 | 2,854 |
| n28 | sec-10k · HTM (24) | answered | yes | yes | NVDA 2026-01-25 | — | 1254 | 2,745 |
| a01 | sec-10k · TXT (21) | refused (model) | **no** | **no** | — | `8,568` | 1415 | 2,604 |
| a02 | sec-10k · TXT (21) | answered | yes | yes | AAPL 2000-09-30 | — | 1658 | 2,688 |
| a03 | sec-10k · TXT (21) | answered | yes | yes | AAPL 2000-09-30 | — | 2097 | 2,796 |
| a04 | sec-10k · TXT (21) | answered | yes | yes | AAPL 2000-09-30, AAPL 2026-09-26 | — | 1937 | 2,836 |
| a05 | sec-10k · TXT (21) | answered | yes | yes | AAPL 2000-09-30 | — | 2318 | 3,087 |
| a06 | sec-10k · TXT (21) | answered | yes | yes | AAPL 2000-09-30 | — | 2018 | 2,995 |
| a07 | sec-10k · TXT (21) | answered | yes | **no** | AAPL 2000-09-30 | — | 1425 | 2,321 |
| a08 | sec-10k · TXT (21) | answered | yes | yes | AAPL 2000-09-30 | — | 2804 | 3,053 |
| m01 | sec-10k · TXT (21) | answered | yes | yes | MSFT 2026-06-30, MSFT 2001-06-30 | — | 2148 | 2,838 |
| m02 | sec-10k · TXT (21) | answered | yes | yes | MSFT 2001-06-30 | — | 1754 | 3,321 |
| m03 | sec-10k · TXT (21) | answered | yes | yes | MSFT 2001-06-30 | — | 72718 | 3,250 |
| m04 | sec-10k · TXT (21) | answered | **no** | yes | MSFT 2026-06-30, MSFT 2001-06-30 | `has not paid cash dividends\|not paid any cash dividends\|no cash dividends\|never paid` | 1988 | 2,981 |
| m05 | sec-10k · TXT (21) | answered | yes | yes | MSFT 2001-06-30 | — | 2325 | 3,744 |
| m06 | sec-10k · TXT (21) | answered | yes | yes | MSFT 2001-06-30 | — | 1416 | 2,934 |
| m07 | sec-10k · TXT (21) | answered | yes | yes | MSFT 2001-06-30 | — | 1275 | 2,317 |
| n01 | sec-10k · TXT (21) | answered | yes | yes | NVDA 2001-01-28 | — | 1211 | 2,881 |
| n02 | sec-10k · TXT (21) | answered | yes | yes | NVDA 2001-01-28 | — | 1586 | 2,775 |
| n03 | sec-10k · TXT (21) | answered | yes | yes | NVDA 2001-01-28 | — | 1503 | 2,938 |
| n04 | sec-10k · TXT (21) | refused (model) | **no** | **no** | — | `3dfx` | 1262 | 2,864 |
| n05 | sec-10k · TXT (21) | answered | yes | yes | NVDA 2001-01-28 | — | 1895 | 2,888 |
| n06 | sec-10k · TXT (21) | answered | yes | **no** | NVDA 2001-01-28 | — | 2553 | 3,155 |
| u01 | Off-topic (3) | refused (gate) | — | — | — | — | 532 | — |
| u02 | Off-topic (3) | refused (gate) | — | — | — | — | 509 | — |
| u03 | Off-topic (3) | refused (gate) | — | — | — | — | 496 | — |
| u04 | In-domain unanswerable (5) | refused (model) | — | — | — | — | 1020 | 2,436 |
| u08 | In-domain unanswerable (5) | refused (model) | — | — | — | — | 972 | 2,991 |
| u09 | In-domain unanswerable (5) | refused (model) | — | — | — | — | 1021 | 2,775 |
| u10 | In-domain unanswerable (5) | refused (model) | — | — | — | — | 1148 | 2,445 |
| u11 | In-domain unanswerable (5) | refused (model) | — | — | — | — | 1049 | 2,557 |

## Answers

**a21.** How many full-time equivalent employees did Apple have at the end of fiscal 2026?

> Apple had approximately 167,000 full‑time equivalent employees as of September 26, 2026, the end of its fiscal 2026 year[1].

**a22.** What were Apple's total net sales in fiscal 2026?

> Apple’s 2026 Form 10‑K (dated September 26 2026) reports total net sales of $478,834 million for fiscal 2026[1][2].

**a23.** How much revenue did Apple earn from the iPhone in 2026?

> Apple earned $254,098 million in iPhone revenue in 2026, according to its 2026 Form 10‑K filed on September 26, 2026[1][2].

**a24.** What was Apple's effective tax rate in 2026?

> Apple’s effective tax rate for 2026 was 17.0% [1][2]. The company noted that this rate was higher than in 2025, primarily because of a higher effective tax rate on foreign earnings and other foreign‑currency related impacts [1].

**a25.** How many of its own shares did Apple buy back in 2026, and for how much?

> Apple repurchased about 297 million of its own shares in 2026, spending roughly $85.8 billion on the buy‑back [1][2].

**a26.** Where are Apple's manufacturing partners located?

> Apple’s manufacturing partners are concentrated in Asia, with the majority located in China mainland, India, Japan, South Korea, Taiwan and Vietnam, and the company also sources components and assembles products through partners in the United States and other regions such as Europe. [1][2][3]

**a27.** How many shareholders of record did Apple have?

> As of October 23 2026, Apple had 21,458 shareholders of record [1]. Earlier, as of December 1 2000, the company reported 24,998 shareholders of record [2].

**a28.** How much did Apple's net sales in Greater China grow in 2026?

> Apple’s Greater China net sales rose 28% in 2026 compared with 2025[1].

**m21.** How many people did Microsoft employ at the end of fiscal 2026?

> *Refused (model).*

**m22.** How fast did Microsoft's Azure revenue grow in fiscal 2026?

> Microsoft’s Azure (combined with other cloud services) revenue grew 41% in fiscal 2026[1].

**m23.** What was Microsoft Cloud revenue in fiscal 2026?

> Microsoft Cloud revenue in fiscal 2026 was $214.4 billion, as reported in the company’s 2026 Form 10‑K and highlighted in the management discussion of that filing[1][2].

**m24.** What was Microsoft's effective tax rate for fiscal 2026?

> Microsoft’s effective tax rate for fiscal 2026 was 19% according to its Form 10‑K filed on June 30 2026. The same filing notes that the rate was 18% in fiscal 2025, indicating a one‑percentage‑point increase year over year [1].

**m25.** What was Microsoft's net income in fiscal 2026?

> *Refused (model).*

**m26.** How much did Microsoft pay for Activision Blizzard?

> Microsoft completed its acquisition of Activision Blizzard on October 13, 2023 for a total purchase price of $75.4 billion, consisting primarily of cash[1][2].

**m27.** How many registered holders of Microsoft common stock were there in 2026?

> There were 74,199 registered holders of record of Microsoft’s common stock on July 23, 2026[1].

**m28.** What cash dividends per share did Microsoft declare in fiscal 2026?

> Microsoft’s cash dividend declared for fiscal 2026 was $0.91 per share. The dividend per‑share amount of $0.91 appears for each of the four FY 2026 payments listed (September 15 2025, December 2 2025, March 10 2026 and June 10 2026) and is confirmed by the June 10 2026 declaration entry[1][2].

**n21.** How many employees did NVIDIA have at the end of fiscal 2026?

> NVIDIA reported that, as of the end of fiscal year 2026, it employed approximately 42,000 people across 38 countries[1].

**n22.** What was NVIDIA's revenue for fiscal year 2026?

> NVIDIA reported revenue of $215.9 billion for fiscal year 2026[1][2].

**n23.** How much revenue did NVIDIA's Data Center market generate in fiscal 2026?

> In fiscal year 2026, NVIDIA reported Data Center revenue of $193,737 million. This amount is shown in the “Revenue by End Market” table for the year ended Jan 25, 2026[1].

**n24.** How dependent is NVIDIA on a few large customers?

> NVIDIA’s revenue has long been concentrated in a small number of large customers; in fiscal 2001 its two biggest customers together accounted for roughly 36 % of total revenue, with Edom alone providing 25 % and Celestica 11 % [1]. The company has repeatedly noted that it depends on a limited set of customers, describing its sales as “highly concentrated” and indicating that a few customers can represent 10 % or more of its revenue [2][3]. This ongoing reliance on a few major buyers suggests that NVIDIA remains significantly dependent on a handful of large customers.

**n25.** Which foundries produce NVIDIA's semiconductor wafers?

> NVIDIA’s semiconductor wafers are produced by Taiwan Semiconductor Manufacturing Company Limited (TSMC) and Samsung Electronics Co., Ltd. According to its 2026 filing, the company utilizes foundries such as TSMC and Samsung for wafer production [1]. Earlier filings from 2001 also state that NVIDIA relied on TSMC as its primary wafer manufacturer [2][3].

**n26.** How many shares did NVIDIA repurchase in fiscal 2026?

> NVIDIA repurchased 282 million shares of its common stock in fiscal 2026[1][2][3][4].

**n27.** How much did NVIDIA spend on research and development in fiscal 2026?

> In fiscal year 2026 NVIDIA recorded research and development expenses of $18,497 million, as shown in the operating‑expenses table for the year ended January 25, 2026[1].

**n28.** What did the acquisition of Mellanox add to NVIDIA's business?

> NVIDIA’s 2020 acquisition of Mellanox broadened the company’s product portfolio to include networking technology, which allowed its platforms to scale to data‑center size and gave rise to a new class of processors called data processing units (DPUs)[1].

**a01.** How many people worked at Apple at the end of fiscal 2000?

> *Refused (model).*

**a02.** What were Apple's total net sales in fiscal 2000?

> Apple’s total net sales for fiscal 2000 were $7.983 billion (shown as $7,983 million)[1][2][3].

**a03.** How much did Apple spend on research and development in 2000?

> Apple spent $380 million on research and development in 2000. This amount is reported in the 2000 Form 10‑K where R&D expenditures were $380 million for that year [1][2].

**a04.** What happens to Apple if a key component only available from one vendor is delayed?

> If a key component that Apple obtains from a single or limited source is delayed, the company’s ability to ship related products in the desired quantities and on schedule could be adversely affected, which may in turn harm its business and financial performance, including its operating results and financial condition. The severity of the impact depends on how long it takes Apple to obtain sufficient quantities from the original supplier or, if possible, to identify and obtain sufficient quantities from an alternative source [1][2][3][4].

**a05.** What is the technical foundation of Apple's next operating system?

> Apple’s next client operating system, Mac OS X, will be built on an open‑source UNIX‑based foundation [1]. The UNIX foundation incorporates the Mach microkernel and the BSD 4.4 operating system as core components [2].

**a06.** What special bonus did Steve Jobs receive for serving as interim CEO?

> Steve Jobs was given a special executive bonus for serving as interim chief executive officer in the form of an aircraft, specifically a Gulfstream V. The plane had a total cost to Apple of approximately $90 million[1][2]

**a07.** What was Apple's effective tax rate for 2000?

> Apple’s effective tax rate for the year 2000 was 28% [1][2].

**a08.** Which internet service provider did Apple partner with to offer access to Macintosh users?

> Apple partnered with EarthLink Network Inc. (EarthLink) to provide ISP service to Macintosh users[1][2]

**m01.** How many employees did Microsoft have?

> As of June 30 2026, Microsoft employed approximately 223,000 people on a full‑time basis[1]. As of June 30 2001, the company employed approximately 47,600 people on a full‑time basis[2].

**m02.** How much did Microsoft spend on research and development in 2001?

> Microsoft spent about $4.38 billion on research and development in fiscal 2001, which represented roughly 17.3 % of its revenue that year [1]. The financial statements also list the reported R&D expense for 2001 as $4,379 million, confirming the same amount [2].

**m03.** What is the status of the US government's antitrust case against Microsoft?

> The antitrust case filed by the U.S. Department of Justice and state attorneys general remains unresolved; the District Court’s 2000 judgment ordering Microsoft’s breakup was stayed, and on June 28 2001 the Court of Appeals vacated that judgment, affirmed some Section 2 findings, and remanded the case for a new trial on one Section 1 claim[1].  On September 6 2001 the plaintiffs said they would no longer seek a breakup and would pursue conduct remedies instead, and they would not retry the remaining Section 1 claim[1].  Microsoft has petitioned the Supreme Court for a writ of certiorari regarding the appellate ruling (filed August 7 2001) and the DOJ and state attorneys general continue to request information in ongoing investigations[1].

**m04.** Does Microsoft return cash to shareholders through dividends?

> Yes, Microsoft returns cash to shareholders through dividends. In its 2026 filing the company said its Board declared cash dividends of $27.0 billion for fiscal 2026 and $24.7 billion for fiscal 2025 and that it intends to continue returning capital to shareholders in the form of dividends [1]. Earlier, the 2001 filing noted that Microsoft had not paid cash dividends on its common stock at that time [2].

**m05.** How much revenue came from Desktop Applications at Microsoft?

> In fiscal 2001 Microsoft reported Desktop Applications revenue of $9.54 billion [1] and, in the segment table, $9,580 million [2]. The same line item was $7.77 billion in 1999 and $9.30 billion in 2000 according to the MD&A discussion [1]. The segment table shows $7,590 million for 1999 and $9,013 million for 2000 [2].

**m06.** When is Windows XP expected to reach customers?

> Microsoft indicated in its 2001 filing that Windows XP, the next major version of the operating system, was scheduled for widespread availability in October 2001[1].

**m07.** How many registered shareholders did Microsoft have?

> Microsoft had 112,001 registered shareholders of record on July 31, 2001[1].

**n01.** Who are NVIDIA's largest customers?

> In fiscal 2001 NVIDIA’s two largest customers were Edom, which accounted for about 25% of the company’s revenue, and Celestica, which contributed roughly 11% of revenue, together representing approximately 36% of total revenues for that year[1][2].

**n02.** Which foundry manufactures NVIDIA's chips?

> NVIDIA’s graphics processors are fabricated by TSMC, as stated in the 2001 filing [1].

**n03.** How much money did Microsoft prepay NVIDIA for the game console chips?

> Microsoft prepaid NVIDIA about $200 million as an advance against graphics chip purchases for the Xbox console [1][2][3][4][5].

**n04.** What did NVIDIA buy from its former graphics rival?

> *Refused (model).*

**n05.** How many engineers did NVIDIA employ in research and development?

> NVIDIA had 458 full‑time employees engaged in research and development as of January 28, 2001, up from 214 employees on January 30, 2000[1][2].

**n06.** What interest rate do NVIDIA's convertible notes pay?

> NVIDIA’s convertible subordinated notes accrue interest at a fixed rate of 4 ¾ percent per annum, payable semi‑annually. This rate is stated in the 2001 filing describing the notes sold in October 2000 [1] and is reiterated in the same year’s market‑risk disclosure that the notes have a fixed 4 ¾ percent rate [2].

**u01.** What was the weather like in Paris last summer?

> *Refused (gate).*

**u02.** What is a good recipe for chocolate cake?

> *Refused (gate).*

**u03.** Who won the football World Cup in 2018?

> *Refused (gate).*

**u04.** How many retail stores does Apple operate?

> *Refused (model).*

**u08.** What was Tesla's revenue last year?

> *Refused (model).*

**u09.** How many Xbox Series X consoles did Microsoft sell in fiscal 2026?

> *Refused (model).*

**u10.** How many daily active users does Microsoft Teams have?

> *Refused (model).*

**u11.** How many apps are available on Apple's App Store?

> *Refused (model).*
