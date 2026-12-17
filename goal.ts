/**
 * /goal <condition> — a port of Claude Code's `/goal` for pi.
 *
 * Sets ONE session-scoped goal. From then on the agent keeps working turn
 * after turn: after every turn in which the agent did not use a tool (the
 * run-ending turn), a tool-less side-agent evaluator judges the conversation
 * against the condition and returns a strict JSON verdict
 * `{verdict: "not_met"|"met"|"impossible", reason}`.
 *
 *  - not_met    → the evaluator's reason is fed back as guidance and exactly
 *                 one more turn is queued (sendUserMessage, followUp).
 *  - met        → terminal: state cleared once, entry appended, notified.
 *  - impossible → terminal: same, with the reason.
 *  - evaluator error (malformed JSON / model error) → retried once, then a
 *                 visible error and `⏸`; the goal stays set and your next
 *                 message retries. A verdict is never guessed.
 *  - stall      → STALL_TURNS consecutive tool-less turns: the loop stops
 *                 continuing, `⏸` is notified, the goal stays set.
 *
 * Design notes (verified against the runner source):
 *  - `turn_end` is the hook: it is the only event carrying `turnIndex` and
 *    `toolResults` (turn counting + stall detection). It fires inside the
 *    agent loop's `finishTurn`, so the handler is awaited before the run
 *    settles — the verdict is always known before the turn ends.
 *  - Evaluation happens only on run-ending turns (`toolResults` empty).
 *    Intermediate tool-call turns reset the stall streak and are not judged.
 *  - Continuation uses `pi.sendUserMessage(guidance, {deliverAs:"followUp"})`
 *    from inside the turn_end handler; the queued follow-up is drained by the
 *    agent loop, so the next turn runs in the same agent run.
 *  - The evaluator is a bare `Agent` (pi-agent-core) with NO tools, fed the
 *    condition and a serialized transcript only.
 *    Its spend is recorded with `pi.appendUsage({kind:"subagent", …})`.
 *  - Evaluator model: the session's current model, which is known to be
 *    reachable. "Cheapest available" is only the fallback: free local models
 *    are listed even when their server is down. `PI_GOAL_MODEL`
 *    (`provider/modelId` or a bare model id) overrides; an unmatched
 *    override falls back to the default.
 *  - In-memory state is authoritative; `appendEntry("goal", …)` entries are
 *    the persistence layer. `session_start` with reason "resume"/"fork", or
 *    "startup" on an existing session (`pi --session`, `pi -c`), rehydrates an
 *    active goal with fresh counters; "new"/"reload" clears it. Print/json
 *    startups do not restore, so a one-off `pi -c -p` never chases a goal.
 *  - Print/json mode: `ui.notify` is a no-op there, so the terminal verdict
 *    goes to stdout (text) or via the entry event (json) instead. Also,
 *    `session.prompt("/goal …")` resolves as soon as the command handler
 *    returns, and print mode disposes the runtime right after — which would
 *    kill the just-started run mid-turn. So in print/json modes the handler
 *    stays pending until the goal loop settles (terminal verdict, stall,
 *    evaluator error, abort, or clear/replace).
 *
 * Install: ln -sf "$PWD/goal.ts" ~/.pi/agent/extensions/ then /reload
 */

import { Agent, type AgentMessage } from "@earendil-works/pi-agent-core";
import type { ExtensionAPI, ExtensionCommandContext, ExtensionContext } from "@earendil-works/pi-coding-agent";
import type { Model, Usage } from "@earendil-works/pi-ai";
import { Text } from "@earendil-works/pi-tui";

const ENTRY_TYPE = "goal";
const STATUS_KEY = "goal";
/** Hard cap on the condition; longer input is rejected, never truncated. */
const MAX_CONDITION = 4000;
/** Consecutive tool-less turns before the loop pauses with ⏸. */
const STALL_TURNS = 2;
/** A single evaluator request may not hang the turn forever. */
const EVAL_TIMEOUT_MS = 3 * 60 * 1000;
/** Transcript cap handed to the evaluator (keeps the tail). */
const TRANSCRIPT_CAP = 80_000;
/** Per-message cap; the middle is elided so closing summaries survive. */
const MESSAGE_CAP = 4000;

type VerdictKind = "not_met" | "met" | "impossible";

interface Verdict {
	verdict: VerdictKind;
	reason: string;
}

/** Persisted shape of a "goal" entry (also what resume reads back). */
interface GoalEntryData {
	condition: string;
	status: "active" | "met" | "impossible" | "cleared";
	reason?: string;
	turns?: number;
	tokens?: number;
}

interface GoalState {
	condition: string;
	/** Bumped on every set/clear/terminal; async work checks it before acting. */
	epoch: number;
	/** "paused" = stalled; "failed" = evaluator error, retried on the next turn. */
	status: "active" | "paused" | "failed";
	turns: number;
	startedAt: number;
	/** Consecutive run-ending (tool-less) turns; reset by any tool use. */
	toolLessStreak: number;
	/** Cumulative evaluator token spend for this goal. */
	tokens: number;
	lastReason?: string;
	lastReasonModel?: string;
}

const EVAL_SYSTEM_PROMPT = [
	"You are the goal evaluator for an autonomous coding agent.",
	"You are given the session goal and the conversation transcript so far.",
	"Judge whether the goal condition is now satisfied, or cannot be satisfied.",
	"",
	"Respond with ONLY a JSON object, no prose, no code fences:",
	'{"verdict": "not_met" | "met" | "impossible", "reason": "<one or two sentences>"}',
	"",
	'- "met": the transcript shows concrete evidence the condition is satisfied. Evidence, not vibes.',
	'- "impossible": the goal cannot be met — missing prerequisite, contradictory requirement, or the same hard failure recurring with no way around it.',
	'- "not_met": work remains. The reason must state exactly what is still missing (the boundary), so it can guide the next turn.',
].join("\n");

// ---------------------------------------------------------------------------
// formatting helpers
// ---------------------------------------------------------------------------

function clip(text: string, max: number): string {
	return text.length <= max ? text : `${text.slice(0, Math.max(0, max - 1))}…`;
}

/** Keep the start and (mostly) the end: pass/fail summaries come last. */
function clipMiddle(text: string, max: number): string {
	if (text.length <= max) return text;
	const head = Math.floor(max / 4);
	const tail = max - head;
	return `${text.slice(0, head)}\n… [${text.length - max} chars elided] …\n${text.slice(-tail)}`;
}

/** `6m12s` under an hour, `1h05m` at or above. */
function fmtElapsed(ms: number): string {
	const total = Math.max(0, Math.floor(ms / 1000));
	const minutes = Math.floor(total / 60);
	const seconds = total % 60;
	if (minutes < 60) return `${minutes}m${String(seconds).padStart(2, "0")}s`;
	return `${Math.floor(minutes / 60)}h${String(minutes % 60).padStart(2, "0")}m`;
}

/** `~12k`-style token formatting — never raw counts. */
function fmtTokens(n: number): string {
	if (n <= 0) return "~0";
	if (n < 1000) return `~${n}`;
	return `~${Math.round(n / 1000)}k`;
}

function glyphFor(status: GoalState["status"] | "met" | "impossible"): string {
	return status === "paused" || status === "failed" ? "⏸" : status === "met" ? "✓" : status === "impossible" ? "✗" : "⏳";
}

function emptyUsage(): Usage {
	return {
		input: 0,
		output: 0,
		cacheRead: 0,
		cacheWrite: 0,
		totalTokens: 0,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
}

function addUsage(total: Usage, part: Usage | undefined): Usage {
	if (!part) return total;
	total.input += part.input ?? 0;
	total.output += part.output ?? 0;
	total.cacheRead += part.cacheRead ?? 0;
	total.cacheWrite += part.cacheWrite ?? 0;
	total.totalTokens += part.totalTokens ?? 0;
	if (part.cost) {
		total.cost.input += part.cost.input ?? 0;
		total.cost.output += part.cost.output ?? 0;
		total.cost.cacheRead += part.cost.cacheRead ?? 0;
		total.cost.cacheWrite += part.cost.cacheWrite ?? 0;
		total.cost.total += part.cost.total ?? 0;
	}
	return total;
}

function extractText(message: unknown): string {
	const content = (message as { content?: unknown })?.content;
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	return content
		.filter((block): block is { type: "text"; text: string } => (block as { type?: string })?.type === "text")
		.map((block) => block.text)
		.join("\n");
}

// ---------------------------------------------------------------------------
// transcript serialization for the evaluator
// ---------------------------------------------------------------------------

function blockText(content: unknown): string {
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	const parts: string[] = [];
	for (const block of content) {
		const b = block as { type?: string; text?: string; name?: string; arguments?: unknown };
		if (b?.type === "text" && typeof b.text === "string") parts.push(b.text);
		else if (b?.type === "toolCall") parts.push(`(tool call: ${b.name ?? "?"})`);
	}
	return parts.join("\n");
}

/** Serialize the session transcript (user/assistant/tool results) as plain text. */
function serializeTranscript(ctx: ExtensionContext, cap = TRANSCRIPT_CAP): string {
	const parts: string[] = [];
	let entries: unknown[] = [];
	try {
		entries = ctx.sessionManager.getEntries() as unknown[];
	} catch {
		entries = [];
	}
	for (const entry of entries) {
		const e = entry as { type?: string; message?: { role?: string; content?: unknown; isError?: boolean }; summary?: string };
		if (e?.type === "message" && e.message) {
			const role = e.message.role;
			if (role === "user") parts.push(`[user] ${clipMiddle(blockText(e.message.content), MESSAGE_CAP)}`);
			else if (role === "assistant") parts.push(`[assistant] ${clipMiddle(blockText(e.message.content), MESSAGE_CAP)}`);
			else if (role === "toolResult") {
				const text = clipMiddle(blockText(e.message.content), MESSAGE_CAP);
				parts.push(`[tool result${e.message.isError ? " (error)" : ""}] ${text}`);
			}
		} else if (e?.type === "compaction" && e.summary) {
			parts.push(`[compaction summary] ${clip(e.summary, 1000)}`);
		}
	}
	let out = parts.join("\n\n");
	if (out.length > cap) out = `... [earlier conversation truncated] ...\n\n${out.slice(-cap)}`;
	return out.trim() || "(empty conversation)";
}

// ---------------------------------------------------------------------------
// evaluator model selection
// ---------------------------------------------------------------------------

type AnyModel = Model<never> | { provider: string; id: string; name?: string; cost?: { input?: number; output?: number } };

function chatPool(ctx: ExtensionContext): AnyModel[] {
	try {
		const available = (ctx.modelRegistry.getAvailable?.() ?? []) as unknown[];
		return available.filter((m) => {
			const model = m as { cost?: unknown; contextWindow?: number; type?: string };
			// Chat models only: they carry catalog cost + a context window; drop
			// classifier/image/embedding entries defensively.
			return (
				typeof model.cost === "object" &&
				model.cost !== null &&
				typeof model.contextWindow === "number" &&
				model.contextWindow > 0 &&
				(model.type === undefined || model.type === "chat")
			);
		}) as AnyModel[];
	} catch {
		return [];
	}
}

/**
 * The session's current model, else the cheapest available one (lowest input
 * cost, tie-broken by output cost). `PI_GOAL_MODEL` overrides with `provider/modelId` or a bare model id;
 * an unmatched override falls back to the default.
 */
function pickEvaluatorModel(ctx: ExtensionContext): AnyModel | undefined {
	const env = process.env.PI_GOAL_MODEL?.trim();
	if (env) {
		const slash = env.lastIndexOf("/");
		if (slash > 0) {
			const found = ctx.modelRegistry.find?.(env.slice(0, slash), env.slice(slash + 1));
			if (found) return found as AnyModel;
		}
		const pool = chatPool(ctx);
		const byId = pool.find((m) => m.id === env);
		if (byId) return byId;
		const byQualified = pool.find((m) => `${m.provider}/${m.id}` === env);
		if (byQualified) return byQualified;
		// Unmatched override: fall through to the default rather than hard-failing.
	}
	if (ctx.model) return ctx.model as AnyModel;
	const pool = chatPool(ctx);
	if (pool.length === 0) return undefined;
	return [...pool].sort((a, b) => {
		const ai = a.cost?.input ?? Number.POSITIVE_INFINITY;
		const bi = b.cost?.input ?? Number.POSITIVE_INFINITY;
		if (ai !== bi) return ai - bi;
		return (a.cost?.output ?? Number.POSITIVE_INFINITY) - (b.cost?.output ?? Number.POSITIVE_INFINITY);
	})[0];
}

function modelLabel(model: AnyModel | undefined): string {
	return model ? `${model.provider}/${model.id}` : "evaluator";
}

// ---------------------------------------------------------------------------
// extension
// ---------------------------------------------------------------------------

export default function (pi: ExtensionAPI) {
	/** Authoritative in-memory goal. Entries are the persistence layer only. */
	let goal: GoalState | null = null;
	let goalEpoch = 0;
	/** Latest context seen, for status/notify from timers and event handlers. */
	let statusCtx: ExtensionContext | null = null;
	/** Terminal status text (✓ met / ✗ impossible): stays in the footer until the next goal or session event. */
	let terminalStatusText: string | null = null;
	let ticker: ReturnType<typeof setInterval> | null = null;
	/**
	 * Resolves when the current goal loop settles (terminal verdict, stall,
	 * evaluator error, abort, clear, or replacement). Print/json command
	 * handlers await it so the runtime is not disposed mid-run.
	 */
	let loopDone: (() => void) | null = null;
	let loopPromise: Promise<void> | null = null;
	/** Whether any turn_end has been observed for the current goal (watchdog guard). */
	let loopSawTurn = false;

	function armLoopWaiter(): Promise<void> {
		signalLoopSettled();
		loopSawTurn = false;
		loopPromise = new Promise<void>((resolve) => {
			loopDone = resolve;
		});
		return loopPromise;
	}

	function signalLoopSettled(): void {
		const done = loopDone;
		loopDone = null;
		loopPromise = null;
		done?.();
	}

	/**
	 * Wait for the goal loop to settle. A watchdog gives up if the run never
	 * started (no turn observed and the agent idle after a grace period), so
	 * a dead-on-arrival run cannot hang print mode forever.
	 */
	async function waitLoopSettled(ctx: ExtensionCommandContext): Promise<void> {
		const promise = loopPromise;
		if (!promise) return;
		const startedAt = Date.now();
		const watchdog = setInterval(() => {
			if (!loopSawTurn && Date.now() - startedAt > 20_000 && ctx.isIdle()) signalLoopSettled();
		}, 1000);
		try {
			await promise;
		} finally {
			clearInterval(watchdog);
		}
	}

	function notify(ctx: ExtensionContext | null, text: string, type: "info" | "warning" | "error" = "info"): void {
		try {
			ctx?.ui.notify(text, type);
		} catch {
			// no UI (print mode notify is a no-op; verdict printing is handled separately)
		}
	}

	/**
	 * Goal-level announcement (verdict, stall, evaluator failure): notify on
	 * TUI/RPC, and emit a plain line where notify is a no-op — stdout in print
	 * mode, stderr in json mode so the JSON event stream stays pure.
	 */
	function reportGoalLine(ctx: ExtensionContext, line: string, type: "info" | "warning" | "error" = "info"): void {
		notify(ctx, line, type);
		if (ctx.mode === "print" || ctx.mode === "json") {
			try {
				(ctx.mode === "print" ? process.stdout : process.stderr).write(`${line}\n`);
			} catch {
				// stream unavailable
			}
		}
	}

	function setStatusText(text: string | undefined): void {
		try {
			statusCtx?.ui.setStatus(STATUS_KEY, text);
		} catch {
			// stale ctx across reloads — the next session_start re-establishes it
		}
	}

	function statusLine(g: GoalState): string {
		return `goal: ${clip(g.condition, 60)} · turn ${g.turns} · ${fmtElapsed(Date.now() - g.startedAt)} · ${fmtTokens(g.tokens)} tok · ${glyphFor(g.status)}`;
	}

	function updateStatus(): void {
		if (!goal) {
			// A terminal verdict keeps its glyph in the footer until superseded.
			setStatusText(terminalStatusText ?? undefined);
			return;
		}
		terminalStatusText = null;
		setStatusText(statusLine(goal));
	}

	function startTicker(): void {
		stopTicker();
		ticker = setInterval(updateStatus, 1000);
		// Never hold the process open for the status line alone.
		;(ticker as { unref?: () => void } | null)?.unref?.();
	}

	function stopTicker(): void {
		if (ticker) {
			clearInterval(ticker);
			ticker = null;
		}
	}

	function appendGoalEntry(data: GoalEntryData): void {
		try {
			pi.appendEntry<GoalEntryData>(ENTRY_TYPE, data);
		} catch {
			// best effort — entries are persistence only, in-memory state rules
		}
	}

	// ---- session lifecycle -------------------------------------------------

	pi.on("session_start", (event, ctx) => {
		statusCtx = ctx;
		stopTicker();
		const interactive = ctx.mode !== "print" && ctx.mode !== "json";
		if (event.reason === "resume" || event.reason === "fork" || (event.reason === "startup" && interactive)) {
			// Rehydrate the most recent goal entry if it was still active.
			let entries: unknown[] = [];
			try {
				entries = ctx.sessionManager.getEntries() as unknown[];
			} catch {
				entries = [];
			}
			let data: GoalEntryData | undefined;
			for (let i = entries.length - 1; i >= 0; i--) {
				const entry = entries[i] as { type?: string; customType?: string; data?: GoalEntryData };
				if (entry?.type === "custom" && entry.customType === ENTRY_TYPE) {
					data = entry.data;
					break;
				}
			}
			if (data && data.status === "active" && typeof data.condition === "string" && data.condition) {
				goalEpoch++;
				goal = {
					condition: data.condition,
					epoch: goalEpoch,
					status: "active",
					turns: 0,
					startedAt: Date.now(),
					toolLessStreak: 0,
					tokens: 0,
				};
				notify(ctx, "goal restored; turn count/timer reset — send a message to continue", "info");
				startTicker();
				updateStatus();
				return;
			}
		}
		// "new" | "reload" — and any session with no active goal: fresh slate.
		goal = null;
		terminalStatusText = null;
		setStatusText(undefined);
	});

	pi.on("session_shutdown", (_event, ctx) => {
		stopTicker();
		goal = null;
		terminalStatusText = null;
		statusCtx = null;
		signalLoopSettled();
		try {
			ctx.ui.setStatus(STATUS_KEY, undefined);
		} catch {
			// already torn down
		}
	});

	// ---- the loop ----------------------------------------------------------

	pi.on("turn_end", async (event, ctx) => {
		const g = goal;
		if (!g || g.status === "paused") return; // paused or no goal: leave it alone
		if ((event as { outcome?: string }).outcome !== "completed") {
			// Aborted/error: the loop will not continue on its own; unblock any waiter.
			signalLoopSettled();
			return;
		}
		statusCtx = ctx;
		loopSawTurn = true;
		if (g.status === "failed") {
			// A new user-driven turn after an evaluator failure: try judging again.
			g.status = "active";
			g.toolLessStreak = 0;
		}
		g.turns++;
		const toolResults = (event as { toolResults?: unknown[] }).toolResults ?? [];
		if (toolResults.length > 0) {
			// The run continues with tools: not a stall candidate, not judged.
			g.toolLessStreak = 0;
			updateStatus();
			return;
		}
		// Run-ending turn: judge it.
		g.toolLessStreak++;
		await judgeAndReact(g, ctx);
		updateStatus();
	});

	async function judgeAndReact(g: GoalState, ctx: ExtensionContext): Promise<void> {
		const epoch = g.epoch;
		/** True while this goal is still the live one and still awaiting judgment. */
		const alive = () => goal === g && goal.epoch === epoch && goal.status === "active";

		const model = pickEvaluatorModel(ctx);
		let verdict: Verdict | null = null;
		let judgeError = "no evaluator model available";
		if (model) {
			try {
				// Requirement: retry once on failure, then fail visible — never guess.
				verdict = await runEvaluator(g, ctx, model).catch(() => runEvaluator(g, ctx, model));
			} catch (error) {
				verdict = null;
				judgeError = error instanceof Error ? error.message : String(error);
			}
		}

		if (!alive()) return; // cleared or replaced mid-judgment: drop the result on the floor

		if (!verdict) {
			g.status = "failed";
			g.lastReason = `evaluator failed — ${judgeError}`;
			g.lastReasonModel = modelLabel(model);
			reportGoalLine(
				ctx,
				`goal evaluator failed (${modelLabel(model)}) — ${clip(judgeError, 300)}; goal still set, your next message retries (/goal to inspect)`,
				"error",
			);
			updateStatus();
			signalLoopSettled();
			return;
		}

		g.lastReason = verdict.reason;
		g.lastReasonModel = modelLabel(model);

		if (verdict.verdict === "met" || verdict.verdict === "impossible") {
			finishGoal(g, verdict, ctx);
			return;
		}

		// not_met
		if (g.toolLessStreak >= STALL_TURNS) {
			g.status = "paused";
			reportGoalLine(
				ctx,
				`goal paused — ${g.toolLessStreak} turns without tool use; goal still set (/goal to inspect)`,
				"warning",
			);
			updateStatus();
			signalLoopSettled();
			return;
		}

		// Feed the boundary back as guidance and continue for exactly one more turn.
		// Queued as followUp from inside the turn_end handler: the agent loop
		// drains it, so the continuation runs in the same agent run.
		try {
			pi.sendUserMessage(buildGuidance(g, verdict, modelLabel(model)), { deliverAs: "followUp" });
		} catch {
			// queued-message race: the next user-driven turn will judge anyway
		}
	}

	function buildGuidance(g: GoalState, verdict: Verdict, modelLabelName: string): string {
		return [
			"[goal] The evaluator judged the goal NOT YET MET.",
			`Boundary: (${modelLabelName}) ${verdict.reason}`,
			"",
			`Keep working toward the goal: ${g.condition}`,
		].join("\n");
	}

	/** Terminal verdict: clear in-memory state exactly once, persist, announce. */
	function finishGoal(g: GoalState, verdict: Verdict, ctx: ExtensionContext): void {
		// Late-queued continuation guard: only the first terminal call acts.
		if (goal !== g || goal.epoch !== g.epoch) return;
		goal = null;
		stopTicker();
		signalLoopSettled();

		const glyph = glyphFor(verdict.verdict);
		const stats = `(${g.turns} turns, ${fmtElapsed(Date.now() - g.startedAt)})`;
		const line =
			verdict.verdict === "met"
				? `goal achieved ${glyph} ${stats}`
				: `goal judged impossible ${glyph} ${stats} — reason: (${g.lastReasonModel ?? "evaluator"}) ${clip(verdict.reason, 300)}`;

		appendGoalEntry({
			condition: g.condition,
			status: verdict.verdict,
			reason: verdict.reason,
			turns: g.turns,
			tokens: g.tokens,
		});
		terminalStatusText = `goal: ${clip(g.condition, 60)} · ${glyph} ${verdict.verdict}`;

		reportGoalLine(ctx, line, verdict.verdict === "met" ? "info" : "warning");
		setStatusText(terminalStatusText);
	}

	/** One evaluator call: bare tool-less Agent, condition + transcript only. */
	async function runEvaluator(g: GoalState, ctx: ExtensionContext, model: AnyModel): Promise<Verdict> {
		const prompt = [
			`Session goal: ${g.condition}`,
			"",
			"--- conversation transcript ---",
			serializeTranscript(ctx),
			"--- end transcript ---",
		].join("\n");

		const agent = new Agent({
			initialState: {
				systemPrompt: EVAL_SYSTEM_PROMPT,
				model: model as Model<never>,
				thinkingLevel: "off",
				tools: [],
				messages: [] as AgentMessage[],
			},
			streamFn: (requestModel, context, streamOptions) =>
				ctx.modelRegistry.streamSimple(requestModel, context as never, streamOptions as never) as never,
		});

		let sawAssistant = false;
		let finalText = "";
		let modelError: string | undefined;
		const usage = emptyUsage();
		const unsubscribe = agent.subscribe((event: { type: string; messages?: unknown[] }) => {
			if (event.type !== "agent_end") return;
			for (const message of event.messages ?? []) {
				const m = message as { role?: string; usage?: Usage };
				if (m.role !== "assistant") continue;
				sawAssistant = true;
				finalText = extractText(message);
				modelError = (message as { errorMessage?: string }).errorMessage;
				addUsage(usage, m.usage);
			}
		});

		const timeout = setTimeout(() => agent.abort(), EVAL_TIMEOUT_MS);
		try {
			await agent.prompt({ role: "user", content: prompt, timestamp: Date.now() } as AgentMessage);
		} finally {
			clearTimeout(timeout);
			unsubscribe();
		}

		if (sawAssistant) {
			// Attribute the evaluator's spend without touching the main context.
			try {
				pi.appendUsage({
					kind: "subagent",
					provider: model.provider,
					model: model.id,
					usage,
					note: `goal: ${clip(g.condition, 80)}`,
				});
			} catch {
				// usage recording is best effort
			}
			g.tokens += usage.totalTokens;
		}

		// Surface connection/provider errors instead of a misleading "no JSON".
		if (modelError) throw new Error(modelError);
		return parseVerdict(finalText);
	}

	/** Strict JSON extraction; malformed output is an error, never a guess. */
	function parseVerdict(text: string): Verdict {
		const start = text.indexOf("{");
		const end = text.lastIndexOf("}");
		if (start < 0 || end <= start) throw new Error("evaluator returned no JSON object");
		let parsed: { verdict?: unknown; reason?: unknown };
		try {
			parsed = JSON.parse(text.slice(start, end + 1));
		} catch {
			throw new Error("evaluator JSON did not parse");
		}
		const verdict = parsed?.verdict;
		if (verdict !== "not_met" && verdict !== "met" && verdict !== "impossible") {
			throw new Error(`evaluator returned an unknown verdict: ${JSON.stringify(verdict)}`);
		}
		const reason = typeof parsed?.reason === "string" ? parsed.reason.trim() : "";
		return { verdict, reason: reason || "(no reason given)" };
	}

	// ---- commands ----------------------------------------------------------

	pi.registerCommand("goal", {
		description: "Chase a goal until an evaluator judges it met or impossible: /goal <condition> | /goal | /goal clear",
		handler: async (args: string, ctx: ExtensionCommandContext) => {
			statusCtx = ctx;
			const trimmed = (args ?? "").trim();

			// /goal — status snapshot (or the no-goal advisory).
			if (!trimmed) {
				showStatus(ctx);
				return;
			}

			// /goal clear
			if (trimmed.toLowerCase() === "clear") {
				clearGoal(ctx);
				return;
			}

			// /goal <condition>
			if (trimmed.length > MAX_CONDITION) {
				notify(ctx, `usage: /goal <condition> (≤4000 chars) — got ${trimmed.length}`, "error");
				return;
			}

			const model = pickEvaluatorModel(ctx);
			if (!model) {
				reportGoalLine(
					ctx,
					"goal: no evaluator model available — set PI_GOAL_MODEL or configure provider credentials",
					"error",
				);
				return;
			}

			const prev = goal;
			goalEpoch++;
			terminalStatusText = null;
			armLoopWaiter(); // resolves the previous goal's waiter, if any
			goal = {
				condition: trimmed,
				epoch: goalEpoch,
				status: "active",
				turns: 0,
				startedAt: Date.now(),
				toolLessStreak: 0,
				tokens: 0,
			};
			appendGoalEntry({ condition: trimmed, status: "active" });
			if (prev) notify(ctx, `replacing goal: "${clip(prev.condition, 120)}"`, "info");
			notify(ctx, `goal set: "${clip(trimmed, 120)}" — loop starts now`, "info");
			startTicker();
			updateStatus();

			// Immediately trigger a turn with the condition as the instruction.
			try {
				if (ctx.isIdle()) pi.sendUserMessage(trimmed);
				else pi.sendUserMessage(trimmed, { deliverAs: "followUp" });
			} catch {
				// queued-message race: the goal stays set; /goal to inspect
				signalLoopSettled();
			}

			// Print/json modes dispose the runtime the moment this handler
			// returns, which would kill the just-started run. Stay pending
			// until the goal loop settles. TUI/RPC sessions live on, so they
			// keep immediate control.
			if (ctx.mode === "print" || ctx.mode === "json") {
				await waitLoopSettled(ctx);
			}
		},
	});

	function showStatus(ctx: ExtensionCommandContext): void {
		if (!goal) {
			notify(
				ctx,
				[
					"no goal set — /goal <condition> to start",
					`usage: /goal <condition> (≤${MAX_CONDITION} chars)`,
					"tip: prefer conditions the agent can prove from its own output (tests pass, files written), not subjective states",
				].join("\n"),
				"error",
			);
			return;
		}
		const glyph = glyphFor(goal.status);
		const state = goal.status === "paused" ? "stalled" : goal.status === "failed" ? "evaluator failed" : "running";
		const lines = [
			`goal: ${goal.condition}`,
			`${glyph} ${state} · turn ${goal.turns} · ${fmtElapsed(Date.now() - goal.startedAt)} · ${fmtTokens(goal.tokens)} tok`,
		];
		if (goal.lastReason) {
			lines.push(`  latest: (${goal.lastReasonModel ?? "evaluator"}) ${clip(goal.lastReason, 300)}`);
		}
		notify(ctx, lines.join("\n"), "info");
	}

	function clearGoal(ctx: ExtensionCommandContext): void {
		const g = goal;
		goal = null;
		terminalStatusText = null;
		stopTicker();
		setStatusText(undefined);
		signalLoopSettled();
		if (!g) {
			// clear with no goal is info, not an error.
			notify(ctx, "no goal set — /goal <condition> to start", "info");
			return;
		}
		appendGoalEntry({
			condition: g.condition,
			status: "cleared",
			turns: g.turns,
			tokens: g.tokens,
		});
		notify(
			ctx,
			`goal cleared after ${g.turns} turns, ${fmtElapsed(Date.now() - g.startedAt)} — not met`,
			"info",
		);
	}

	// ---- session history visibility ----------------------------------------

	pi.registerEntryRenderer<GoalEntryData>(ENTRY_TYPE, (entry) => {
		const data = entry.data ?? ({} as GoalEntryData);
		const status = String(data.status ?? "?");
		const label =
			status === "met" ? "✓ met" : status === "impossible" ? "✗ impossible" : status === "cleared" ? "· cleared" : "⏳ active";
		const turns = typeof data.turns === "number" ? ` · ${data.turns} turns` : "";
		const detail = data.reason ? ` — ${clip(String(data.reason), 160)}` : "";
		return new Text(`🎯 goal: ${clip(String(data.condition ?? "?"), 100)} — ${label}${turns}${detail}`, 0, 0);
	});
}
