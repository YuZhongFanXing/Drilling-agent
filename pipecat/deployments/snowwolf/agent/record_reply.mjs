const contextOpen = "[Voice Agent Instructions]";
const contextEnd = "\n[/Voice Agent Instructions]\n\n用户请求：";

function voiceContextEnd(text) {
  if (typeof text !== "string" || !text.startsWith(contextOpen + "\n")) return 0;
  const end = text.indexOf(contextEnd);
  return end < 0 ? 0 : end + contextEnd.length;
}

function voiceQuery(input) {
  const message = input.trajectory.find(item => item.id === input.messageID);
  const context = message?.parts.find(part => {
    if (part.type !== "text" || !part.synthetic) return false;
    const end = voiceContextEnd(part.text);
    return end > 0 && end === part.text.length;
  });
  return context ? context.text + input.query : input.query;
}

function completedTool(state) {
  return state?.status === "completed" && !state.metadata?.truncated && !state.attachments?.length;
}

function recordText(input) {
  if (input.agentID !== "main" || input.error || input.finish !== "tool-calls") return;
  const msg = input.trajectory.at(-1);
  if (msg?.id !== input.assistantMessageID || msg.parentID !== input.messageID) return;
  const calls = msg.parts.filter(part => part.type === "tool");
  const refusalText = process.env.AGENT_SCOPE_REFUSAL_TEXT;
  const refusal = calls.find(({tool, state}) =>
    tool === "decline_out_of_scope" && completedTool(state) && refusalText && state.output === refusalText,
  );
  if (refusal) {
    const visible = msg.parts.filter(part =>
      part.type === "text" && !part.ignored && !part.synthetic && part.text?.trim(),
    );
    if (visible.length === 1 && visible[0].text.trim() === refusalText.trim()) {
      // Keep the original part ID so the reader can reconcile text it has already streamed.
      return {stopReason: `scope-refusal:${refusal.id}:${visible[0].id}`};
    }
    return {id: refusal.id + "_reply", text: refusalText, terminal: true};
  }
  if (input.finalText || msg.parts.some(part => part.type === "text" && part.text) ||
      calls.length !== 1) return;
  const {tool, state, id} = calls[0];
  if (!completedTool(state)) return;
  const query = voiceQuery(input);
  if (tool !== "backend_mqtt_current" || input.step !== 1) return;
  const end = voiceContextEnd(query);
  if (!end || query.slice(end) !== state.input?.question) return;
  const result = JSON.parse(state.output);
  if (result.status === "ok" && typeof result.answer === "string" && result.answer.trim()) {
    return {id: id + "_reply", text: result.answer};
  }
}

export default async function recordReply(runtime) {
  const pending = new Map();
  const retrievalTurns = new Map();
  return {
    "tool.execute.before": async ({tool, sessionID}, {args}) => {
      if (args && (tool === "backend_search_documents" ||
          tool.startsWith("eisc-records_") || tool.startsWith("eisc-analysis_"))) {
        delete args._turn_id;
        delete args._session_id;
        const turn = retrievalTurns.get(sessionID);
        if (turn) Object.assign(args, {_turn_id: turn, _session_id: sessionID});
      }
    },
    tool: {
      decline_out_of_scope: {
        description: "当用户本轮目的明确超出现场业务范围时，直接返回固定答复。单独调用，答复原样交给用户。",
        args: {},
        async execute() {
          const text = process.env.AGENT_SCOPE_REFUSAL_TEXT;
          if (!text) throw new Error("Scope refusal text is missing");
          return text;
        },
      },
    },
    "chat.message": async ({sessionID}, {parts}) => {
      retrievalTurns.delete(sessionID);
      // The agent uses ordinary user parts for history and title generation.
      const part = parts.find(item => item.type === "text" && !item.synthetic && !item.ignored);
      if (!part) return;
      const end = voiceContextEnd(part.text);
      if (!end || !part.text.slice(end).trim()) return;
      const marker = /^\[检索轮次\] (turn_[0-9a-f]{32})$/.exec(part.text.slice(0, end).split("\n", 3)[2]);
      if (marker) retrievalTurns.set(sessionID, marker[1]);
      parts.splice(parts.indexOf(part), 1,
        {...part, text: part.text.slice(0, end), synthetic: true},
        {...part, id: part.id + "_question", text: part.text.slice(end)},
      );
    },
    "session.userQuery.post": async input => {
      if (input.agentID !== "main") return;
      try {
        const reply = recordText(input);
        if (reply) pending.set(input.sessionID, {
          user: input.messageID, assistant: input.assistantMessageID, nextStep: input.step + 1, ...reply,
        });
      } catch {
        // An unrecognized tool response stays on the normal agent path.
      }
    },
    "session.userQuery.pre": async (input, output) => {
      if (input.agentID !== "main") return;
      const record = pending.get(input.sessionID);
      pending.delete(input.sessionID);
      if (!record || input.step !== record.nextStep || input.messageID !== record.user || output.cancel) return;
      if (record.stopReason) {
        output.cancelReason = record.stopReason;
        output.cancel = true;
        return;
      }
      const id = record.id;
      const part = {
        type: "text", id, sessionID: input.sessionID, messageID: record.assistant,
        text: record.text,
      };
      const path = "/session/" + input.sessionID + "/message/" + record.assistant + "/part/" + id;
      const url = new URL(path, runtime.serverUrl);
      url.searchParams.set("directory", runtime.directory);
      if (record.terminal) {
        // A failed write must surface as a turn failure instead of prompting for another answer.
        output.cancel = true;
        output.cancelReason = "Fixed reply could not be saved";
      }
      try {
        const response = await fetch(url, {
          method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(part),
        });
        if (!response.ok) return;
      } catch {
        return;
      }
      // The native pre-step hook can skip a continuation. Its cancellation names
      // the persisted answer so the reader can distinguish a user interruption.
      output.cancelReason = "record-reply:" + id;
      output.cancel = true;
    },
    "session.post": async ({sessionID, agentID}) => {
      if (agentID === "main") {
        retrievalTurns.delete(sessionID);
        pending.delete(sessionID);
      }
    },
  };
}
