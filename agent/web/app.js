"use strict";

const el = {
  sessions: document.getElementById("sessions"),
  messages: document.getElementById("messages"),
  input: document.getElementById("input"),
  send: document.getElementById("send"),
  form: document.getElementById("composer"),
  chatModel: document.getElementById("chat-model"),
  chatFiles: document.getElementById("chat-files"),
  chatAttach: document.getElementById("chat-attach"),
  chatFileInput: document.getElementById("chat-file"),
  harnessFiles: document.getElementById("harness-files"),
  harnessAttach: document.getElementById("harness-attach"),
  harnessFileInput: document.getElementById("harness-file"),
  banner: document.getElementById("banner"),
  pill: document.getElementById("model-pill"),
  title: document.getElementById("title"),
  subtitle: document.getElementById("subtitle"),
  sessionId: document.getElementById("session-id"),
  newChat: document.getElementById("new-chat"),
  tabChat: document.getElementById("tab-chat"),
  tabAgent: document.getElementById("tab-agent"),
  tabHarness: document.getElementById("tab-harness"),
  chatView: document.getElementById("chat-view"),
  agentView: document.getElementById("agent-view"),
  agentForm: document.getElementById("agent-form"),
  agentTask: document.getElementById("agent-task"),
  agentRoot: document.getElementById("agent-root"),
  agentSteps: document.getElementById("agent-steps"),
  agentVerify: document.getElementById("agent-verify"),
  agentApprove: document.getElementById("agent-approve"),
  agentRun: document.getElementById("agent-run"),
  agentCancel: document.getElementById("agent-cancel"),
  agentRevert: document.getElementById("agent-revert"),
  agentLog: document.getElementById("agent-log"),
  agentRuns: document.getElementById("agent-runs"),
  agentRunsCount: document.getElementById("agent-runs-count"),
  harnessView: document.getElementById("harness-view"),
  harnessForm: document.getElementById("harness-form"),
  harnessTask: document.getElementById("harness-task"),
  harnessRoot: document.getElementById("harness-root"),
  harnessSteps: document.getElementById("harness-steps"),
  harnessRouteSpecialist: document.getElementById("harness-route-specialist"),
  harnessRouteSynthesise: document.getElementById("harness-route-synthesise"),
  harnessRouteRepair: document.getElementById("harness-route-repair"),
  harnessTests: document.getElementById("harness-tests"),
  harnessOnline: document.getElementById("harness-online"),
  harnessRun: document.getElementById("harness-run"),
  harnessLog: document.getElementById("harness-log"),
  memoryForm: document.getElementById("memory-form"),
  memoryInput: document.getElementById("memory-input"),
  memoryList: document.getElementById("memory-list"),
  memoryCount: document.getElementById("memory-count"),
  contextsList: document.getElementById("contexts-list"),
  contextsCount: document.getElementById("contexts-count"),
  modal: document.getElementById("modal"),
  modalTitle: document.getElementById("modal-title"),
  modalText: document.getElementById("modal-text"),
  modalKeep: document.getElementById("modal-keep"),
  modalWipe: document.getElementById("modal-wipe"),
  modalCancel: document.getElementById("modal-cancel"),
};

const state = {
  view: "chat",
  sessionId: null,
  busy: false,
  harnessBusy: false,
  agentBusy: false,
  agentTaskId: null,
  agentRootSeeded: false,
  sessions: [],
  contexts: [],
  memory: [],
  harness: { root: "", max_steps: 8, run_tests: true, routes: {}, context_tokens: 0 },
  pendingDelete: null,
  rootSeeded: false,
  // Documents chosen but not sent yet, per view.
  files: { chat: [], harness: [] },
};

const MAX_ATTACHMENTS = 5;
const MAX_ATTACHMENT_BYTES = 8 * 1024 * 1024;
const DOCUMENT_PATTERN =
  /\.(pdf|docx?|docm|rtf|od[tsgp]|fodt|epub|xlsx?|xlsm|pptx?|pptm|txt|md|markdown|rst|csv|tsv|json|ya?ml|toml|ini|cfg|conf|log|html?|xml|tex|srt|vtt)$/i;

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// -- rendering ------------------------------------------------------------
//
// A small Markdown reader sized for what a local 3B model actually emits:
// headings, bold/italic, links, bullet and numbered lists (nested), quotes,
// rules, pipe tables, fenced code and ASCII diagrams. The text is escaped
// once up front, and only tags this file writes are added after that, so
// model output can never inject markup.

const RULES = {
  fenceOpen: /^\s*(`{3,}|~{3,})\s*([\w+#.-]*)\s*$/,
  fenceClose: /^\s*(?:`{3,}|~{3,})\s*$/,
  heading: /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/,
  rule: /^\s{0,3}(?:-{3,}|\*{3,}|_{3,})\s*$/,
  quote: /^\s{0,3}>\s?(.*)$/,
  bullet: /^(\s*)[-*+]\s+(.*)$/,
  ordered: /^(\s*)\d{1,3}[.)]\s+(.*)$/,
  tableDivider: /^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$/,
  boxChar: /[\u2500\u2502\u250c\u2510\u2514\u2518\u251c\u2524\u252c\u2534\u253c\u2550\u2551\u2554\u2557\u255a\u255d\u2192\u2190\u2191\u2193\u25b2\u25bc\u25c4\u25ba]/,
};

// Escape first, then decorate: no model text can ever become markup.
function inline(text) {
  const codes = [];
  let out = escapeHtml(text).replace(/`([^`\n]+)`/g, (_, code) => {
    codes.push(code);
    return `\u0000${codes.length - 1}\u0000`;
  });
  out = out
    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^)\s]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>')
    .replace(/\*\*\*([^*\n]+)\*\*\*/g, "<strong><em>$1</em></strong>")
    .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[\s(])__([^_\n]+)__(?=[\s).,;:!?]|$)/g, "$1<strong>$2</strong>")
    .replace(/~~([^~\n]+)~~/g, "<del>$1</del>")
    .replace(/(^|[\s(])\*([^*\s][^*\n]*?)\*(?=[\s).,;:!?]|$)/g, "$1<em>$2</em>")
    .replace(/(^|[\s(])_([^_\s][^_\n]*?)_(?=[\s).,;:!?]|$)/g, "$1<em>$2</em>");
  return out.replace(/\u0000(\d+)\u0000/g, (_, index) => `<code>${codes[Number(index)]}</code>`);
}

function codeBlock(code, lang) {
  const plain = !lang || /^(text|txt|plain|plaintext|ascii|ascii-art|diagram|flowchart|none|output)$/i.test(lang);
  const chart = plain ? flowchartHtml(code) : null;
  if (chart) return chart;
  const label = lang ? `<span class="code-lang">${lang}</span>` : "";
  return `<div class="code-block">${label}<pre><code>${escapeHtml(code.replace(/\n+$/, ""))}</code></pre></div>`;
}

// Two or more ruled box lines, or any box-drawing glyph, means the model is
// drawing a flowchart: keep it monospaced and unwrapped instead of reflowing
// it into proportional text.
function isDiagram(lines) {
  if (RULES.boxChar.test(lines.join("\n"))) return true;
  const marked = lines.filter((line) => /^\s*[|+]/.test(line)).length;
  return lines.length >= 2 && marked >= 2 && marked * 2 >= lines.length;
}

// -- diagrams -------------------------------------------------------------
//
// Models draw flowcharts as rulers and pipes: "+----+" over "| step |". Those
// glyphs are structure, not content, so each box is rebuilt as a card and the
// ruling order becomes arrows. Boxes are read from corner runs (ASCII "+" or
// Unicode box drawing alike), stacked boxes share a ruling row, and boxes on
// one row form a band drawn side by side. Art that does not parse cleanly --
// branches, trees, free-form sketches -- is left as monospace art.
// Box art corners (ASCII "+" or Unicode). A ruling is a run of line glyphs
// between two neighbouring corners; pairing corners instead of matching a run
// with one regex keeps the corner a shared cell edge ("+---+---+") rather than
// letting it swallow the whole row and read two cells as one wide box.
const DIAGRAM_CORNERS = /[+\u250c\u2510\u2514\u2518\u2554\u2557\u255a\u255d]/;
const DIAGRAM_RULING = /^[-\u2500\u2550v\u25bc\u2193]*$/;
const DIAGRAM_GLYPHS = /^[\s|+\-\u2500\u2502\u2550\u2551\u250c\u2510\u2514\u2518\u251c\u2524\u252c\u2534\u253c\u2554\u2557\u255a\u255d\u2560\u2563\u2566\u2569\u256c\u2192\u2190\u2191\u2193\u25b2\u25bc\u25c4\u25ba\u25b6\u25c0]*$/;
// The pipe-and-arrow rows the model writes between boxes ("      |", "      v").
// They are structure, like a ruler, so they count as part of the drawing.
const DIAGRAM_CONNECTOR = /^[\s|\u2502v\u25bc\u2193\u2191\u25b2^]+$/;

function diagramSegments(line) {
  const corners = [];
  for (let index = 0; index < line.length; index++) {
    if (DIAGRAM_CORNERS.test(line[index])) corners.push(index);
  }
  const found = [];
  for (let index = 1; index < corners.length; index++) {
    const start = corners[index - 1];
    const end = corners[index];
    if (DIAGRAM_RULING.test(line.slice(start + 1, end))) found.push({ start, end });
  }
  return found;
}

// A content row inside a box, stripped of its walls; null when the row is only
// the model's connector art ("|", "+--+", "▼") and carries no label. Models
// often overflow the ruler, so the label runs to the wall that closes it.
function diagramLabel(line, box) {
  // Only a walled row is content. The pipe-and-v arrow rows between boxes are
  // structural too, and reading them as labels would add a "v" step.
  if (!/^[|\u2502\u2551]/.test(line.slice(box.start))) return null;
  const start = box.start + 1;
  let stop = box.end;
  for (let index = box.end; index < line.length; index++) {
    if (/[|\u2502\u2551]/.test(line[index])) {
      stop = index;
      break;
    }
  }
  if (stop <= start) return null;
  // The model's walls drift by a column or two, so drop any wall caught at the
  // edge instead of printing it inside the card.
  const inside = line
    .slice(start, stop)
    .replace(/^[|\u2502\u2551]+/, "")
    .replace(/[|\u2502\u2551]+$/, "")
    .trim();
  if (!inside) return null;
  if (DIAGRAM_GLYPHS.test(inside)) return null;
  return inside.replace(/\s+/g, " ");
}

function diagramBoxes(lines) {
  const open = [];
  const boxes = [];
  let explained = 0;

  lines.forEach((line, row) => {
    const segments = diagramSegments(line);
    if (!segments.length) {
      if (!line.trim() || DIAGRAM_CONNECTOR.test(line)) {
        explained++; // spacing or a connector between boxes
        return;
      }
      if (!open.length) return;
      explained++;
      open.forEach((box) => {
        const label = diagramLabel(line, box);
        if (label) box.lines.push(label);
      });
      return;
    }
    explained++;
    segments.forEach((segment) => {
      const closing = open.findIndex(
        (box) => Math.abs(box.start - segment.start) <= 1 && Math.abs(box.end - segment.end) <= 1
      );
      let opens = true;
      if (closing !== -1) {
        const box = open[closing];
        box.bottom = row;
        if (box.lines.length) boxes.push(box);
        open.splice(closing, 1);
        // An ASCII "+" rules both ways, so a stack of boxes shares its line.
        opens = segment.start === box.start && segment.end === box.end;
      }
      if (opens) {
        open.push({ start: segment.start, end: segment.end, top: row, bottom: row, lines: [] });
      }
    });
  });

  return { boxes, explained };
}

const FC_ARROW_DOWN =
  '<svg class="fc-arrow" width="14" height="20" viewBox="0 0 14 20" aria-hidden="true">' +
  '<line x1="7" y1="0" x2="7" y2="13" stroke="currentColor" stroke-width="1.6"/>' +
  '<polygon points="7,19 2.5,13 11.5,13" fill="currentColor"/></svg>';
// Boxes on one row are alternatives, not a sequence: a decision tree gets a
// fork above its branches and a merge below them instead of right arrows.
function forkSvg(count, merge) {
  // The branch cards are fixed-width (see .fc-fork in style.css), so the fork
  // ink can start and end exactly over their centres.
  const card = 214;
  const gap = 24;
  const width = count * card + (count - 1) * gap;
  const centers = [];
  for (let index = 0; index < count; index++) {
    centers.push(index * (card + gap) + card / 2);
  }
  const mid = width / 2;
  const first = centers[0];
  const last = centers[centers.length - 1];
  const lines = [];
  if (merge) {
    centers.forEach((x) => lines.push(`<line x1="${x}" y1="0" x2="${x}" y2="8"/>`));
    lines.push(`<line x1="${first}" y1="8" x2="${last}" y2="8"/>`);
    lines.push(`<line x1="${mid}" y1="8" x2="${mid}" y2="22"/>`);
    lines.push(`<polygon points="${mid},30 ${mid - 5},22 ${mid + 5},22"/>`);
  } else {
    lines.push(`<line x1="${mid}" y1="0" x2="${mid}" y2="8"/>`);
    lines.push(`<line x1="${first}" y1="8" x2="${last}" y2="8"/>`);
    centers.forEach((x) => {
      lines.push(`<line x1="${x}" y1="8" x2="${x}" y2="22"/>`);
      lines.push(`<polygon points="${x},30 ${x - 5},22 ${x + 5},22"/>`);
    });
  }
  return (
    `<svg class="fc-split" width="${width}" height="32" viewBox="0 0 ${width} 32" ` +
    `aria-hidden="true">${lines.join("")}</svg>`
  );
}

// Not every chart is made of boxes: models also write a flow as a title and
// marked steps ("+-- boil water") joined by pipe rows. Read those as a chain.
const STEP_ROW = /^\s*(?:\+-{2,}|-{2,}>?|[\u251c\u2514]\u2500+)\s*(\S.*)$/;
const STEP_LINK = /^\s*[|\u2502]?\s*[v\u25bc\u2193]?\s*$/;

function stepChainHtml(lines) {
  const labels = [];
  let linked = true; // the title needs no connector above it
  for (const line of lines) {
    if (!line.trim()) continue;
    if (STEP_LINK.test(line)) {
      linked = true;
      continue;
    }
    const step = line.match(STEP_ROW);
    if (step) {
      labels.push(step[1]);
      linked = false;
      continue;
    }
    // A plain label is a step only when a pipe or arrow leads to it.
    if (linked) {
      labels.push(line.trim());
      linked = false;
      continue;
    }
    return null; // prose between steps: not a chart
  }
  if (labels.length < 3) return null;
  const cards = labels
    .map((label) => `<div class="fc-band"><div class="fc-node">${escapeHtml(label)}</div></div>`)
    .join(FC_ARROW_DOWN);
  return `<div class="flowchart">${cards}</div>`;
}

// A swimlane has one lane per role. Two shapes are read: a header row of role
// boxes with the same columns below it, and labels the model wrote as
// "Role: step" (what the reminder asks for), which group by their prefix.
const LANE_LABEL = /^([A-Za-z][A-Za-z &/'.-]{1,24}):\s*(\S.*)$/;

function headerLanes(bands) {
  if (bands.length < 2 || bands[0].boxes.length < 2) return null;
  const columns = bands[0].boxes.slice().sort((a, b) => a.start - b.start);
  const lanes = columns.map((box) => ({
    role: box.lines.join(" "),
    steps: [],
  }));
  for (const band of bands.slice(1)) {
    if (band.boxes.length !== columns.length) return null;
    const sorted = band.boxes.slice().sort((a, b) => a.start - b.start);
    for (let index = 0; index < sorted.length; index++) {
      if (Math.abs(sorted[index].start - columns[index].start) > 2) return null;
      lanes[index].steps.push(sorted[index].lines.join(" "));
    }
  }
  if (lanes.some((lane) => !lane.role.trim() || !lane.steps.length)) return null;
  return lanes;
}

// "Agent: triage ticket" supplies both parts; a model that writes the literal
// "Role: Agent" and the step on the next line still names a lane.
function laneLabel(lines) {
  const match = lines[0].match(LANE_LABEL);
  if (!match) return null;
  let role = match[1].trim();
  let step = [match[2], ...lines.slice(1)].join(" ").trim();
  if (/^(?:role|actor|lane|owner)$/i.test(role)) {
    role = match[2].trim();
    step = lines.slice(1).join(" ").trim();
  }
  return role && step ? { role, step } : null;
}

function labelledLanes(boxes) {
  const groups = new Map();
  let prefixed = 0;
  boxes.forEach((box) => {
    const label = laneLabel(box.lines);
    if (!label) return;
    prefixed++;
    if (!groups.has(label.role)) groups.set(label.role, []);
    groups.get(label.role).push(label.step);
  });
  if (prefixed < Math.ceil(boxes.length * 0.6) || groups.size < 2) return null;
  return [...groups.entries()].map(([role, steps]) => ({ role, steps }));
}

function laneHtml(lanes) {
  const columns = lanes
    .map((lane) => {
      const steps = lane.steps
        .map((step) => `<div class="fc-node">${escapeHtml(step)}</div>`)
        .join(FC_ARROW_DOWN);
      return (
        '<div class="fc-lane">' +
        `<div class="fc-lane-head">${escapeHtml(lane.role)}</div>` +
        `<div class="fc-lane-body">${steps}</div>` +
        "</div>"
      );
    })
    .join("");
  return `<div class="flowchart lanes">${columns}</div>`;
}

// Lanes and forks only make sense when the model joined its box rows with
// connector art ("|", "v"). A ruler table stacks its rows on shared corners
// with no connectors, so it keeps its monospaced columns instead of turning
// into swimlanes.
function linkedBands(lines, bands) {
  return bands.slice(1).every((band, index) => {
    for (let row = bands[index].bottom + 1; row < band.top; row++) {
      if (lines[row].trim() && DIAGRAM_CONNECTOR.test(lines[row])) return true;
    }
    return false;
  });
}

// A detailed answer is allowed more boxes than a first sketch, so the renderer
// keeps drawing it instead of dropping back to monospace art.
const MAX_FLOWCHART_BOXES = 24;

// Turns a box diagram into cards and arrows, or returns null to keep the art.
function flowchartHtml(source) {
  const lines = source.replace(/\r\n?/g, "\n").split("\n");
  const { boxes, explained } = diagramBoxes(lines);
  if (!boxes.length) return stepChainHtml(lines); // step chain, not box art
  if (boxes.length < 2 || boxes.length > MAX_FLOWCHART_BOXES) return null;
  const nonEmpty = lines.filter((line) => line.trim()).length;
  if (explained < nonEmpty - 1) return null; // stray prose: leave the drawing alone

  const bands = [];
  boxes.forEach((box) => {
    // Boxes that share a top ruling row sit side by side; a box whose top is an
    // earlier box's bottom row is the next step down, not the same band.
    const band = bands.find((item) => item.top === box.top);
    if (band) {
      band.top = Math.min(band.top, box.top);
      band.bottom = Math.max(band.bottom, box.bottom);
      band.boxes.push(box);
    } else {
      bands.push({ top: box.top, bottom: box.bottom, boxes: [box] });
    }
  });
  bands.sort((a, b) => a.top - b.top);

  const linked = linkedBands(lines, bands);
  const lanes = linked ? headerLanes(bands) || labelledLanes(boxes) : null;
  if (lanes) return laneHtml(lanes);

  const branches = bands.some((band) => band.boxes.length > 1);
  if (branches && !linked) return null; // a ruler table, not a fork: keep it monospaced
  const parts = [];
  bands.forEach((band, index) => {
    if (index > 0) {
      const previous = bands[index - 1];
      if (band.boxes.length > 1) parts.push(forkSvg(band.boxes.length, false));
      else if (previous.boxes.length > 1) {
        parts.push(forkSvg(previous.boxes.length, true));
      } else parts.push(FC_ARROW_DOWN);
    }
    const cards = band.boxes
      .sort((a, b) => a.start - b.start)
      .map((box) => `<div class="fc-node">${box.lines.map(escapeHtml).join("<br>")}</div>`)
      .join("");
    const classes = band.boxes.length > 1 ? "fc-band fc-fork" : "fc-band";
    parts.push(`<div class="${classes}">${cards}</div>`);
  });
  return `<div class="flowchart${branches ? " branches" : ""}">${parts.join("")}</div>`;
}

function splitRow(line) {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim());
}

function alignmentClass(cell) {
  const left = cell.startsWith(":");
  const right = cell.endsWith(":");
  if (left && right) return ' class="ta-center"';
  if (right) return ' class="ta-right"';
  if (left) return ' class="ta-left"';
  return "";
}

function tableBlock(head, dividers, rows) {
  const alignments = dividers.map(alignmentClass);
  const cells = (tag, values) =>
    values
      .map((value, index) => `<${tag}${alignments[index] || ""}>${inline(value)}</${tag}>`)
      .join("");
  const body = rows.map((row) => `<tr>${cells("td", splitRow(row))}</tr>`).join("");
  return (
    '<div class="table-wrap"><table>' +
    `<thead><tr>${cells("th", splitRow(head))}</tr></thead>` +
    `<tbody>${body}</tbody></table></div>`
  );
}

// A header row followed by a |---|---| divider is a table, wherever it sits.
function startsTable(lines, index) {
  return (
    lines[index].includes("|") &&
    index + 1 < lines.length &&
    lines[index + 1].includes("-") &&
    RULES.tableDivider.test(lines[index + 1])
  );
}

function listItem(line) {
  let match = line.match(RULES.bullet);
  if (match) return { indent: match[1].replace(/\t/g, "  ").length, ordered: false, text: match[2] };
  match = line.match(RULES.ordered);
  if (match) return { indent: match[1].replace(/\t/g, "  ").length, ordered: true, text: match[2] };
  return null;
}

// A list run is its items plus the soft-wrapped continuation lines under them.
function collectList(lines, start) {
  const items = [];
  let index = start;
  while (index < lines.length) {
    const item = listItem(lines[index]);
    if (item) {
      items.push(item);
      index++;
      continue;
    }
    // A blank line between items is a loose list, not the end of one; without
    // this the second item starts a new <ol> and the numbering restarts at 1.
    if (!lines[index].trim() && index + 1 < lines.length && listItem(lines[index + 1])) {
      index++;
      continue;
    }
    const continuation = lines[index];
    if (
      items.length &&
      continuation.trim() &&
      /^\s{2,}\S/.test(continuation) &&
      !RULES.heading.test(continuation) &&
      !RULES.fenceOpen.test(continuation)
    ) {
      items[items.length - 1].text += " " + continuation.trim();
      index++;
      continue;
    }
    break;
  }
  return { items, next: index };
}

// Rebuilds indentation as real nesting, so sub-points stay sub-points.
function renderItems(items, index, indent) {
  const parts = [];
  while (index < items.length && items[index].indent >= indent) {
    if (items[index].indent > indent) break;
    const ordered = items[index].ordered;
    const entries = [];
    while (index < items.length && items[index].indent === indent && items[index].ordered === ordered) {
      let body = inline(items[index].text);
      index++;
      if (index < items.length && items[index].indent > indent) {
        const nested = renderItems(items, index, items[index].indent);
        body += nested.html;
        index = nested.next;
      }
      entries.push(`<li>${body}</li>`);
    }
    const tag = ordered ? "ol" : "ul";
    parts.push(`<${tag}>${entries.join("")}</${tag}>`);
  }
  return { html: parts.join(""), next: index };
}

function renderRaw(text) {
  const lines = text.replace(/\r\n?/g, "\n").split("\n");
  const html = [];
  let index = 0;

  while (index < lines.length) {
    const line = lines[index];
    if (!line.trim()) {
      index++;
      continue;
    }

    const fence = line.match(RULES.fenceOpen);
    if (fence) {
      const body = [];
      index++;
      while (index < lines.length && !RULES.fenceClose.test(lines[index])) body.push(lines[index++]);
      index++; // the closing fence, or the end of the text
      html.push(codeBlock(body.join("\n"), fence[2]));
      continue;
    }

    const heading = line.match(RULES.heading);
    if (heading) {
      // The chat page owns h1, so "#" starts at h2 and each "#" steps down.
      const level = Math.min(heading[1].length + 1, 6);
      html.push(`<h${level}>${inline(heading[2])}</h${level}>`);
      index++;
      continue;
    }

    if (RULES.rule.test(line)) {
      html.push("<hr>");
      index++;
      continue;
    }

    if (startsTable(lines, index)) {
      const head = line;
      const dividers = splitRow(lines[index + 1]);
      index += 2;
      const rows = [];
      while (index < lines.length && lines[index].trim() && lines[index].includes("|")) {
        rows.push(lines[index++]);
      }
      html.push(tableBlock(head, dividers, rows));
      continue;
    }

    if (RULES.quote.test(line)) {
      const quoted = [];
      while (index < lines.length && RULES.quote.test(lines[index])) {
        quoted.push(lines[index].replace(RULES.quote, "$1"));
        index++;
      }
      html.push(`<blockquote>${render(quoted.join("\n"))}</blockquote>`);
      continue;
    }

    if (listItem(line)) {
      const run = collectList(lines, index);
      html.push(renderItems(run.items, 0, run.items[0].indent).html);
      index = run.next;
      continue;
    }

    const paragraph = [];
    while (index < lines.length && lines[index].trim()) {
      const next = lines[index];
      if (
        paragraph.length &&
        (RULES.fenceOpen.test(next) ||
          RULES.heading.test(next) ||
          RULES.rule.test(next) ||
          RULES.quote.test(next) ||
          listItem(next) ||
          startsTable(lines, index))
      ) {
        break;
      }
      paragraph.push(next);
      index++;
    }
    const art = paragraph.join("\n");
    const chart = flowchartHtml(art);
    if (chart) {
      html.push(chart);
    } else if (isDiagram(paragraph)) {
      html.push(`<pre class="diagram">${escapeHtml(art)}</pre>`);
    } else {
      html.push(`<p>${paragraph.map(inline).join("<br>")}</p>`);
    }
  }

  return html.join("") || "<p></p>";
}

function render(text) {
  return renderRaw(text);
}

function scrollDown() {
  el.messages.scrollTop = el.messages.scrollHeight;
}

function clearMessages() {
  el.messages.innerHTML = "";
}

function addTurn(role, text, { streaming = false, error = false } = {}) {
  const wrap = document.createElement("div");
  wrap.className = `turn ${role}`;
  const who = document.createElement("div");
  who.className = "who";
  who.textContent = role === "user" ? "you" : "agent";
  const bubble = document.createElement("div");
  bubble.className = "bubble" + (error ? " error" : "") + (streaming ? " streaming" : "");
  bubble.textContent = text;
  const meta = document.createElement("div");
  meta.className = "meta";
  wrap.append(who, bubble, meta);
  el.messages.append(wrap);
  scrollDown();
  return { bubble, meta, wrap };
}

// -- attachments ----------------------------------------------------------

function renderFiles(which) {
  const list = which === "chat" ? el.chatFiles : el.harnessFiles;
  const items = state.files[which];
  list.innerHTML = "";
  list.classList.toggle("hidden", !items.length);
  items.forEach((item, index) => {
    const chip = document.createElement("span");
    chip.className = "file-chip";
    const label = document.createElement("span");
    label.textContent = item.name;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "file-remove";
    remove.textContent = "×";
    remove.title = `Remove ${item.name}`;
    remove.addEventListener("click", () => {
      items.splice(index, 1);
      renderFiles(which);
    });
    chip.append(label, remove);
    list.append(chip);
  });
}

function addFiles(which, fileList) {
  const items = state.files[which];
  for (const file of fileList) {
    if (items.length >= MAX_ATTACHMENTS) {
      showBanner(`Attach at most ${MAX_ATTACHMENTS} documents at a time.`);
      break;
    }
    if (!DOCUMENT_PATTERN.test(file.name)) {
      showBanner(`${file.name}: not a document type this app reads (images are not supported).`);
      continue;
    }
    if (file.size > MAX_ATTACHMENT_BYTES) {
      showBanner(`${file.name} is larger than 8 MB.`);
      continue;
    }
    items.push({ name: file.name, file });
  }
  renderFiles(which);
}

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = String(reader.result || "");
      resolve(result.slice(result.indexOf(",") + 1));
    };
    reader.onerror = () => reject(reader.error || new Error("cannot read file"));
    reader.readAsDataURL(file);
  });
}

async function readAttachments(which) {
  return Promise.all(
    state.files[which].map(async (item) => ({
      name: item.name,
      data: await fileToBase64(item.file),
    }))
  );
}

function clearFiles(which) {
  state.files[which] = [];
  renderFiles(which);
}

function formatWhen(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString(undefined, {
    month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
  });
}

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.error || `request failed (${response.status})`);
  }
  return data;
}

function postJson(path, body) {
  return api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

// -- sidebar -------------------------------------------------------------

function renderSessions() {
  el.sessions.innerHTML = "";
  if (!state.sessions.length) {
    const empty = document.createElement("div");
    empty.className = "session muted";
    empty.textContent = "no chats yet";
    el.sessions.append(empty);
    return;
  }
  state.sessions.forEach((session) => {
    const item = document.createElement("div");
    item.className = "session" + (session.id === state.sessionId ? " active" : "");
    item.title = session.title;
    const label = document.createElement("span");
    label.className = "label";
    label.textContent = session.title;
    const when = document.createElement("span");
    when.className = "when";
    when.textContent = formatWhen(session.updated_at);
    const remove = document.createElement("button");
    remove.className = "icon";
    remove.type = "button";
    remove.textContent = "×";
    remove.title = "Delete this chat";
    remove.setAttribute("aria-label", `Delete chat ${session.title}`);
    remove.addEventListener("click", (event) => {
      event.stopPropagation();
      askDeleteChat(session);
    });
    item.append(label, when, remove);
    item.addEventListener("click", () => {
      openSession(session.id).catch((error) => showBanner(error.message));
    });
    el.sessions.append(item);
  });
}

function renderMemory() {
  el.memoryCount.textContent = String(state.memory.length);
  el.memoryList.innerHTML = "";
  state.memory.forEach((memory) => {
    const chip = document.createElement("div");
    chip.className = "memory-item";
    const text = document.createElement("span");
    text.textContent = memory.content;
    const remove = document.createElement("button");
    remove.className = "icon";
    remove.type = "button";
    remove.textContent = "×";
    remove.title = "Forget this note";
    remove.addEventListener("click", () => {
      api(`/api/memory/${memory.id}`, { method: "DELETE" })
        .then(loadState)
        .catch((error) => showBanner(error.message));
    });
    chip.append(text, remove);
    el.memoryList.append(chip);
  });
}

function renderContexts() {
  el.contextsCount.textContent = String(state.contexts.length);
  el.contextsList.innerHTML = "";
  if (!state.contexts.length) {
    const empty = document.createElement("div");
    empty.className = "muted small";
    empty.textContent = "none saved yet";
    el.contextsList.append(empty);
    return;
  }
  state.contexts.forEach((context) => {
    const row = document.createElement("div");
    row.className = "context-item";
    const text = document.createElement("div");
    text.className = "context-text";
    const label = document.createElement("div");
    label.textContent = context.title;
    const detail = document.createElement("div");
    detail.className = "muted small";
    detail.textContent = `${context.message_count} message(s) · ${formatWhen(context.created_at)}`;
    text.append(label, detail);
    const actions = document.createElement("div");
    actions.className = "context-actions";
    const restore = document.createElement("button");
    restore.className = "mini";
    restore.type = "button";
    restore.textContent = "Restore";
    restore.title = "Start a new chat from this context";
    restore.addEventListener("click", () => {
      restoreContext(context.id).catch((error) => showBanner(error.message));
    });
    const remove = document.createElement("button");
    remove.className = "icon";
    remove.type = "button";
    remove.textContent = "×";
    remove.title = "Delete this context permanently";
    remove.addEventListener("click", () => {
      api(`/api/archived/${context.id}`, { method: "DELETE" })
        .then(loadState)
        .catch((error) => showBanner(error.message));
    });
    actions.append(restore, remove);
    row.append(text, actions);
    el.contextsList.append(row);
  });
}

// The server's advertised models, plus the empty "server default" choice. The
// list is only rebuilt when it changes, so an open dropdown is never yanked
// away by the state poll.
function renderModelChoices(models) {
  const values = [""].concat(models);
  const signature = JSON.stringify(values);
  if (el.chatModel.dataset.values === signature) return;
  const current = el.chatModel.value;
  el.chatModel.innerHTML = "";
  for (const value of values) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value || "server default";
    el.chatModel.append(option);
  }
  el.chatModel.dataset.values = signature;
  el.chatModel.value = values.includes(current) ? current : "";
}

function setModelStatus(model) {
  renderModelChoices(model.models || []);
  el.pill.className = "pill";
  if (model.ok === true) {
    el.pill.classList.add("pill-ok");
    el.pill.textContent = model.model ? `model: ${model.model}` : "model ready";
  } else if (model.ok === false) {
    el.pill.classList.add("pill-off");
    el.pill.textContent = "model offline";
    showBanner(
      "The inference server is not reachable. Start it in another terminal, then reload: " +
      "llama-server --model models/gguf/qwen2.5-coder-3b-instruct-q4_k_m.gguf " +
      "--port 8080 --ctx-size 8192 --parallel 1 --repeat-penalty 1.1"
    );
  } else {
    el.pill.classList.add("pill-unknown");
    el.pill.textContent = "model unknown";
  }
}

function showBanner(text) {
  el.banner.textContent = text;
  el.banner.classList.remove("hidden");
}

function hideBanner() {
  el.banner.classList.add("hidden");
}

async function loadState() {
  const data = await api("/api/state");
  state.sessions = data.sessions;
  state.contexts = data.contexts;
  state.memory = data.memory;
  state.harness = data.harness;
  if (data.model.ok === true) hideBanner();
  renderSessions();
  renderMemory();
  renderContexts();
  setModelStatus(data.model);
  // Seed the default root once; the poll must never overwrite what was typed.
  if (!state.rootSeeded) {
    el.harnessRoot.value = data.harness.root;
    state.rootSeeded = true;
  }
  el.harnessSteps.max = String(data.harness.max_steps_limit);
  if (!state.agentRootSeeded) {
    el.agentRoot.value = data.agent.root;
    state.agentRootSeeded = true;
  }
  el.agentSteps.max = String(data.agent.max_steps_limit);
  if (!el.agentVerify.value && data.agent.verify) {
    el.agentVerify.value = data.agent.verify;
  }
  renderAgentRuns(data.agent);
}

// -- chats ---------------------------------------------------------------

function showSession(session) {
  state.sessionId = session.id;
  el.sessionId.textContent = session.id;
  el.title.textContent = "Conversation";
  el.subtitle.textContent = "Stored in the same database the terminal uses.";
  clearMessages();
  if (!session.messages.length) {
    addTurn("assistant", "This chat is empty. Send a message to begin.");
  }
  session.messages.forEach((message) => {
    if (message.role === "system") return;
    const turn = addTurn(message.role === "user" ? "user" : "assistant", message.content);
    // A stored answer is the same text a live one streams, so it goes through
    // the same renderer; otherwise reopening a chat shows raw Markdown again.
    if (message.role !== "user") turn.bubble.innerHTML = render(message.content);
  });
  renderSessions();
  scrollDown();
}

async function openSession(id) {
  if (state.busy) return;
  const session = await api(`/api/sessions/${encodeURIComponent(id)}`);
  setView("chat");
  showSession(session);
}

// A chat is created server-side by its first message, so this only clears
// the pane; nothing is written until something is sent.
function newChat() {
  if (state.busy) return;
  state.sessionId = null;
  clearMessages();
  el.messages.innerHTML =
    '<div class="empty"><h2>Start a conversation</h2>' +
    "<p>The model answers from the local <code>llama-server</code>. " +
    "Every chat keeps its own context; shared memory below is visible to all of them.</p></div>";
  el.title.textContent = "New chat";
  el.subtitle.textContent = "Runs entirely on this machine.";
  el.sessionId.textContent = "";
  renderSessions();
  setView("chat");
  el.input.focus();
}

function parseEvent(raw) {
  let name = "message";
  const data = [];
  raw.split("\n").forEach((line) => {
    if (line.startsWith("event:")) name = line.slice(6).trim();
    else if (line.startsWith("data:")) data.push(line.slice(5).trim());
  });
  if (!data.length) return null;
  try {
    return { name, data: JSON.parse(data.join("\n")) };
  } catch {
    return null;
  }
}

// One SSE reader for both endpoints: the framing is the server's, not the
// caller's, so chat and harness share it.
async function readSse(response, onEvent) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let split;
    while ((split = buffer.indexOf("\n\n")) !== -1) {
      const event = parseEvent(buffer.slice(0, split));
      buffer = buffer.slice(split + 2);
      if (event) onEvent(event);
    }
  }
}

async function sendMessage(text, attachments) {
  state.busy = true;
  el.send.disabled = true;
  hideBanner();

  if (el.messages.querySelector(".empty")) clearMessages();
  const said = addTurn("user", text);
  if (attachments.length) {
    const note = document.createElement("span");
    note.className = "file-note";
    note.textContent = `📄 ${attachments.map((item) => item.name).join(", ")}`;
    said.bubble.append(note);
  }
  const reply = addTurn("assistant", "", { streaming: true });

  let accumulated = "";
  let finished = false;

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: state.sessionId,
        message: text,
        model: el.chatModel.value || null,
        documents: attachments,
      }),
    });

    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw new Error(detail.error || `request failed (${response.status})`);
    }

    await readSse(response, (event) => {
      if (event.name === "token") {
        accumulated += event.data.text;
        reply.bubble.textContent = accumulated;
        scrollDown();
      } else if (event.name === "done") {
        finished = true;
        clearFiles("chat");
        state.sessionId = event.data.session_id;
        accumulated = event.data.text || accumulated;
        reply.bubble.classList.remove("streaming");
        reply.bubble.innerHTML = render(accumulated);
        const timings = event.data.timings || {};
        const speed = timings.tokens_per_second == null
          ? "n/a"
          : timings.tokens_per_second.toFixed(1);
        const parts = [
          `${timings.completion_tokens ?? "?"} tokens`,
          `${speed} tok/s`,
          `${Math.round(timings.total_ms ?? 0)} ms`,
        ];
        if (timings.retrieved) parts.push(`${timings.retrieved} excerpt(s)`);
        if (event.data.dropped) parts.push(`${event.data.dropped} old msg dropped`);
        reply.meta.textContent = parts.join(" · ");
        el.sessionId.textContent = state.sessionId;
        scrollDown();
      } else if (event.name === "error") {
        finished = true;
        reply.bubble.classList.add("error");
        reply.bubble.textContent = event.data.message;
      }
    });

    if (!finished) {
      reply.bubble.classList.add("error");
      reply.bubble.textContent = "The stream ended before the reply finished.";
    }
  } catch (error) {
    reply.bubble.classList.add("error");
    reply.bubble.textContent =
      `${error.message}. If the model server is down, start it and try again.`;
  } finally {
    state.busy = false;
    el.send.disabled = false;
    el.input.focus();
    loadState().catch(() => {});
  }
}

// -- deleting chats ------------------------------------------------------

function askDeleteChat(session) {
  state.pendingDelete = session;
  el.modalTitle.textContent = "Delete this chat?";
  el.modalText.textContent =
    `“${session.title}” — choose whether its context is filed under saved ` +
    "contexts (restorable) or destroyed with the chat.";
  el.modal.classList.remove("hidden");
  el.modalKeep.focus();
}

function closeModal() {
  state.pendingDelete = null;
  el.modal.classList.add("hidden");
}

async function deleteChat(keepContext) {
  const session = state.pendingDelete;
  if (!session) return;
  closeModal();
  try {
    await api(
      `/api/sessions/${encodeURIComponent(session.id)}?keep_context=${keepContext ? 1 : 0}`,
      { method: "DELETE" }
    );
    if (state.sessionId === session.id) newChat();
    await loadState();
  } catch (error) {
    showBanner(error.message);
  }
}

async function restoreContext(contextId) {
  const data = await postJson(`/api/archived/${encodeURIComponent(contextId)}`, {});
  await loadState();
  await openSession(data.session_id);
}

// -- harness -------------------------------------------------------------

function setView(view) {
  state.view = view;
  const views = [
    ["chat", el.chatView, el.tabChat],
    ["agent", el.agentView, el.tabAgent],
    ["harness", el.harnessView, el.tabHarness],
  ];
  for (const [name, node, tab] of views) {
    const active = name === view;
    node.classList.toggle("hidden", !active);
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", String(active));
  }
  el.sessionId.textContent = view === "chat" ? state.sessionId || "" : "";
  if (view === "agent") {
    el.title.textContent = "Coding agent";
    el.subtitle.textContent = "Calls tools on the repository, one JSON action per turn.";
    el.agentTask.focus();
  } else if (view === "harness") {
    el.title.textContent = "Harness task";
    el.subtitle.textContent = "Plans, routes to a specialist, checks the result.";
    el.harnessTask.focus();
  } else {
    el.title.textContent = state.sessionId ? "Conversation" : "New chat";
    el.subtitle.textContent = state.sessionId
      ? "Stored in the same database the terminal uses."
      : "Runs entirely on this machine.";
  }
}

function harnessCard(className) {
  const card = document.createElement("div");
  card.className = `harness-step ${className}`;
  el.harnessLog.append(card);
  el.harnessLog.scrollTop = el.harnessLog.scrollHeight;
  return card;
}

function harnessHead(badgeText) {
  const head = document.createElement("div");
  head.className = "step-head";
  const badge = document.createElement("span");
  badge.className = "badge";
  badge.textContent = badgeText;
  head.append(badge);
  return head;
}

function renderPlan(plan) {
  const card = harnessCard("final harness-plan");
  const head = harnessHead(`${plan.intent} · ${plan.complexity}`);
  const confidence = document.createElement("span");
  confidence.className = "muted small";
  confidence.textContent = `${plan.steps.length} planned step(s) · routing confidence ${plan.confidence}`;
  head.append(confidence);
  card.append(head);

  const list = document.createElement("ul");
  (plan.steps || []).forEach((step) => {
    const item = document.createElement("li");
    item.textContent = `${step.index}. ${step.title} — ${step.agent}`;
    if (step.verify && step.verify !== "none") {
      const check = document.createElement("span");
      check.className = "muted small";
      check.textContent = ` (check: ${step.verify})`;
      item.append(check);
    }
    list.append(item);
  });
  card.append(list);
}

function renderHarnessStep(step) {
  const card = harnessCard(step.ok ? "ok" : "failed");
  const head = harnessHead(String(step.index));
  const name = document.createElement("span");
  name.className = "step-name";
  name.textContent = `${step.title} · ${step.agent}`;
  const status = document.createElement("span");
  status.className = "status " + (step.ok ? "ok" : "failed");
  status.textContent = step.ok ? "passed" : "failed";
  head.append(name, status);
  card.append(head);

  if (step.tools && step.tools.length) {
    const tools = document.createElement("div");
    tools.className = "muted small";
    tools.textContent = `tools: ${step.tools.join(", ")}`;
    card.append(tools);
  }
  if (!step.ok && step.failure) {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "failure detail";
    const pre = document.createElement("pre");
    pre.textContent = step.failure;
    details.append(summary, pre);
    card.append(details);
  }
}

function renderReplan(data) {
  const card = harnessCard("invalid");
  const head = harnessHead("correct");
  const name = document.createElement("span");
  name.className = "step-name";
  name.textContent = `after “${data.after}”: ${data.title} · ${data.agent}`;
  head.append(name);
  card.append(head);
}

function renderHarnessResult(done) {
  const card = harnessCard("result");
  const head = harnessHead(done.completed ? "completed" : "stopped early");

  const tests = document.createElement("span");
  const passed = done.evaluation ? done.evaluation.tests_passed : null;
  tests.className = "badge " + (passed === true ? "good" : passed === false ? "bad" : "neutral");
  tests.textContent = passed === true ? "tests passed" : passed === false ? "tests failed" : "tests not run";
  head.append(tests);

  if (done.evaluation && done.evaluation.citations_verified !== null) {
    const cites = document.createElement("span");
    cites.className = "badge " + (done.evaluation.citations_verified ? "good" : "bad");
    cites.textContent = done.evaluation.citations_verified ? "citations verified" : "citations failed";
    head.append(cites);
  }

  const answer = document.createElement("div");
  answer.className = "bubble";
  answer.innerHTML = render(done.answer || "(no final answer)");

  const meta = document.createElement("div");
  meta.className = "meta";
  meta.textContent = [
    `${(done.steps || []).length} step(s)`,
    `${done.tokens || 0} tokens`,
    `${Math.round(done.duration_ms || 0)} ms`,
    done.episode_id ? `run ${done.episode_id.slice(0, 8)}` : "",
  ].filter(Boolean).join(" · ");

  card.append(head, answer, meta);

  if (done.routes && done.routes.length) {
    const routing = document.createElement("div");
    routing.className = "meta";
    routing.textContent =
      "routing " +
      done.routes
        .map((row) => `${row.stage}=${row.provider}:${row.model}`)
        .join(" · ") +
      (done.context_budget ? ` · context budget ${done.context_budget} tokens` : "");
    card.append(routing);
  }

  const checks = done.verification || [];
  if (checks.length) {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    const good = checks.filter((check) => check.ok).length;
    summary.textContent = `checks (${good}/${checks.length} passed)`;
    const pre = document.createElement("pre");
    pre.textContent = checks
      .map((check) => `${check.ok ? "ok  " : "FAIL"} ${check.name}${check.detail ? `: ${check.detail}` : ""}`)
      .join("\n");
    details.append(summary, pre);
    card.append(details);
  }
}

// Only the stages the user filled in are sent, so an empty field keeps the
// server's own route instead of pinning a model nobody chose.
function harnessRoutes() {
  const routes = {};
  const fields = [
    ["specialist", el.harnessRouteSpecialist],
    ["synthesise", el.harnessRouteSynthesise],
    ["repair", el.harnessRouteRepair],
  ];
  for (const [stage, input] of fields) {
    const value = input.value.trim();
    if (value) routes[stage] = value;
  }
  return routes;
}

async function runHarness(event) {
  event.preventDefault();
  if (state.harnessBusy || state.busy) return;

  const task = el.harnessTask.value.trim();
  if (!task) {
    showBanner("Give the harness a task first.");
    return;
  }
  const maxSteps = Number.parseInt(el.harnessSteps.value, 10) || 8;
  const routes = harnessRoutes();
  const attachments = await readAttachments("harness");

  state.harnessBusy = true;
  el.harnessRun.disabled = true;
  hideBanner();
  el.harnessLog.innerHTML = "";
  const status = document.createElement("div");
  status.className = "harness-status";
  status.textContent = "Starting…";
  el.harnessLog.append(status);

  let finished = false;
  try {
    const response = await fetch("/api/harness", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task,
        root: el.harnessRoot.value.trim() || null,
        max_steps: maxSteps,
        run_tests: el.harnessTests.checked,
        online: el.harnessOnline.checked,
        routes,
        documents: attachments,
      }),
    });
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw new Error(detail.error || `request failed (${response.status})`);
    }

    await readSse(response, (event) => {
      if (event.name === "start") {
        status.textContent =
          `Running in ${event.data.root} · up to ${event.data.max_steps} model turns/step` +
          (event.data.run_tests ? " · tests on" : " · tests off") +
          (event.data.online ? " · sources on" : "");
      } else if (event.name === "plan") {
        status.textContent =
          `Intent: ${event.data.intent} · ${event.data.complexity} complexity`;
        renderPlan(event.data);
      } else if (event.name === "step") {
        renderHarnessStep(event.data);
      } else if (event.name === "replan") {
        renderReplan(event.data);
      } else if (event.name === "done") {
        finished = true;
        clearFiles("harness");
        status.textContent = "Finished.";
        renderHarnessResult(event.data);
      } else if (event.name === "error") {
        finished = true;
        status.textContent = "";
        const card = harnessCard("failed");
        card.textContent = event.data.message;
      }
    });

    if (!finished) {
      const card = harnessCard("failed");
      card.textContent = "The stream ended before the run finished.";
    }
  } catch (error) {
    const card = harnessCard("failed");
    card.textContent = `${error.message}. Is the model server running?`;
  } finally {
    state.harnessBusy = false;
    el.harnessRun.disabled = false;
    loadState().catch(() => {});
  }
}

// -- agent ---------------------------------------------------------------

function agentCard(className) {
  const card = document.createElement("div");
  card.className = `harness-step ${className}`;
  el.agentLog.append(card);
  el.agentLog.scrollTop = el.agentLog.scrollHeight;
  return card;
}

function agentHead(text) {
  const head = document.createElement("div");
  head.className = "step-head";
  const badge = document.createElement("span");
  badge.className = "badge";
  badge.textContent = text;
  head.append(badge);
  return head;
}

function agentStepCard(data) {
  const card = agentCard(data.ok ? "ok" : "failed");
  const head = agentHead(String(data.index));
  const name = document.createElement("span");
  name.className = "step-name";
  name.textContent = data.kind === "invalid"
    ? "invalid reply"
    : `${data.tool}(${Object.entries(data.arguments || {})
        .map(([key, value]) => `${key}=${value}`)
        .join(", ")})`;
  const status = document.createElement("span");
  status.className = "status " + (data.ok ? "ok" : "failed");
  status.textContent = data.ok ? "ok" : "failed";
  head.append(name, status);
  card.append(head);
  if (data.output) {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "output";
    const pre = document.createElement("pre");
    pre.className = "agent-output";
    pre.textContent = data.output;
    details.append(summary, pre);
    card.append(details);
  }
}

function diffCard(diff, { path = "", actions = null } = {}) {
  const card = agentCard("result");
  card.append(agentHead(path || "diff"));
  const pre = document.createElement("pre");
  pre.className = "diff";
  pre.textContent = diff || "(no change)";
  card.append(pre);
  if (actions) card.append(actions);
  return card;
}

function approvalCard(data) {
  const actions = document.createElement("div");
  actions.className = "approval-actions";
  const yes = document.createElement("button");
  yes.type = "button";
  yes.className = "mini";
  yes.textContent = "Approve write";
  const always = document.createElement("button");
  always.type = "button";
  always.className = "mini";
  always.textContent = "Approve all";
  const no = document.createElement("button");
  no.type = "button";
  no.className = "mini danger";
  no.textContent = "Deny";
  const answer = (approve, remember) => {
    yes.disabled = true;
    always.disabled = true;
    no.disabled = true;
    postJson("/api/agent/approve", { id: data.id, approve, remember })
      .catch((error) => showBanner(error.message));
  };
  yes.addEventListener("click", () => answer(true, false));
  always.addEventListener("click", () => answer(true, true));
  no.addEventListener("click", () => answer(false, false));
  actions.append(yes, always, no);
  diffCard(data.diff, { path: `approve ${data.path}`, actions });
}

function renderAgentResult(done) {
  const card = agentCard(done.completed ? "result" : "failed");
  const head = agentHead(done.completed ? "completed" : "unfinished");
  if (done.verified !== null && done.verified !== undefined) {
    const badge = document.createElement("span");
    badge.className = "badge " + (done.verified ? "good" : "bad");
    badge.textContent = done.verified ? "verify passed" : "verify failed";
    head.append(badge);
  }
  card.append(head);
  if (done.verify_output) {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "verification output";
    const pre = document.createElement("pre");
    pre.textContent = done.verify_output;
    details.append(summary, pre);
    card.append(details);
  }
  const answer = document.createElement("div");
  answer.className = "bubble";
  answer.innerHTML = render(done.answer || "(no final answer)");
  const meta = document.createElement("div");
  meta.className = "meta";
  meta.textContent = [
    `${(done.steps || []).length} step(s)`,
    `${done.tokens || 0} tokens`,
    `${Math.round(done.duration_ms || 0)} ms`,
    done.task_id ? `run ${done.task_id.slice(0, 8)}` : "",
  ].filter(Boolean).join(" · ");
  card.append(answer, meta);
  if (done.diff) diffCard(done.diff, { path: "changes in this run" });
  if ((done.changed || []).length) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "mini";
    button.textContent = `Revert ${done.changed.length} file(s)`;
    button.addEventListener("click", () => revertRun(done.task_id));
    card.append(button);
  }
}

async function revertRun(taskId) {
  try {
    const data = await postJson("/api/agent/revert", { task_id: taskId });
    showBanner(
      `Reverted ${data.reverted.length} file(s): ${data.reverted.join(", ") || "none"}`
    );
    el.agentRevert.disabled = true;
    await loadState();
  } catch (error) {
    showBanner(error.message);
  }
}

async function cancelAgent() {
  try {
    await postJson("/api/agent/cancel", {});
    el.agentCancel.disabled = true;
  } catch (error) {
    showBanner(error.message);
  }
}

function renderAgentRuns(agent) {
  const runs = agent.tasks || [];
  el.agentRunsCount.textContent = String(runs.length);
  el.agentRuns.innerHTML = "";
  if (!runs.length) {
    const empty = document.createElement("div");
    empty.className = "muted small";
    empty.textContent = "no runs yet";
    el.agentRuns.append(empty);
    return;
  }
  runs.forEach((run) => {
    const row = document.createElement("div");
    row.className = "agent-run" + (run.id === state.agentTaskId ? " active" : "");
    const text = document.createElement("div");
    text.className = "agent-run-text";
    const label = document.createElement("div");
    label.textContent = run.description;
    const detail = document.createElement("div");
    detail.className = "muted small";
    detail.textContent = `${run.status}${
      run.error ? ` · ${run.error}` : ""
    } · ${formatWhen(run.updated_at)}`;
    text.append(label, detail);
    const actions = document.createElement("div");
    actions.className = "context-actions";
    const resume = document.createElement("button");
    resume.type = "button";
    resume.className = "mini";
    resume.textContent = "Resume";
    resume.title = "Continue this checkpointed run";
    resume.addEventListener("click", () => {
      setView("agent");
      startAgent(run.id);
    });
    const revert = document.createElement("button");
    revert.type = "button";
    revert.className = "icon";
    revert.textContent = "↺";
    revert.title = "Revert the writes this run recorded";
    revert.addEventListener("click", () => revertRun(run.id));
    actions.append(resume, revert);
    row.append(text, actions);
    el.agentRuns.append(row);
  });
}

async function startAgent(taskId = null) {
  if (state.agentBusy) return;
  const task = el.agentTask.value.trim();
  if (!taskId && !task) {
    showBanner("Give the agent a task first.");
    return;
  }
  state.agentBusy = true;
  el.agentRun.disabled = true;
  el.agentCancel.disabled = false;
  el.agentRevert.disabled = true;
  hideBanner();
  el.agentLog.innerHTML = "";
  const status = document.createElement("div");
  status.className = "harness-status";
  status.textContent = taskId ? "Resuming…" : "Starting…";
  el.agentLog.append(status);

  let finished = false;
  try {
    const body = taskId
      ? { task_id: taskId }
      : {
          task,
          root: el.agentRoot.value.trim() || null,
          max_steps: Number.parseInt(el.agentSteps.value, 10) || 8,
          verify: el.agentVerify.value.trim() || null,
          approve_writes: el.agentApprove.checked,
        };
    const response = await fetch("/api/agent", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw new Error(detail.error || `request failed (${response.status})`);
    }

    await readSse(response, (event) => {
      const data = event.data;
      if (event.name === "start") {
        state.agentTaskId = data.task_id;
        status.textContent =
          `${data.resume ? "Resumed" : "Running"} in ${data.root}` +
          ` · up to ${data.max_steps} steps` +
          (data.verify ? ` · verify: ${data.verify}` : "") +
          (data.approve_writes ? " · writes need approval" : "");
      } else if (event.name === "step") {
        agentStepCard(data);
      } else if (event.name === "write") {
        diffCard(data.diff, { path: data.path });
      } else if (event.name === "approval") {
        approvalCard(data);
        status.textContent = `Waiting for approval: ${data.path}`;
      } else if (event.name === "done") {
        finished = true;
        state.agentTaskId = data.task_id;
        status.textContent = data.completed
          ? "Finished."
          : "Stopped unfinished; resume it from the run list.";
        renderAgentResult(data);
      } else if (event.name === "cancelled") {
        finished = true;
        status.textContent = "Cancelled; the run is checkpointed and can be resumed.";
      } else if (event.name === "error") {
        finished = true;
        status.textContent = "";
        const card = agentCard("failed");
        card.textContent = data.message;
      }
    });
    if (!finished) {
      status.textContent = "The stream ended before the run finished.";
    }
  } catch (error) {
    status.textContent = "";
    const card = agentCard("failed");
    card.textContent = `${error.message}. Is the model server running?`;
  } finally {
    state.agentBusy = false;
    el.agentRun.disabled = false;
    el.agentCancel.disabled = true;
    el.agentRevert.disabled = !state.agentTaskId;
    loadState().catch(() => {});
  }
}

// -- wiring --------------------------------------------------------------

el.form.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = el.input.value.trim();
  if ((!text && !state.files.chat.length) || state.busy) return;
  const attachments = state.files.chat.map((item) => ({ ...item }));
  el.input.value = "";
  el.input.style.height = "auto";
  state.files.chat = [];
  renderFiles("chat");
  prepareAttachments(attachments).then((documents) =>
    sendMessage(text || "Please read the attached documents.", documents)
  ).catch((error) => showBanner(error.message));
});

async function prepareAttachments(items) {
  return Promise.all(
    items.map(async (item) => ({
      name: item.name,
      data: await fileToBase64(item.file),
    }))
  );
}

el.input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    el.form.requestSubmit();
  }
});

el.input.addEventListener("input", () => {
  el.input.style.height = "auto";
  el.input.style.height = `${Math.min(el.input.scrollHeight, 200)}px`;
});

el.chatAttach.addEventListener("click", () => el.chatFileInput.click());
el.chatFileInput.addEventListener("change", () => {
  addFiles("chat", el.chatFileInput.files);
  el.chatFileInput.value = "";
});
el.harnessAttach.addEventListener("click", () => el.harnessFileInput.click());
el.harnessFileInput.addEventListener("change", () => {
  addFiles("harness", el.harnessFileInput.files);
  el.harnessFileInput.value = "";
});

el.newChat.addEventListener("click", () => newChat());
el.tabChat.addEventListener("click", () => setView("chat"));
el.tabAgent.addEventListener("click", () => setView("agent"));
el.tabHarness.addEventListener("click", () => setView("harness"));
el.harnessForm.addEventListener("submit", runHarness);
el.agentForm.addEventListener("submit", (event) => {
  event.preventDefault();
  startAgent();
});
el.agentCancel.addEventListener("click", () => cancelAgent());
el.agentRevert.addEventListener("click", () => {
  if (state.agentTaskId) revertRun(state.agentTaskId);
});

el.memoryForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const content = el.memoryInput.value.trim();
  if (!content) return;
  postJson("/api/memory", { content })
    .then(() => {
      el.memoryInput.value = "";
      return loadState();
    })
    .catch((error) => showBanner(error.message));
});

el.modalKeep.addEventListener("click", () => deleteChat(true));
el.modalWipe.addEventListener("click", () => deleteChat(false));
el.modalCancel.addEventListener("click", closeModal);
el.modal.addEventListener("click", (event) => {
  if (event.target === el.modal) closeModal();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !el.modal.classList.contains("hidden")) {
    closeModal();
  }
});

loadState().catch((error) => {
  showBanner(`Cannot reach the app server: ${error.message}`);
});
setInterval(() => loadState().catch(() => {}), 15000);
el.input.focus();
