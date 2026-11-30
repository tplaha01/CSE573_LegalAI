const form = document.getElementById("caseForm");
const analyzeButton = document.getElementById("analyzeButton");
const loading = document.getElementById("loading");
const results = document.getElementById("results");
const requestError = document.getElementById("requestError");
const resultSummary = document.getElementById("resultSummary");
const systemWarnings = document.getElementById("systemWarnings");
const precedents = document.getElementById("precedents");
const runDetails = document.getElementById("runDetails");
const runMetadata = document.getElementById("runMetadata");
const issueInput = document.getElementById("issues");
const caseTitleInput = document.getElementById("caseTitle");
const suggestIssuesButton = document.getElementById("suggestIssuesButton");
const issueExtractorStatus = document.getElementById("issueExtractorStatus");
const issueSuggestions = document.getElementById("issueSuggestions");
const issueSuggestionItems = document.getElementById("issueSuggestionItems");
const acceptSuggestedIssues = document.getElementById("acceptSuggestedIssues");
const discardSuggestedIssues = document.getElementById("discardSuggestedIssues");
const addSuggestedIssue = document.getElementById("addSuggestedIssue");
const issueSuggestionReviewStatus = document.getElementById("issueSuggestionReviewStatus");

let issueExtractorAvailable = false;
let issueExtractorMessage = "Checking issue-extraction availability…";
let issueExtractionBusy = false;
let issueExtractionError = "";
let issueExtractionFeedback = "";
let issueSuggestionSource = null;

loadIssueExtractionStatus();
suggestIssuesButton.addEventListener("click", suggestLegalIssues);
acceptSuggestedIssues.addEventListener("click", acceptIssueSuggestions);
discardSuggestedIssues.addEventListener("click", discardIssueSuggestions);
addSuggestedIssue.addEventListener("click", () => addIssueSuggestionRow(""));
issueSuggestionItems.addEventListener("input", updateIssueSuggestionActions);
issueSuggestionItems.addEventListener("click", (event) => {
    if (event.target.matches(".remove-suggestion")) {
        event.target.closest(".issue-suggestion-row")?.remove();
        updateIssueSuggestionActions();
    }
});
[caseTitleInput, document.getElementById("petitioner"), document.getElementById("respondent")]
    .forEach((field) => field.addEventListener("input", updateIssueExtractorStatus));

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const request = {
        facts: valueOf("facts"),
        legal_issues: valueOf("issues"),
        petitioner_arguments: valueOf("petitioner"),
        respondent_arguments: valueOf("respondent"),
        evidence: valueOf("evidence"),
        statutes: valueOf("statutes"),
        question: valueOf("question"),
        query_date: valueOf("queryDate") || null,
        query_doc_id: valueOf("queryDocId") || null,
        use_llm: true,
        top_k: Number(valueOf("topK")),
        use_graph: true,
    };

    if (!request.facts && !request.legal_issues && !request.question) {
        showError("Enter case facts, a legal issue, or a research focus to search.");
        document.getElementById("facts").focus();
        return;
    }

    clearError();
    results.classList.add("hidden");
    loading.classList.remove("hidden");
    analyzeButton.disabled = true;
    analyzeButton.textContent = "Searching…";

    try {
        const response = await fetch("/api/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json", Accept: "application/json" },
            body: JSON.stringify(request),
        });
        if (!response.ok) throw await readableError(response);

        const data = await response.json();
        if (!Array.isArray(data.precedents)) {
            throw new Error("The search service returned an unexpected result. Please try again.");
        }
        renderResults(data, request);
        results.classList.remove("hidden");
    } catch (error) {
        showError(error.message || "The search could not be completed. Please try again.");
    } finally {
        loading.classList.add("hidden");
        analyzeButton.disabled = false;
        analyzeButton.innerHTML = 'Find comparable cases <span aria-hidden="true">→</span>';
    }
});

function valueOf(id) {
    return document.getElementById(id).value.trim();
}

function issueExtractionInput() {
    return {
        case_title: caseTitleInput.value.trim(),
        petitioners_arguments: valueOf("petitioner"),
        respondents_arguments: valueOf("respondent"),
    };
}

function sameIssueExtractionInput(left, right) {
    return Boolean(left && right) && left.case_title === right.case_title
        && left.petitioners_arguments === right.petitioners_arguments
        && left.respondents_arguments === right.respondents_arguments;
}

async function loadIssueExtractionStatus() {
    try {
        const response = await fetch("/api/extract-issues/status", { headers: { Accept: "application/json" } });
        if (!response.ok) throw new Error("Issue-extraction status could not be loaded.");
        const status = await response.json();
        issueExtractorAvailable = status.available === true;
        issueExtractorMessage = status.message || (issueExtractorAvailable
            ? "Issue extraction is available; suggestions require your review."
            : "Issue extraction is unavailable. Enter issues manually and search as usual.");
    } catch (_) {
        issueExtractorAvailable = false;
        issueExtractorMessage = "Issue extraction is unavailable. Enter issues manually and search as usual.";
    }
    updateIssueExtractorStatus();
}

function updateIssueExtractorStatus() {
    const input = issueExtractionInput();
    const hasArguments = Boolean(input.petitioners_arguments || input.respondents_arguments);
    const stale = issueSuggestionSource && !sameIssueExtractionInput(issueSuggestionSource, input);
    suggestIssuesButton.disabled = !issueExtractorAvailable || !hasArguments || issueExtractionBusy;
    if (issueExtractionBusy) {
        issueExtractorStatus.textContent = "Extracting suggested issues…";
    } else if (!issueExtractorAvailable) {
        issueExtractorStatus.textContent = issueExtractorMessage;
    } else if (issueExtractionError) {
        issueExtractorStatus.textContent = issueExtractionError;
        issueExtractorStatus.classList.add("status-error");
    } else if (issueExtractionFeedback) {
        issueExtractorStatus.textContent = issueExtractionFeedback;
    } else if (!hasArguments) {
        issueExtractorStatus.textContent = "Add petitioner or respondent arguments under Additional context to enable suggestions.";
    } else if (stale) {
        issueExtractorStatus.textContent = "The title or arguments changed. Regenerate suggestions before accepting them.";
    } else {
        issueExtractorStatus.textContent = "Optional suggestions use only the title and party arguments; review them before adding.";
    }
    updateIssueSuggestionActions();
}

async function suggestLegalIssues() {
    const input = issueExtractionInput();
    if (!input.petitioners_arguments && !input.respondents_arguments) {
        issueExtractorMessage = "Enter at least one party's arguments under Additional context.";
        updateIssueExtractorStatus();
        document.querySelector(".additional-options").open = true;
        return;
    }
    issueExtractionBusy = true;
    issueExtractionError = "";
    issueExtractionFeedback = "";
    issueSuggestionSource = null;
    issueSuggestions.classList.add("hidden");
    issueSuggestionItems.replaceChildren();
    issueSuggestionReviewStatus.textContent = "";
    issueExtractorStatus.classList.remove("status-error");
    updateIssueExtractorStatus();
    try {
        // This narrow payload intentionally excludes facts, evidence, statutes,
        // court analysis, and any generated research answer.
        const response = await fetch("/api/extract-issues", {
            method: "POST",
            headers: { "Content-Type": "application/json", Accept: "application/json" },
            body: JSON.stringify(input),
        });
        if (!response.ok) throw await readableError(response);
        const data = await response.json();
        if (!Array.isArray(data.suggested_issues) || !data.suggested_issues.length
            || data.review_status !== "review_required"
            || data.suggested_issues.some((item) => !item || Object.keys(item).length !== 1
                || typeof item.legal_issue !== "string" || !item.legal_issue.trim())) {
            throw new Error("Issue suggestions were incomplete or malformed. Your form was not changed.");
        }
        renderIssueSuggestions(data.suggested_issues.map((item) => item.legal_issue));
        issueSuggestionSource = input;
        issueExtractionError = "";
        issueSuggestionReviewStatus.textContent = `Unverified suggestions from ${data.model || "the issue-extraction model"}. Review every item before accepting.`;
    } catch (error) {
        issueExtractionError = error.message || "Issue suggestions could not be generated. Your form was not changed.";
    } finally {
        issueExtractionBusy = false;
        updateIssueExtractorStatus();
    }
}

function renderIssueSuggestions(issues) {
    issueSuggestionItems.replaceChildren();
    issues.forEach((issue) => addIssueSuggestionRow(issue));
    issueSuggestions.classList.remove("hidden");
    issueSuggestionReviewStatus.textContent = "";
    updateIssueSuggestionActions();
}

function addIssueSuggestionRow(value) {
    const row = document.createElement("div");
    row.className = "issue-suggestion-row";
    const textarea = document.createElement("textarea");
    textarea.rows = 2;
    textarea.maxLength = 600;
    textarea.value = value;
    textarea.setAttribute("aria-label", "Editable suggested legal issue");
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "remove-suggestion";
    remove.textContent = "Remove";
    row.append(textarea, remove);
    issueSuggestionItems.appendChild(row);
    updateIssueSuggestionActions();
}

function updateIssueSuggestionActions() {
    if (!issueSuggestions || issueSuggestions.classList.contains("hidden")) return;
    const currentInput = issueExtractionInput();
    const stale = !sameIssueExtractionInput(issueSuggestionSource, currentInput);
    const values = [...issueSuggestionItems.querySelectorAll("textarea")]
        .map((input) => input.value.trim()).filter(Boolean);
    acceptSuggestedIssues.disabled = stale || values.length === 0;
    addSuggestedIssue.disabled = stale;
    if (stale) {
        issueSuggestionReviewStatus.textContent = "The title or arguments changed after these suggestions were generated. Regenerate before accepting.";
    }
}

function acceptIssueSuggestions() {
    const suggestions = [...issueSuggestionItems.querySelectorAll("textarea")]
        .map((input) => input.value.trim()).filter(Boolean);
    if (!suggestions.length || !sameIssueExtractionInput(issueSuggestionSource, issueExtractionInput())) return;
    const current = issueInput.value.trim();
    const existing = new Set(current.split(/\r?\n/).map((line) => line.trim().toLocaleLowerCase()).filter(Boolean));
    const additions = suggestions.filter((issue) => !existing.has(issue.toLocaleLowerCase()));
    if (!additions.length) {
        issueSuggestionReviewStatus.textContent = "These issues are already in the Legal issue field.";
        return;
    }
    issueInput.value = [current, additions.join("\n")].filter(Boolean).join("\n");
    issueSuggestions.classList.add("hidden");
    issueSuggestionSource = null;
    issueSuggestionReviewStatus.textContent = "";
    issueExtractionFeedback = "Accepted suggestions were added to Legal issue. Review the text before searching.";
    updateIssueExtractorStatus();
}

function discardIssueSuggestions() {
    issueSuggestions.classList.add("hidden");
    issueSuggestionItems.replaceChildren();
    issueSuggestionSource = null;
    issueSuggestionReviewStatus.textContent = "";
    issueExtractionFeedback = "Suggestions discarded. Your Legal issue field was not changed.";
    updateIssueExtractorStatus();
}

async function readableError(response) {
    let message = `The search could not be completed (HTTP ${response.status}).`;
    try {
        const problem = await response.json();
        if (typeof problem.detail === "string") message = problem.detail;
        else if (Array.isArray(problem.detail)) message = "Check that the research date is valid and try again.";
    } catch (_) { /* Use the status message when the response is not JSON. */ }
    return new Error(message);
}

function renderResults(data, request) {
    const items = data.precedents;
    const llmUsed = data.generation_mode === "llm";
    document.body.dataset.llmUsed = String(llmUsed);
    resultSummary.textContent = items.length
        ? `${items.length} decision${items.length === 1 ? "" : "s"} found. Review each source passage and full judgment.`
        : "No passages matched this query. Try adding a specific fact, legal phrase, or provision.";

    const serverWarnings = Array.isArray(data.warnings) ? data.warnings : [];
    const notices = [];
    if (llmUsed) {
        notices.push("AI comparisons are unverified research leads. Confirm each statement and cited passage in the full judgment.");
    } else if (request.use_llm && (data.run_metadata?.generation_failure
        || serverWarnings.some((warning) => /AI drafting is (?:not configured|unavailable)|could not be validated/i.test(warning)))) {
        notices.push("AI comparison is unavailable for this search. Retrieved decisions and source passages are shown below.");
    }
    if (serverWarnings.some((warning) => warning.includes("Citation-graph links"))) {
        notices.push("Citation links show a reported reference or mention; they do not prove that a court relied on that decision.");
    }
    systemWarnings.textContent = notices.join(" ");
    systemWarnings.classList.toggle("hidden", notices.length === 0);
    const comparisons = new Map((llmUsed && Array.isArray(data.case_comparisons) ? data.case_comparisons : []).map((item) => [String(item.doc_id), item]));

    precedents.replaceChildren();
    if (!items.length) {
        const empty = document.createElement("div");
        empty.className = "empty-results";
        empty.innerHTML = "<strong>No matching passages found</strong>Try describing the property, legal issue, or procedural point with more specific terms.";
        precedents.appendChild(empty);
    } else {
        items.forEach((item, index) => precedents.appendChild(createCaseCard(item, index, comparisons.get(String(item.doc_id)))));
    }

    const meta = data.run_metadata || {};
    const details = [
        meta.run_id ? `Run ID: ${meta.run_id}` : null,
        meta.query_date ? `Research date: ${meta.query_date}` : null,
        meta.corpus_kind ? `Source type: ${meta.corpus_kind}` : null,
        meta.corpus_sha256 ? `Corpus SHA-256: ${meta.corpus_sha256}` : null,
        meta.model ? `Model: ${meta.model}` : null,
        meta.prompt_version ? `Prompt: ${meta.prompt_version}` : null,
    ].filter(Boolean);
    runMetadata.textContent = details.join(" · ");
    runDetails.classList.toggle("hidden", details.length === 0);
    runDetails.open = false;
}

function createCaseCard(item, index, comparison) {
    const card = document.createElement("article");
    card.className = "case-card";
    card.id = `case-card-${index + 1}`;

    const passages = Array.isArray(item.passages) ? item.passages : [];
    const passage = passages[0] || null;
    const header = document.createElement("div");
    header.className = "case-card-header";

    const number = document.createElement("span");
    number.className = "case-number";
    number.textContent = String(index + 1).padStart(2, "0");

    const titleBlock = document.createElement("div");
    const title = document.createElement("h3");
    title.className = "case-title";
    title.textContent = item.case_name || "Untitled judgment";
    titleBlock.appendChild(title);
    if (passage && passage.decision_date) {
        const date = document.createElement("p");
        date.className = "case-date";
        date.textContent = `${formatDate(passage.decision_date)}${item.doc_id ? ` · Document ID ${item.doc_id}` : ""}`;
        titleBlock.appendChild(date);
    } else if (item.doc_id) {
        const id = document.createElement("p");
        id.className = "case-date";
        id.textContent = `Document ID ${item.doc_id}`;
        titleBlock.appendChild(id);
    }

    header.append(number, titleBlock);
    const sourceUrl = safeJudgmentUrl(item.source_url);
    if (sourceUrl) {
        const source = document.createElement("a");
        source.className = "source-link";
        source.href = sourceUrl;
        source.target = "_blank";
        source.rel = "noopener noreferrer";
        source.textContent = "Open judgment ↗";
        header.appendChild(source);
    }
    card.appendChild(header);

    if (comparison) {
        const section = document.createElement("section");
        section.className = "case-comparison";
        const label = document.createElement("p");
        label.className = "comparison-label";
        label.textContent = "Comparison to your query";
        label.textContent = "Case comparison · passage-grounded draft";
        section.appendChild(label);
        const fieldLabels = [
            ["material_facts", "Material facts"], ["outcome", "Outcome"],
            ["governing_point", "Governing point"], ["alignment_or_distinction", "Alignment or distinction"],
            ["limits", "Limits of comparison"],
        ];
        for (const [key, fieldLabel] of fieldLabels) {
            const value = comparison[key];
            if (!value) continue;
            const row = document.createElement("div");
            row.className = "comparison-field";
            const heading = document.createElement("strong");
            heading.textContent = fieldLabel;
            const text = document.createElement("p");
            text.textContent = value.text;
            row.append(heading, text);
            for (const anchor of (Array.isArray(value.evidence) ? value.evidence : [])) {
                const evidence = document.createElement("blockquote");
                evidence.className = "alignment-quote";
                evidence.append(document.createTextNode(`“${anchor.quote}” `));
                const link = document.createElement("a");
                link.className = "inline-citation";
                link.href = `#source-passage-${anchor.citation_id}`;
                link.textContent = `[${anchor.citation_id}]`;
                link.setAttribute("aria-label", `View supporting passage ${anchor.citation_id}`);
                evidence.appendChild(link);
                row.appendChild(evidence);
            }
            section.appendChild(row);
        }
        card.appendChild(section);
    } else if (document.body.dataset.llmUsed === "true") {
        const note = document.createElement("p");
        note.className = "comparison-missing";
        note.textContent = "The retrieved passage does not provide enough case-specific detail for a comparison.";
        card.appendChild(note);
    }

    for (const sourcePassage of passages) {
        if (!sourcePassage.text) continue;
        const disclosure = document.createElement("details");
        disclosure.className = "passage-details";
        disclosure.id = `source-passage-${sourcePassage.citation_id}`;
        const summary = document.createElement("summary");
        const reason = (sourcePassage.relevance_reasons || []).find((entry) => entry.startsWith("Retrieved for "));
        summary.textContent = reason ? `View ${reason.toLowerCase()} passage [${sourcePassage.citation_id}]` : `View matching passage [${sourcePassage.citation_id}]`;
        const text = document.createElement("div");
        text.className = "passage-text";
        text.textContent = sourcePassage.text;
        disclosure.append(summary, text);
        card.appendChild(disclosure);
    }
    return card;
}

function parseComparisons(text) {
    const comparisons = new Map();
    let currentItem = null;
    for (const rawLine of text.split(/\r?\n/)) {
        const line = rawLine.trim();
        if (!line) continue;
        if (line.startsWith("- ")) {
            const citation = line.match(/\[(\d+)\]/);
            if (!citation) { currentItem = null; continue; }
            const id = Number(citation[1]);
            currentItem = { text: line.slice(2).replace(/\s*\[\d+\](?:\s*\[\d+\])*/g, "").trim(), quote: "" };
            comparisons.set(id, currentItem);
            continue;
        }
        const quote = line.match(/^Evidence (?:quote|passage) \[(\d+)\]:\s*(.*)$/i);
        if (quote && currentItem && Number(quote[1]) === [...comparisons.entries()].at(-1)?.[0]) currentItem.quote = removeQuoteMarks(quote[2]);
    }
    return comparisons;
}

function appendLinkedText(element, text) {
    const citations = /\[(\d+)\]/g;
    let cursor = 0;
    let match;
    while ((match = citations.exec(text)) !== null) {
        element.append(document.createTextNode(text.slice(cursor, match.index)));
        element.appendChild(citationLink(Number(match[1])));
        cursor = match.index + match[0].length;
    }
    element.append(document.createTextNode(text.slice(cursor)));
}

function citationLink(id) {
    const link = document.createElement("a");
    link.className = "inline-citation";
    link.href = `#case-card-${id}`;
    link.textContent = `[${id}]`;
    link.setAttribute("aria-label", `Go to decision ${id}`);
    return link;
}

function removeQuoteMarks(value) {
    return value.replace(/^[\"'“”‘’]+|[\"'“”‘’]+$/g, "");
}

function formatDate(value) {
    const parsed = new Date(`${value}T00:00:00`);
    return Number.isNaN(parsed.getTime()) ? value : new Intl.DateTimeFormat("en", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" }).format(parsed);
}

function safeJudgmentUrl(value) {
    try {
        const url = new URL(value);
        return url.protocol === "https:" && url.hostname === "indiankanoon.org" ? url.href : null;
    } catch (_) {
        return null;
    }
}

function showError(message) {
    requestError.textContent = message;
    requestError.classList.remove("hidden");
    requestError.scrollIntoView({ behavior: "smooth", block: "center" });
}

function clearError() {
    requestError.textContent = "";
    requestError.classList.add("hidden");
}
